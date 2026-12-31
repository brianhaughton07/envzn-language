# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/expr_diagnostics.py — type-driven binary/unary operand checks
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.expr_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Consume the `expr_types` side table built by
#   `expr_typing.type_program` and fire the type-driven operand-validity
#   diagnostics for the bitwise / shift / float-equality / set-algebra /
#   increment families. Each fires only when the operand's type is
#   known — never on a `TypeRef("?")` sentinel.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Four diagnostic families share a single AST walk:
#
#     L-1  — `BEQUALS` / `BNEQUALS` reject non-primitive operands
#            (anchor for the emitter's float bit-cast lowering).
#     L-3  — bitwise / shift / rotate operators (`BAND`, `BOR`, `BXOR`,
#            `LSHIFT`, `RSHIFT`, `ASHIFT`, `LROTATE`, `RROTATE`, `BNOT`)
#            require integer-primitive operands.
#     L-4  — `++` / `--` (prefix and postfix variants) require numeric
#            primitive operands AND an lvalue (VarRef, FieldAccess,
#            IndexExpr, SelfRef).
#     L-15.2 — set-algebra operators `|+|`, `|&|`, `|-|` require Set-
#            typed operands of agreeing element type; class-element T
#            must implement Cloneable.
#
#   E2031, E2032, E2033, E2034, E2035, E2036 are the catalog codes
#   fired by this module (a detail line for E2031 is printed to stderr
#   before the CES route so the dev sees the offending operand type).
#   `diagnose_expr_types(program)` is the single public entry; it reads
#   `program.expr_types`, `program.symbols.cloneable_classes`, and
#   `program.symbols.classes` for the per-class-name lookup, and uses
#   `compiler.common.ces.RecoverableError` at the method boundary so one
#   bad method doesn't hide errors in sibling methods.
#
#   The numeric / integer primitive sets are sourced from the canonical
#   `primitives` table — `_INTEGER_TYPES` covers signed_int /
#   unsigned_int / byte / binary / char (the latter to support UTF-8
#   bit-twiddling); `_NUMERIC_TYPES` adds floats.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Module constants
#       _INTEGER_TYPES                    — integer primitive names
#       _NUMERIC_TYPES                    — int + float primitive names
#       _BITWISE_BINARY_OPS               — BAND/BOR/BXOR/shifts/rotates
#       _BIT_EQ_OPS                       — BEQUALS / BNEQUALS
#       _SET_ALGEBRA_OPS                  — |+| / |&| / |-|
#       _INCDEC_UNARY_OPS                 — ++pre/++post/--pre/--post/++/--
#
#   ─ Public entries
#       diagnose_expr_types(program)      — per-class, per-method walk
#       foreign_scalar_names(program)     — FOREIGN scalar type names
#       diagnose_arg_coercion(program, index)
#       adopt_octet_literal_arguments(program)
#       diagnose_literal_fit(program, index)
#
#   ─ Statement / expression walkers
#       _walk_block(stmts, ctx)
#       _walk_stmt(stmt, ctx)
#       _walk_expr(expr, ctx)
#
#   ─ Per-rule diagnostic fires
#       _check_binary(e, ctx)             — L-1 / L-3 / L-15.2 dispatch
#       _check_unary(e, expr_types)       — BNOT / L-4 dispatch
#       _check_integer_operand(operand, expr_types, op, side, source_file)
#                                          — E2031 fire
#       _check_primitive_operand(operand, expr_types, op, side)
#                                          — L-1 anchor (E2031)
#       _check_numeric_operand(operand, expr_types, op)
#                                          — L-4 numeric check (E2032)
#       _check_lvalue_operand(operand, op) — L-4 lvalue check (E2033)
#       _check_setop_operands(e, expr_types, cloneable, class_names)
#                                          — E2034 / E2035 / E2036
#
#   ─ Helper
#       _format_type(t)                   — TypeRef → user-facing string
#
#   The file holds many more private rule checks; the entries above are the
#   spine they hang off.
# ─────────────────────────────────────────────────────────────────────────────
"""Type-driven expression diagnostics.

Consumes `program.expr_types` (populated by `expr_typing.type_program`) to
fire the operand-type checks that need resolved types:

  - L-1 — float `BEQUALS` / `BNEQUALS` lowering happens in the emitter
    (see `_emit_BinaryExpr`), but the analyzer-side rejection of
    mismatched/non-primitive operands lives here too.
  - L-3 — bitwise / shift / rotate operators reject non-integer
    operands.
  - L-4 — `++` / `--` reject non-numeric or non-lvalue operands.
  - L-15.2 — set-algebra operators (`|+|`, `|&|`, `|-|`) reject when
    either side isn't `Set[T]`, when element types disagree, or when
    the class element T isn't Cloneable.

All four diagnostics share one walk: visit every BinaryExpr and
UnaryExpr in every method/INIT body, look up operand types in
`expr_types`, fire diagnostics on mismatch.
"""

from __future__ import annotations

from types import SimpleNamespace as _SimpleNamespace

import math
from compiler.common import template_names
from compiler.analyze.templates import uses as template_uses
from compiler.common.ast_nodes import type_by_nid
from compiler.analyze.resolve_names import (
    array_dims,
    ensure_expression_types_resolved,
    head_args,
    head_name,
    is_array_like,
    is_dynamic_array,
    is_fixed_array,
    is_ndarray,
    is_sso_array,
    resolve_operand,
    resolved_of,
)
from compiler.common.type_reading import is_bare, with_head
from compiler.common.resolved_type import TypeKind
# The argument arm needs to resolve a callee's declared params. Imported LAZILY
# inside the check rather than at module scope: `expr_typing` imports this module's
# siblings, and a top-level edge here closes an import cycle.

from typing import TYPE_CHECKING, Any

from compiler.common import ces
from compiler.common import primitives

# MODULE level on purpose: this file already imports `file_of` inside two
# functions, and adding it there again leaves it undefined at every other
# call site — a NameError that only shows up when that diagnostic fires.
from compiler.common.ces import file_of

from compiler.analyze.control_flow_scope import index_for
from compiler.analyze import int_range
from compiler.common.ast_nodes import (
    INTEGER_LITERALS,
    BinaryExpr,
    UnaryExpr,
    VarRef,
    FieldAccess,
    IndexExpr,
    MultiIndexExpr,
    SelfRef,
    ForStmt,
    ReturnStmt,
    MethodDecl,
    MethodCallExpr,
    VarDecl,
    ArrayLit,
    FloatLit,
    StringLit,
    CharLit,
    BoolLit,
    StatusLit,
    ForInStmt,
    MatchStmt,
    ValueMatchStmt,
    MultiReturnStmt,
    CreateExpr,
    IndexedAssignStmt,
    ConvertExpr,
    AssignStmt,
    SelfAssignStmt,
    MultiAssignStmt,
    PanicStmt,
    NoneLit,
    ComplexLit,
    SuperInitStmt,
    IntLit,
    BinaryLit,
    TypeRef,
    WhileStmt,
    DoWhileStmt,
    CStyleForStmt,
    ExprStmt,
    qualifier_param_admits_owning,
    qualifier_pins_param_to_primitive,
)
from compiler.common.conversions import conversion_type_token, decompose_decimal_lexeme
from compiler.common import coercion
from compiler.common.coercion import CoerceKind, CrossingShape
from compiler.analyze.support import _operator_scopes

# The VALUE-CLASS operator table and its type lookup. Module level is safe in THIS
# direction — `expr_typing` imports `analyze`'s siblings but never this file, so
# the edge diagnostics -> typing closes no cycle; the reverse edge is the one that
# does, which is why the argument arm's callee resolution is still imported lazily
# above.
from compiler.analyze.expr_typing import VALUE_CLASS_ARITH_OPS, _value_class_of_name
from compiler.common.supertype_edges import (
    parent_declaration,
    parent_name,
    class_parent_ref,
    class_interface_refs,
    render_edge,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

# Integer primitive type names — the only legal operand kinds for
# bitwise / shift / rotate operators. `byte` and `binary` (both
# lower to uint8_t) participate in bitwise/shift because the
# kernel's UTF-8 validators, hex en/decoders, and byte-level packing
# all rely on masking and shifting them. `char` is a 32-bit Unicode
# code point; UTF-8 encoding/decoding masks its bits, so it joins
# the integer-primitive set too. Sourced from primitives.py.
_INTEGER_TYPES: frozenset[str] = frozenset(
    p.name
    for p in primitives.all_active()
    if p.kind in {"signed_int", "unsigned_int", "binary", "char"}
)

# `#` (both forms, I.F.ii(a)) accepts exactly the kernel's `GROUP WordKey`: the
# integer, char and octet primitives — the same set as _INTEGER_TYPES.
_WORDKEY_TYPES: frozenset[str] = _INTEGER_TYPES

# The wrapping operators &+ &- &* accept the fixed-width integer types only
# (int8..int128 / uint8..uint128 / byte) — NOT char or binary, which have no
# modular-arithmetic meaning. Narrower than _INTEGER_TYPES by design.
_WRAP_BINARY_OPS: frozenset[str] = frozenset({"&+", "&-", "&*"})
_WRAP_INT_TYPES: frozenset[str] = frozenset(
    p.name for p in primitives.all_active() if p.kind in {"signed_int", "unsigned_int", "binary"}
)

# Numeric primitive type names — int + float. Legal for ++ / --.
_NUMERIC_TYPES: frozenset[str] = _INTEGER_TYPES | frozenset(
    p.name for p in primitives.all_active() if p.kind == "float"
)

# The value-class-backed primitives whose backing class declares `OPERATOR ^`.
_POWER_VALUE_CLASSES: frozenset[str] = frozenset({"number", "Number", "complex", "Complex"})

# Bitwise / shift / rotate binary ops.
_BITWISE_BINARY_OPS: frozenset[str] = frozenset(
    {
        "BAND",
        "BOR",
        "BXOR",
        "LSHIFT",
        "RSHIFT",
        "ASHIFT",
        "LROTATE",
        "RROTATE",
    }
)

# Float-equality binary ops (L-1 anchor for non-primitive rejection).
_BIT_EQ_OPS: frozenset[str] = frozenset({"BEQUALS", "BNEQUALS"})

# Set-algebra binary ops (L-15.2).
_SET_ALGEBRA_OPS: frozenset[str] = frozenset({"|+|", "|&|", "|-|"})

# Comparison binary ops (E2025). BEQUALS/BNEQUALS are covered separately
# by L-1 (`_BIT_EQ_OPS`); these are the source-level `==` / `!=` / `<`
# / `<=` / `>` / `>=` forms.
_COMPARISON_BINARY_OPS: frozenset[str] = frozenset(
    {
        "==",
        "!=",
        "<",
        "<=",
        ">",
        ">=",
    }
)

# Ordering subset — `complex` has no total order, so these reject on a complex
# operand (E2118; constitution I.D.i(g)). `==`/`!=` stay valid (Equatable).
_ORDER_OPS: frozenset[str] = frozenset({"<", "<=", ">", ">="})

# Approximate-equality operators (`≈` U+2248 / `≉` U+2249) — number-only
# relational (constitution I.F.ii.c). A non-numeric operand is E2119.
_APPROX_OPS: frozenset[str] = frozenset({"≈", "≉"})

# Operators on which a `decimal128` operand must stay "clean": the
# arithmetic and comparison/equality ops all lower to a `Decimal128` method call,
# so a `float`/`number`/`complex` counterpart would emit a mis-typed arg that
# clang rejects. The counterpart must be `decimal128` or a widening integer
# (`_DECIMAL_APPROX_WIDEN`); anything else is E2121. (`%`/`~/` aren't defined on
# decimal128 at all and take a separate path.)
_DECIMAL_CLEAN_OPS: frozenset[str] = frozenset(
    {"+", "-", "*", "/", "<", "<=", ">", ">=", "==", "!="}
)

# Types a `≈`/`≉` operand may carry: a `number`, or any int*/float*/char/byte
# that widens into one. Anything else (String, class, boolean) is non-numeric.
_APPROX_VALID_TYPES: frozenset[str] = _NUMERIC_TYPES | frozenset({"number"})

# Integer primitives that widen EXACTLY into decimal128 (mirrors build_ir's
# `_widen_into_decimal`). When one `≈`/`≉` operand is a decimal128 the other must
# be decimal128 or one of these — a float / number / complex / String counterpart
# keeps "decimal clean" and is rejected (E2119), so the lowering never has to
# build a `closeTo(non-decimal)` the C++ couldn't type.
_DECIMAL_APPROX_WIDEN: frozenset[str] = frozenset(
    p.name
    for p in primitives.all_active()
    if p.kind in {"signed_int", "unsigned_int"}
    and (p.bit_width is None or p.bit_width <= 64)  # int128/uint128 are INTO-fallible
)

# Real numeric primitive names — the targets of `complex AS <real>`, which is a
# compile error (Re-vs-magnitude ambiguity; E2106, constitution I.D.i(g)).
_REAL_NUMERIC_TYPES: frozenset[str] = frozenset(
    p.name for p in primitives.all_active() if p.kind in {"signed_int", "unsigned_int", "float"}
)

# Source types whose `… AS/INTO decimal128` is compiler-ASSEMBLED (no registry
# operator — the kernel can't construct a value-class primitive, so build_ir
# lowers each directly): the integer primitives (exact widen), the floats (Ryu
# shortest-decimal), number (tag dispatch), complex (real projection), String
# (parse), and ByteBuffer (IEEE BID decode via DecimalCodec.bidToParts). Used to
# exempt the pair from the E2086 "no operator" check.
#
# SPLIT BY FALLIBILITY. One blanket exemption would skip the E2086 check AND the
# AS/INTO coherence verdict with it — so `f32 INTO decimal128` would be admitted,
# lowered to the FALLIBLE assembled sequence, and emit a
# `_EvTuple<Decimal128,_EvStatus>` into a `Decimal128` slot for clang to refuse.
# The registry knows a declared operator's fallibility; an ASSEMBLED pair has no
# registry entry, so the split has to be stated, and `primitives.admission_kind`
# already states which half is which: "INTEGER -> decimal128 is total; float ->
# decimal128 is NOT (fallible)". An integer widens exactly into decimal128's 34
# digits and owes an `INTO`; everything else rounds, signals `inexact`, or
# parses, and owes an `AS`. ≤64 BITS, exactly as `_DECIMAL_APPROX_WIDEN` above
# draws the same line and for the same reason: `int128`/`uint128 INTO decimal128`
# is fallible — exact below 10^34, FAILURE above it — so the two widest integers
# belong in the FALLIBLE half despite their kind.
_TOTAL_DECIMAL_SRC: frozenset[str] = frozenset(
    p.name
    for p in primitives.all_active()
    if p.kind in {"signed_int", "unsigned_int"} and p.bit_width is not None and p.bit_width <= 64
)
_FALLIBLE_DECIMAL_SRC: frozenset[str] = frozenset(
    {"String", "ByteBuffer"}
    | {
        p.name
        for p in primitives.all_active()
        if p.kind in {"float", "number", "complex"}
        or (
            p.kind in {"signed_int", "unsigned_int"}
            and p.bit_width is not None
            and p.bit_width > 64
        )
    }
)
_ASSEMBLED_DECIMAL_SRC: frozenset[str] = _TOTAL_DECIMAL_SRC | _FALLIBLE_DECIMAL_SRC

# String-specific methods. Calling these on a non-String primitive
# receiver fires E8008. Methods that exist on multiple kernel types
# (`equals`, `clone`, `hash`, `iterator`, `length`) are intentionally
# excluded — they trigger C4's method-not-found check (E7019) instead.
_STRING_SPECIFIC_METHODS: frozenset[str] = frozenset(
    {
        "substring",
        "toUpper",
        "toLower",
        "trim",
        "trimStart",
        "trimEnd",
        "split",
        "splitLines",
        "concat",
        "view",
        "find",
        "contains",
        "count",
        "asciiFold",
        "isAsciiWhitespace",
        "matchesAt",
        "format",
        "formatWith",
    }
)

# Unary increment / decrement ops. Postfix and prefix surface as the
# parser-encoded `++pre`/`++post`/`--pre`/`--post` forms.
_INCDEC_UNARY_OPS: frozenset[str] = frozenset(
    {
        "++",
        "--",
        "++pre",
        "++post",
        "--pre",
        "--post",
    }
)

# Kernel collection classes that the iteration-shape detectors
# (E5012 / E5013) treat as iterable. Mirrors the GROUP Collectable
# set in `kernel/src/interfaces.ev`.


def _collection_class_names() -> frozenset:
    """Does:    lists the kernel's collection classes, `GROUP Collectors`, read from the
             kernel inventory rather than copied.
    When:    _check_iterable_receiver, admitting a kernel collection as a FOR IN receiver;
             ownership_proofs._collection_element.
    Expects: nothing.
    Returns: the group's members as a frozenset; empty when no kernel inventory is active.
    Mutates: nothing.
    Fails:   answers empty when no headers were scanned, and the callers then fall back
             to their own checks.
    Errors:  never.
    """
    from compiler.common.kernel_inventory import active_group

    return active_group("Collectors")


# The program under check, for the two facts a resolved expression table cannot
# answer by itself: a DECLARED type's resolution (`_declared`) and the one
# written-form flag kept on the TypeRef (`_written_is_storage`). Published the way
# `_set_value_class_names` publishes the value classes.
_program: Any = None


def _set_program(program) -> None:
    """Does:    publishes the program under check in the module global `_program`.
    When:    the start of diagnose_expr_types, diagnose_arg_coercion and
             adopt_octet_literal_arguments; tests that call this module's checks directly.
    Expects: program: the Program being analyzed.
    Returns: nothing.
    Mutates: the module global `_program`, read by _vouch, _declared, _written_is_storage,
             _check_convert_expr, _interface_exposes_iterator and _vouch_iterable.
    Fails:   never.
    Errors:  never.
    """
    global _program
    _program = program


def _vouch(node, obligation_name: str) -> None:
    """Does:    records that a rule in this file proved an obligation for `node`, from that
             rule's positive branch.
    When:    _walk_stmt (STRING_NOT_MUTATED), _walk_expr (FORMAT_CALL_WELLFORMED) and
             _check_print_builtin_arity (PRINT_ARITY).
    Expects: node: the AST node the obligation is owed on. obligation_name: the name of an
             obligation in acceptance.obligations.
    Returns: nothing.
    Mutates: the program's verdict ledger, under the rule name "expr_diagnostics".
    Fails:   does nothing when no verdict ledger is open.
    Errors:  AttributeError for a name acceptance.obligations does not define: a compiler
             bug, never a user error.
    """
    from compiler.analyze.acceptance import obligations
    from compiler.analyze.acceptance.proof import vouch

    vouch(_program, node, getattr(obligations, obligation_name), "expr_diagnostics")


def _declared(type_ref, scope=()):
    """Does:    resolves a DECLARED TypeRef (a local's, a parameter's, a return slot's), the
             other side of every conversion question.
    When:    _check_convert_expr (the target), the RETURN arm of _walk_stmt, and the
             coercion and argument checks further down this file.
    Expects: type_ref: a TypeRef, an already resolved type, or None. scope: the
             type-parameter names bound where it is read.
    Returns: the ResolvedType through resolve_names.resolve_operand; None for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; resolve_operand's CompilerInvariantError for a name nothing
             declares propagates.
    """
    return resolve_operand(_program, type_ref, scope)


def _parameter_names(owner) -> set:
    """Does:    collects the type-parameter names a declaration binds.
    When:    _check_arg_coercion and _argument_slots, working out the caller's scope.
    Expects: owner: a class or method declaration, or None. Each type parameter is a name
             or an object carrying `name`.
    Returns: the names as a set; empty when it binds none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    names = set()
    for parameter in getattr(owner, "type_params", None) or ():
        names.add(parameter if isinstance(parameter, str) else getattr(parameter, "name", ""))
    names.discard("")
    return names


def _ctx_scope(ctx) -> tuple:
    """Does:    collects the type-parameter names bound where a walk context sits: its
             enclosing method's (slot 4) and class's (slot 5).
    When:    _walk_stmt, for the assignment and RETURN coercion checks; _check_convert_expr,
             resolving the conversion target.
    Expects: ctx: the walk context tuple diagnose_expr_types builds.
    Returns: the names, sorted, as a tuple; empty when neither owner binds any.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    names = set()
    for owner in (ctx[4] if len(ctx) > 4 else None, ctx[5] if len(ctx) > 5 else None):
        for parameter in getattr(owner, "type_params", None) or ():
            names.add(parameter if isinstance(parameter, str) else getattr(parameter, "name", ""))
    names.discard("")
    return tuple(sorted(names))


def _written_is_storage(node) -> bool:
    """Does:    tests whether `node`'s type was written in storage form.
    When:    _check_iterable_receiver and the receiver checks (_check_index_receiver,
             _check_string_method_on_non_string and their neighbours).
    Expects: node: an expression node of the program under check.
    Returns: True when the TypeRef recorded for the node carries `is_storage`; False when it
             does not, or when no TypeRef is recorded.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The written form is a fact the resolved type does not carry (it is kept on
    the TypeRef), so it is read from the analyzer's TypeRef table, `program.expr_types`.
    """
    written = type_by_nid(getattr(_program, "expr_types", None) or {}, node)
    return bool(getattr(written, "is_storage", False))


def diagnose_expr_types(program: "Program") -> None:
    """Does:    walks every INIT, CLEANUP, method and conversion OPERATOR body, and every
             class CONSTANT initializer, firing the type-driven expression and statement
             diagnostics (L-1, L-3, L-4, L-15.2 and the rest of this file) off
             `program.expr_types`.
    When:    the analyzer pipeline's `expr_diagnostics` pass (pipeline_definition); tests
             test_types_family_reach and test_conversion_proofs.
    Expects: program: the typed Program. Its symbol tables, when attached, supply the class,
             interface and Cloneable sets; without them those sets are empty and the
             Cloneable half of L-15.2 is skipped.
    Returns: nothing.
    Mutates: the module globals `_program` and the value-class name set; the verdict ledger
             (every positive branch vouches); `ConvertExpr.is_fallible` on each fallible
             conversion, which pipe_caller reads; a top-level complex literal's
             `_complex_rhs_ok` mark.
    Fails:   does nothing when `program.expr_types` is None, i.e. expression typing never
             ran. An empty table still runs: a body with no expressions has RETURN-shape
             and undefined-variable checks to make.
    Errors:  the drains report E2051, E7027, E7028, E7030, E7032 and E4009; the walk reports
             every code its checks fire. Each body's first RecoverableError is absorbed at
             the body boundary, so later bodies still report; the error
             was already printed and counted. SystemExit at the --max-errors cap, and a
             check's ValueError when no CES engine is active, propagate.

    Undefined-variable references are filtered against the whole known-name
    universe so enum members, CONSTANTs, FOREIGN constants and type parameters do not
    false-fire. A CLEANUP and a CONSTANT initializer walk with no enclosing callable in
    slot 4. Each conversion OPERATOR enters as the MethodDecl
    _operator_scopes makes of it, carrying its declared target in slot 14, so a crossing
    INTO that type is admitted as NARROW_BY_OPERATOR.
    """
    # Run whenever expression typing executed — including when it produced an
    # empty side table (a body with no expressions still has RETURN-shape and
    # undefined-var checks to make). Only bail when typing never ran at all
    # (expr_types attribute absent / None), e.g. a path that bypassed typing.
    if getattr(program, "expr_types", None) is None:
        return
    # Every reader below reads RESOLVED expression types: `expr_types` is the program's
    # resolved table, same node ids.
    expr_types = ensure_expression_types_resolved(program, None)
    _set_program(program)
    assign_targets = getattr(program, "assign_target_types", None) or {}
    tables = getattr(program, "symbols", None)
    cloneable: set[str] = getattr(tables, "cloneable_classes", set()) if tables else set()
    class_names = set(tables.classes.keys()) if tables else set()
    # A VALUE CLASS is NOT an owning handle, so `=` is its correct operator.
    # Published as a module-level set (the same shape `_set_assign_target_sink`
    # uses just above) because `_check_assignment_op_form` is reached from three
    # call sites that carry only the NAME set, and the operator rule needs the
    # DECLARATION. `tables.classes` spans the program and its dependencies, so a
    # module binding a kernel VALUE CLASS resolves here too.
    _set_value_class_names(
        {
            n
            for n, d in (tables.classes.items() if tables else ())
            if getattr(d, "is_value_class", False)
        }
    )
    interface_names = set(tables.interfaces.keys()) if tables else set()
    # Merged (src,tgt)->kind conversion registry, built by the conversion-
    # coherence pass (which has the dependency programs); consumed by the
    # use-site E2086/E2087 check below.
    conv_registry = getattr(program, "conversion_registry", None) or {}
    # Per-method recovery: wrap each method / INIT
    # walk in try/except RecoverableError so a single error in method A
    # doesn't hide errors in method B. Each RecoverableError absorbs at
    # the per-method boundary; the error was already printed at its
    # origin so we continue silently to the next method.
    from compiler.common.ces import RecoverableError

    # report undefined-variable references (E2051) collected during
    # typing, filtered against the full known-name universe so legitimate
    # bare references (enum members, CONSTANTs, FOREIGN constants, type params)
    # don't false-fire. Each report is wrapped so one undefined var doesn't
    # suppress the next.
    _report_undefined_vars(program, tables)
    _report_lambda_findings(program, tables)
    _report_statement_lambda_calls(program)
    _report_finally_exits(program)
    classes_by_name = tables.classes if tables else {}
    # Local (this-program) classes, name → decl — the CREATE arg-count check
    # (E2057) only judges these, and reads the INIT off the LOCAL decl (not the
    # dep-polluted classes_by_name, where a local class can collide with a
    # same-named kernel class — e.g. a smoke's own `Box` vs kernel `Box`).
    # Dep classes' header INIT metadata can be incomplete and kernel classes
    # use emitter CREATE-shortcuts that don't follow plain arity.
    local_class_names = {c.name: c for c in program.classes}
    # STRUCT names — E2002's residue check needs them. A struct is an object
    # instance like a class for assignment purposes ("assigning a primitive to
    # an object or struct instance is always an error, and vice versa"), but
    # `classes_by_name` holds classes only, so a struct-typed declaration was
    # invisible to the check and reached clang.
    struct_names = {
        sd.name for sd in (getattr(program, "structs", None) or []) if getattr(sd, "name", None)
    }
    # M1 side-table: the universal callee index, produced once per compile.
    callee_index = getattr(program, "callee_index", None)
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    type_hier = build_type_hierarchy(tables) if tables is not None else None
    for c in program.classes:
        source_file = getattr(c, "source_file", "") or ""
        all_inits = []
        if c.init is not None:
            all_inits.append(c.init)
        all_inits.extend(getattr(c, "extra_inits", []) or [])
        for ii in all_inits:
            # `ctx: tuple` — slot 4 holds the enclosing INIT here and the
            # enclosing METHOD in the loop below, and every consumer indexes it
            # positionally rather than unpacking by type. Inferring the shape
            # from this first construction made the second one an error.
            # Slot 14 is `declaring_target`: the primitive type a
            # conversion OPERATOR declares it returns, and `None` for every
            # ordinary body. Appended rather than inserted precisely because
            # every consumer indexes positionally.
            ctx: tuple = (
                expr_types,
                cloneable,
                class_names,
                source_file,
                ii,
                c,
                classes_by_name,
                local_class_names,
                interface_names,
                conv_registry,
                assign_targets,
                callee_index,
                type_hier,
                struct_names,
                None,
            )
            try:
                _walk_block(ii.body, ctx)
            except RecoverableError:
                pass
        # CLEANUP: the same arms, with no enclosing
        # callable in slot 4 — a CLEANUP has no parameters and no return, and
        # every return-shaped arm already gates on `isinstance(ctx[4],
        # MethodDecl)`. Until now no CLEANUP body was checked at all.
        if getattr(c, "cleanup", None):
            ctx = (
                expr_types,
                cloneable,
                class_names,
                source_file,
                None,
                c,
                classes_by_name,
                local_class_names,
                interface_names,
                conv_registry,
                assign_targets,
                callee_index,
                type_hier,
                struct_names,
                None,
            )
            try:
                _walk_block(c.cleanup, ctx)
            except RecoverableError:
                pass
        for m in c.methods:
            ctx = (
                expr_types,
                cloneable,
                class_names,
                source_file,
                m,
                c,
                classes_by_name,
                local_class_names,
                interface_names,
                conv_registry,
                assign_targets,
                callee_index,
                type_hier,
                struct_names,
                None,
            )
            try:
                _walk_block(m.body, ctx)
            except RecoverableError:
                pass
        # The OPERATOR bodies of a CONVERSIONS host. `c.methods` reaches only the
        # host's PRIVATE helpers, so without this every declaration, assignment and
        # RETURN inside an `OPERATOR AS|INTO` body would go unchecked. Each operator enters
        # as the `MethodDecl` it already almost is (see `_operator_scopes`),
        # carrying its declared target so a crossing INTO that type is admitted
        # as NARROW_BY_OPERATOR — the operator IS the door for that narrowing,
        # and its own preceding range check is the proof.
        for op_m, op_target in _operator_scopes(c):
            ctx = (
                expr_types,
                cloneable,
                class_names,
                source_file,
                op_m,
                c,
                classes_by_name,
                local_class_names,
                interface_names,
                conv_registry,
                assign_targets,
                callee_index,
                type_hier,
                struct_names,
                op_target,
            )
            try:
                _walk_block(op_m.body, ctx)
            except RecoverableError:
                pass
        # a class CONSTANT's initializer. The typer
        # types it in the class scope; until now no expression rule judged it, so a
        # wrong-arity STRUCT literal in a CONSTANT table reached clang. No enclosing
        # callable, as for CLEANUP.
        for f in c.fields:
            if getattr(f, "constant_value", None) is None:
                continue
            ctx = (
                expr_types,
                cloneable,
                class_names,
                source_file,
                None,
                c,
                classes_by_name,
                local_class_names,
                interface_names,
                conv_registry,
                assign_targets,
                callee_index,
                type_hier,
                struct_names,
                None,
            )
            try:
                _walk_expr(f.constant_value, ctx)
            except RecoverableError:
                pass


def _known_name_universe(program: "Program", tables) -> set:
    """Does:    gathers every bare name a VarRef may legitimately resolve to outside the
             lexical scope: declared types (class, interface, struct, enum, group,
             dependencies included), enum members, class-scope CONSTANTs, PRIVATE nested
             enums and their members, PRIVATE nested structs, FOREIGN constants, and class
             and method type parameters.
    When:    _report_undefined_vars, filtering the undefined-variable check so it
             fires only on genuine typos and out-of-scope references.
    Expects: program: the Program. tables: its symbol tables, or None.
    Returns: the names as a set; only FOREIGN constants and type parameters when tables is
             None.
    Mutates: nothing.
    Fails:   an exception from `tables.all_declared_names` is swallowed, and the declared
             type names are then left out.
    Errors:  never.
    """
    known: set = set()
    if tables is not None:
        try:
            known |= tables.all_declared_names()
        except Exception:
            pass
        # Enum members (bare case names in expression position).
        for e in getattr(tables, "enums", {}).values():
            known.update(getattr(e, "cases", []) or [])
        # Class-scope CONSTANTs (bare references to a class's own constants).
        for consts in getattr(tables, "class_constants", {}).values():
            known.update(consts.keys())
        # PRIVATE nested enums — both the enum names and their members (used
        # bare and as `EnumName.CASE` field-access receivers).
        for nested in getattr(tables, "class_nested_enums", {}).values():
            known.update(nested.keys())
            for e in nested.values():
                known.update(getattr(e, "cases", []) or [])
        # PRIVATE nested struct names.
        for nested in getattr(tables, "class_nested_structs", {}).values():
            known.update(nested.keys())
    # FOREIGN BIND constants (top-of-file, e.g. O_RDONLY).
    for fc in getattr(program, "foreign_constants", []) or []:
        n = getattr(fc, "name", None)
        if n:
            known.add(n)
    # Type parameters (class- and method-level) — e.g. `WHEN T IS X`.
    for c in program.classes:
        known.update(getattr(c, "type_params", []) or [])
        for m in c.methods:
            known.update(getattr(m, "type_params", []) or [])
    return known


def _report_undefined_vars(program: "Program", tables) -> None:
    """Does:    reports E2051 for each unresolved VarRef expr_typing recorded whose name is
             not in the known-name universe, and vouches NAME_RESOLVED for a read that is.
    When:    diagnose_expr_types, before the body walk.
    Expects: program: the Program. tables: its symbol tables, carrying
             `unresolved_varrefs` records of (name, source file, line, node[, situation]).
    Returns: nothing.
    Mutates: the verdict ledger. The record list itself is read, not cleared.
    Fails:   does nothing with no CES engine, no tables, or no records.
    Errors:  E2051, fatal, so the build fails; each report's RecoverableError is caught so
             the rest still report. A `bare_field` record always reports, with a detail
             line naming the field; an `assign_target` record carries a detail
             saying the name is declared nowhere in this scope.
    """
    if not ces._ces or tables is None:
        return
    unresolved = getattr(tables, "unresolved_varrefs", None)
    if not unresolved:
        return
    from compiler.common.ces import RecoverableError

    known = _known_name_universe(program, tables)
    for name, source_file, line, node, *rest in unresolved:
        situation = rest[0] if rest else None
        # A bare field name RESOLVED — to the field, through the lookup's
        # fallback — so the known-name filter does not apply to it.
        if situation == "bare_field":
            try:
                ces._ces.report_fatal(
                    2051,
                    source_file or "",
                    line or 0,
                    0,
                    detail=f"`{name}` is a field; write `.{name}`",
                    situation=situation,
                    at=node,
                )
            except RecoverableError:
                pass
            continue
        if name in known:
            # The positive branch: a name outside the lexical scope that names a
            # declared type, enum member, CONSTANT, FOREIGN constant or type
            # parameter. Only a read records its own VarRef; an assignment target
            # records a stand-in (`_resolve_assign_target`), proven at its statement.
            if situation is None:
                from compiler.analyze.acceptance.obligations import NAME_RESOLVED
                from compiler.analyze.acceptance.proof import vouch

                vouch(program, node, NAME_RESOLVED, "expr_diagnostics")
            continue
        # The 5th slot is the SITUATION key, present on records from
        # `expr_typing._resolve_assign_target` (the assignment-target door).
        # A read records a 4-tuple and passes None, which selects E2051's bare
        # `message` — so every pre-existing render stays byte-identical.
        # E2051's catalog Example/Corrected teach the READ case ("spell it
        # correctly"), which is only half the advice for a target: the name is
        # not misspelled, it was never declared, and the remedy is a TYPE. The
        # catalog carries one example per CODE, not per situation, so the
        # situation-specific remedy rides in `detail` — which renders on its own
        # line above Example (the CES error renderer in common/ces.py).
        # HOUSE STYLE for `detail`: the dynamic FACT, not the teaching — the
        # corpus median is 6 words. This ran to 24 and restated the remedy the
        # catalog's `corrected` line already carries.
        detail = (
            f"`{name}` is declared nowhere in this scope" if situation == "assign_target" else None
        )
        try:
            # `at=node` supplies col + end (ces.span_of); the positional col
            # stays 0 so that path is taken.
            ces._ces.report_fatal(
                2051, source_file or "", line or 0, 0, detail=detail, situation=situation, at=node
            )
        except RecoverableError:
            # Already printed + counted at its origin; keep reporting the rest.
            pass


def _report_lambda_findings(program: "Program", tables) -> None:
    """Does:    reports each LAMBDA finding expr_typing's inference recorded: E7027 (arity),
             E7028 (return mismatch), E7030 (uninferable), E7032 (result type).
             I.F.v.
    When:    diagnose_expr_types, before the body walk.
    Expects: program: the Program. tables: its symbol tables, carrying `lambda_findings`
             records of (code, source file, line[, node]).
    Returns: nothing.
    Mutates: nothing. The finding list is read, not cleared.
    Fails:   does nothing with no CES engine, no tables, or no findings; a finding with any
             other code is skipped.
    Errors:  E7027, E7028, E7030 or E7032, fatal, so the build fails; each report's
             RecoverableError is caught so the rest still report. Each passes the node as
             `at=`, so it renders a caret.

    Each code is written OUT as a literal. `run_diagnostic_protocol.sh` CHECK E ratchets
    reporting calls whose code is a VARIABLE, because CHECK B then has no code to verify
    against the catalog. A drain loop is the natural place to pass the loop variable
    straight through, and that is exactly the shape the ratchet exists to prevent, so the
    dispatch is spelled out instead.
    """
    if not ces._ces or tables is None:
        return
    findings = getattr(tables, "lambda_findings", None)
    if not findings:
        return
    from compiler.common.ces import RecoverableError

    for finding in findings:
        # A finding may carry the offending NODE as a fourth element. The three
        # older codes predate the spans protocol and record only a line; a
        # 4-tuple lets a newer one pass `at=` so the developer gets a caret over
        # the expression that is wrong rather than a bare coordinate.
        code, src, line = finding[0], finding[1], finding[2]
        # EVERY finding carries the offending node, so every report passes `at=` and
        # renders a caret. The three older codes carry the LAMBDA itself, which is the
        # construct all three are complaining about, and E7032 carries the return
        # expression that actually mismatched. `run_span_census.sh` CHECK A ratchets
        # reporter sites that omit `at=`; a drain loop is where they accumulate, so
        # there is deliberately no no-span branch here.
        node = finding[3] if len(finding) > 3 else None
        ln = (getattr(node, "line", 0) or line or 0) if node is not None else (line or 0)
        col = (getattr(node, "col", 0) or 0) if node is not None else 0
        try:
            if code == 7027:
                ces._ces.report_fatal(7027, src or "", ln, col, at=node)
            elif code == 7028:
                ces._ces.report_fatal(7028, src or "", ln, col, at=node)
            elif code == 7030:
                ces._ces.report_fatal(7030, src or "", ln, col, at=node)
            elif code == 7032:
                ces._ces.report_fatal(7032, src or "", ln, col, at=node)
        except RecoverableError:
            pass


def _report_statement_lambda_calls(program: "Program") -> None:
    """Does:    reports E7030 for a LAMBDA parameter invoked as a statement, `job()`, whose
             result nothing uses.
    When:    diagnose_expr_types, before the body walk.
    Expects: program: the Program.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine. Only method bodies are searched, and only a
             call on a parameter declared LAMBDA, written as `.name()` on self.
    Errors:  E7030, fatal, so the build fails; each report's RecoverableError is caught so
             the rest still report. The detail says a lambda that returns nothing is coming
             in V2.

    A lambda's signature is inferred from how its receiving method invokes it (I.F.v), and a
    bare statement call says nothing about what it returns. The form is a lambda that
    returns nothing, which is coming in V2 (I.F.v (b)). Unrefused, it would reach IR build
    with no type and crash as E9039.
    """
    if not ces._ces:
        return
    from compiler.common.ast_node_index import _child_field_names, _children_of
    from compiler.common.ces import RecoverableError

    def _walk(node):
        """Does:    yields `node` and then every node below it, depth first in field order.
        When:    _report_statement_lambda_calls, searching each method statement for ExprStmts.
        Expects: node: an AST node.
        Returns: a generator of nodes; LAMBDA bodies included.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        yield node
        for field in _child_field_names(type(node)):
            for child, _holder, _pos in _children_of(getattr(node, field, None)):
                yield from _walk(child)

    for cls in getattr(program, "classes", None) or []:
        src = getattr(cls, "source_file", "") or getattr(program, "source_file", "") or ""
        for method in getattr(cls, "methods", None) or []:
            lambdas = {
                p.name
                for p in (getattr(method, "params", None) or [])
                if getattr(getattr(p, "type", None), "name", None) == "LAMBDA"
            }
            if not lambdas:
                continue
            for stmt in getattr(method, "body", None) or []:
                for node in _walk(stmt):
                    if type(node).__name__ != "ExprStmt":
                        continue
                    call = node.expr
                    if (
                        type(call).__name__ != "MethodCallExpr"
                        or type(getattr(call, "obj", None)).__name__ != "SelfRef"
                        or getattr(call, "method", None) not in lambdas
                    ):
                        continue
                    try:
                        ces._ces.report_fatal(
                            7030,
                            src,
                            getattr(node, "line", 0) or 0,
                            0,
                            at=call,
                            detail=(
                                f"`{call.method}()` is called as a statement, so "
                                f"nothing says what it returns; a lambda that "
                                f"returns nothing is coming in V2"
                            ),
                        )
                    except RecoverableError:
                        pass


def _report_finally_exits(program: "Program") -> None:
    """Does:    reports E4009 for a RETURN, a multi-value RETURN or a PANIC inside a
             FINALLY block.
    When:    diagnose_expr_types, before the body walk.
    Expects: program: the Program.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine. Only method bodies are searched, and a LAMBDA
             inside the block is its own body and is not judged.
    Errors:  E4009, fatal, so the build fails, with the `return` situation for a RETURN;
             each report's RecoverableError is caught so the rest still report.

    FINALLY runs on every exit path, so it may not begin one of its own: a RETURN there
    would replace the value or failure already leaving, and a PANIC would replace the error
    being unwound. The catalog carried E4009 with no fire site, and both forms compiled.
    """
    if not ces._ces:
        return
    from compiler.common.ast_node_index import _child_field_names, _children_of
    from compiler.common.ces import RecoverableError

    def _walk(node):
        """Does:    yields `node` and then every node below it, depth first in field order,
                 without entering a LAMBDA's body.
        When:    _report_finally_exits, both to find each TRY and to search its FINALLY block.
        Expects: node: an AST node.
        Returns: a generator of nodes; a LambdaExpr is yielded but nothing under it.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        yield node
        if type(node).__name__ == "LambdaExpr":
            return
        for field in _child_field_names(type(node)):
            for child, _holder, _pos in _children_of(getattr(node, field, None)):
                yield from _walk(child)

    for cls in getattr(program, "classes", None) or []:
        src = getattr(cls, "source_file", "") or getattr(program, "source_file", "") or ""
        for method in getattr(cls, "methods", None) or []:
            for stmt in getattr(method, "body", None) or []:
                for node in _walk(stmt):
                    if type(node).__name__ != "TryStmt":
                        continue
                    for fstmt in getattr(node, "finally_body", None) or []:
                        for inner in _walk(fstmt):
                            kind = type(inner).__name__
                            if kind not in ("ReturnStmt", "MultiReturnStmt", "PanicStmt"):
                                continue
                            try:
                                if kind == "PanicStmt":
                                    ces._ces.report_fatal(
                                        4009, src, getattr(inner, "line", 0) or 0, 0, at=inner
                                    )
                                else:
                                    ces._ces.report_fatal(
                                        4009,
                                        src,
                                        getattr(inner, "line", 0) or 0,
                                        0,
                                        at=inner,
                                        situation="return",
                                    )
                            except RecoverableError:
                                pass


# ── Field-derived descent ───────────────────────────────────
# The statement and expression walks below used to name the fields they descend
# through, and the names went stale as the AST grew. These read the node's own
# dataclass fields instead, skipping the same back-references the shared node
# index skips (`ast_node_index.EXCLUDED_FIELDS`: the hoist plans alias nodes
# already in the tree). A TypeRef is not walked: it is a type, not a value.

# Defined in `control_flow_scope`, so every ordered walk shares one definition;
# the local names keep this module's walks readable.
from compiler.analyze.control_flow_scope import (  # noqa: E402
    child_values as _child_values,
    expression_children as _expression_children,
    is_clause_node as _is_clause_node,
    is_expression_node as _is_expression_node,
    is_statement_node as _is_statement_node,
    statement_blocks as _statement_blocks,
)


def _walk_nested(node, ctx) -> None:
    """Does:    walks a statement's nested statements, blocks and clauses, in field order.
    When:    _walk_stmt, after the statement's own checks; _walk_clause, after the clause's
             own expressions.
    Expects: node: a statement or clause node. ctx: the walk context tuple.
    Returns: nothing.
    Mutates: nothing of its own; the checks it reaches stamp and vouch.
    Fails:   a list mixing statements with other values walks only its clauses.
    Errors:  none of its own; every check _walk_stmt and _walk_clause reach can report.
    """
    for v in _child_values(node):
        if _is_statement_node(v):
            _walk_stmt(v, ctx)
        elif _is_clause_node(v):
            _walk_clause(v, ctx)
        elif isinstance(v, list) and v:
            if all(_is_statement_node(x) for x in v):
                _walk_block(v, ctx)
            else:
                for x in v:
                    if _is_clause_node(x):
                        _walk_clause(x, ctx)


def _walk_clause(clause, ctx) -> None:
    """Does:    walks a clause: its own expressions first (an IF's condition, a VALUE MATCH
             arm's pattern), then its body.
    When:    _walk_nested, for each clause a statement holds.
    Expects: clause: a clause node. ctx: the walk context tuple.
    Returns: nothing.
    Mutates: nothing of its own; the checks it reaches stamp and vouch.
    Fails:   never.
    Errors:  none of its own; every check _walk_expr and _walk_nested reach can report.
    """
    for e in _expression_children(clause):
        _walk_expr(e, ctx)
    _walk_nested(clause, ctx)


# The walk context is a positional tuple (slots 0–14, built per body by
# `diagnose_expr_types`). Slot 15, appended only on entering a LAMBDA, says the
# statements being walked are the lambda's own: a RETURN there answers to the
# lambda, so the enclosing method's return contract is not consulted. Every other
# check keeps the enclosing body's context (its constants, its class).
_IN_LAMBDA_SLOT = 15


def _lambda_ctx(ctx):
    """Does:    marks a walk context as inside a LAMBDA, by setting slot 15.
    When:    _walk_expr, on entering a LambdaExpr's children.
    Expects: ctx: the walk context tuple.
    Returns: ctx itself when it already has slot 15; otherwise a copy padded with None up to
             slot 15, which holds True.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Inside a lambda a RETURN answers to the lambda, so the enclosing method's return
    contract is not consulted; every other check keeps the enclosing body's context.
    """
    if len(ctx) > _IN_TASK_SLOT and ctx[_IN_TASK_SLOT]:
        # A lambda written in a task body: its RETURN answers to the lambda, not the task.
        return tuple(ctx[:_IN_LAMBDA_SLOT]) + (True, False) + tuple(ctx[_IN_TASK_SLOT + 1 :])
    if len(ctx) > _IN_LAMBDA_SLOT:
        return ctx
    return tuple(ctx) + (None,) * (_IN_LAMBDA_SLOT - len(ctx)) + (True,)


# Slot 16, appended only on entering a PARALLEL body, says the statements being walked are
# a task's own (I.L.ii(d)): a task body is a VOID body, so a RETURN there answers to the
# task, never to the enclosing method. A LAMBDA written in a task clears it again.
_IN_TASK_SLOT = 16


def _task_ctx(ctx):
    """Does:    marks a walk context as inside a PARALLEL body, by setting slot 16.
    When:    _walk_stmt, before walking a ParallelStmt's body.
    Expects: ctx: the walk context tuple.
    Returns: a copy padded with None up to slot 16, which holds True; slot 15 (in a lambda)
             is kept, so a task written in a lambda is still a task.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    base = tuple(ctx[:_IN_TASK_SLOT]) + (None,) * max(0, _IN_TASK_SLOT - len(ctx))
    return base + (True,) + tuple(ctx[_IN_TASK_SLOT + 1 :])


def _in_task(ctx) -> bool:
    """Does:    tests whether a walk context is a PARALLEL body's own (not a lambda's in it).
    When:    _walk_stmt, before applying the enclosing method's RETURN checks.
    Expects: ctx: the walk context tuple.
    Returns: True when slot 16 exists and is set.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return len(ctx) > _IN_TASK_SLOT and bool(ctx[_IN_TASK_SLOT])


def _in_lambda(ctx) -> bool:
    """Does:    tests whether a walk context is inside a LAMBDA body.
    When:    _walk_stmt, before applying the enclosing method's RETURN checks.
    Expects: ctx: the walk context tuple.
    Returns: True when slot 15 exists and is set.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return len(ctx) > _IN_LAMBDA_SLOT and bool(ctx[_IN_LAMBDA_SLOT])


def _walk_block(stmts: list, ctx) -> None:
    """Does:    walks each statement of a block in order.
    When:    diagnose_expr_types for every body; _walk_nested and _walk_expr for nested
             blocks.
    Expects: stmts: a list of statements. ctx: the walk context tuple.
    Returns: nothing.
    Mutates: nothing of its own; the checks it reaches stamp and vouch.
    Fails:   never.
    Errors:  none of its own; every check _walk_stmt reaches can report.
    """
    for s in stmts:
        _walk_stmt(s, ctx)


def _walk_stmt(stmt, ctx) -> None:
    """Does:    checks one statement: marks an exempt complex-literal RHS, walks every
             expression it holds, runs the statement-level checks, then recurses into its
             nested blocks and clauses.
    When:    _walk_block, _walk_nested, and _walk_expr for a statement inside an expression.
    Expects: stmt: a statement node. ctx: the walk context tuple diagnose_expr_types builds
             (0 expression types, 2 class names, 3 source file, 4 enclosing callable, 5
             class, 6 classes by name, 7 local classes, 8 interface names, 9 conversion
             registry, 10 assignment targets, 11 callee index, 12 type hierarchy, 13 struct
             names, 14 a conversion OPERATOR's target, 15 the in-LAMBDA flag).
    Returns: nothing.
    Mutates: `_complex_rhs_ok` on a complex literal at the top of a declaration, assignment
             or RETURN; the verdict ledger (STRING_NOT_MUTATED); whatever its checks stamp.
    Fails:   the RETURN checks are skipped outside a method and inside a LAMBDA.
    Errors:  E8014 for a write through a subscript of a bare String, fatal, so the build
             fails. Its checks report their own codes, among them E4014 (FOR bounds), E5025,
             E4115 (loop counter width), E2020/E3023, W10096, W10097, E2017, E2052/E2053,
             E2151, E5013/E5022/E5009,
             E4012, E4013, E4031, E2057/E2074 for PANIC arguments, E2002, E1027 and E2007.

    Operator legality runs first: every expression the statement holds is checked before any
    destination-conformance check, so `int32 r = f32 BAND i32` reports the missing operator
    (E2031), not a narrowing it cannot fix (E2007). An operator that does not exist has no
    result, and a result that does not exist cannot conform to anything. Only the expression
    walk moved; the nested-block recursion stays last, so an enclosing statement still
    reports before the statements inside it. The expressions and nested parts are read from
    the node's own fields: the named lists this replaced missed an indexed assignment's
    target, a REPEAT count, a SYNCHRONIZED mutex, a C-style FOR's condition, init and step,
    VALUE MATCH's DEFAULT arm, both WHEN IMPLEMENTS arms and every VALUE MATCH arm's
    pattern.
    """
    expr_types = ctx[0]
    source_file = ctx[3] if len(ctx) > 3 else ""
    # E2120 (SCAFFOLD, number/complex) — a bare two-part complex literal is
    # allowed only as the top-level RHS of an assignment / vardecl. Mark that
    # one position exempt so the _walk_expr check below skips it; every other
    # (nested) occurrence is rejected. The RHS field is `init` on a VarDecl and
    # `expr` on an Assign/SelfAssign.
    if isinstance(stmt, VarDecl):
        _mark_complex_rhs_ok(getattr(stmt, "init", None))
    elif isinstance(stmt, (AssignStmt, SelfAssignStmt)):
        _mark_complex_rhs_ok(getattr(stmt, "expr", None))
    elif isinstance(stmt, ReturnStmt):
        # A RETURN value is the same whole-value (not sub-operand) position as an
        # assignment RHS — `RETURN (rp + ip im)` is the kernel's complex-construct
        # idiom. (RETURN always parenthesizes its value, but parses its own parens
        # so the inner node isn't tagged — exempt it here.)
        _mark_complex_rhs_ok(getattr(stmt, "expr", None))
    elif isinstance(stmt, MultiReturnStmt):
        for _e in getattr(stmt, "exprs", None) or []:
            _mark_complex_rhs_ok(_e)
    # ── OPERATOR LEGALITY RUNS FIRST ──────────────────────────────────────────
    #
    # This block does not sit at the BOTTOM of this function, after every
    # statement-level destination-conformance check. That order would tell the
    # developer to convert their way out of an operator that does not exist:
    #
    #     int32   r = f32 BAND i32     ->  E2007  "narrowing conversion requires…"
    #     float32 r = f32 BAND i32     ->  E2031  "bitwise operators require integer operands"
    #
    # One expression, two sentences, chosen by the slot — and the E2007 remedy
    # ("add a conversion") cannot possibly work, because `BAND` is not defined on
    # a float at any width. An operator that does not exist has no result, and a
    # result that does not exist cannot conform to anything; so operand legality
    # is answered BEFORE the destination is consulted, at every position — a
    # declaration, an assignment, a return, an indexed write.
    #
    # Only the EXPRESSION attributes run first. The nested-BLOCK recursion stays at
    # the bottom, so an enclosing statement is still reported before the
    # statements inside it — moving that too would have an error deep in an `IF`
    # body outrank the condition that guards it.
    #
    # Every expression the statement holds, in field order, so an indexed
    # assignment's TARGET, a REPEAT count, a SYNCHRONIZED mutex and a C-style FOR's
    # condition are checked too.
    for e in _expression_children(stmt):
        _walk_expr(e, ctx)
    # E4014 — a FOR loop counts, so its bounds must be whole numbers.
    if isinstance(stmt, ForStmt):
        _check_for_bounds(stmt, expr_types, source_file)
    # E4115 — a loop counter narrower than the bound it runs to.
    if isinstance(stmt, (WhileStmt, DoWhileStmt, CStyleForStmt)):
        _check_loop_counter_width(stmt, expr_types, source_file)
    # E5025 — object-array slot relocation must use `:=` (move), not `=`.
    if isinstance(stmt, IndexedAssignStmt):
        _check_object_array_slot_relocation(stmt, ctx)
        # E8014 — String is immutable: `s[i] = x` is not allowed. The String
        # subscript yields a value, not an lvalue, so this slips to a raw clang
        # reject ('expression is not assignable'). Fire a clean diagnostic. The
        # indexed target's `.obj` must type to String; the mutable text classes
        # (DynamicString / DynamicByteBuffer) write through their `.data`
        # value-array field, not a String, so they are unaffected.
        _tgt = getattr(stmt, "target", None)
        _obj = getattr(_tgt, "obj", None) if _tgt is not None else None
        if _obj is not None and ces._ces:
            _ot = resolved_of(expr_types, _obj)
            # Must be a bare String — NOT `String[]` (assigning to a String-array
            # element, `argv[i] = s`, is legal; only the String itself is immutable)
            # and NOT `String[m,n]` (an N-D String CELL is a slot, exactly like the
            # 1-D element above — writing it replaces the cell's handle, it does not
            # mutate a String in place). Without the is_ndarray guard this fired on
            # every `names[i,j] := "…"`, masking E5025 on the line below.
            if head_name(_ot) == "String" and not is_dynamic_array(_ot) and not is_ndarray(_ot):
                ces._ces.report_fatal(8014, source_file, getattr(stmt, "line", 0) or 0, 0)
            else:
                # The positive branch: the written receiver is proven, and not a String.
                from compiler.analyze.acceptance.proof import is_proven

                if is_proven(_ot):
                    _vouch(stmt, "STRING_NOT_MUTATED")
    # E2020 / E3023 — the reassignment + field-init arm of the unified
    # `=`/`:=` rule. Covers bare-name reassignment (`s = expr`) and self-field
    # init/write (`.field = CREATE …`); both carry `expr`/`op`/`chain`.
    if isinstance(stmt, (AssignStmt, SelfAssignStmt)):
        cn = ctx[2] if len(ctx) > 2 else set()
        inames = ctx[8] if len(ctx) > 8 else set()
        _check_assign_init_form(
            stmt, expr_types, cn, inames, source_file, ctx[5] if len(ctx) > 5 else None
        )
    # E2020 / E3023 — the indexed-target arm (`arr[i] = owning`).
    if isinstance(stmt, IndexedAssignStmt):
        cn = ctx[2] if len(ctx) > 2 else set()
        inames = ctx[8] if len(ctx) > 8 else set()
        _check_indexed_assign_init_form(
            stmt, expr_types, cn, inames, source_file, ctx[5] if len(ctx) > 5 else None
        )
    # W10096 — the ASSIGNMENT arm of the conversion rule. All three scalar
    # forms; the declaration arm is `_check_numeric_coercion` under `VarDecl`.
    if isinstance(stmt, (AssignStmt, SelfAssignStmt, IndexedAssignStmt, MultiAssignStmt)):
        _check_assign_coercion(
            stmt,
            expr_types,
            ctx[10] if len(ctx) > 10 else {},
            source_file,
            ctx[14] if len(ctx) > 14 else None,
            _ctx_scope(ctx),
        )
    # W10097 — provable arithmetic overflow. Both slots carrying a DECLARED
    # type — the declaration and the assignment. (A RETURN has one too, but the
    # constant-locals environment is per-body and a returned expression is the
    # least likely to be built from them; added later if the corpus wants it.)
    if isinstance(stmt, VarDecl) and getattr(stmt, "init", None) is not None:
        _check_arith_overflow(
            stmt.init, stmt.type, ctx[4] if len(ctx) > 4 else None, expr_types, source_file
        )
    if isinstance(stmt, AssignStmt) and getattr(stmt, "expr", None) is not None:
        _tgt = (ctx[10] if len(ctx) > 10 else {}).get(getattr(stmt.expr, "nid", None))
        _check_arith_overflow(
            stmt.expr, _tgt, ctx[4] if len(ctx) > 4 else None, expr_types, source_file
        )
    # E2017 — RETURN expression type must match declared return type.
    # E2052/E2053 — RETURN value-presence + arity vs declared return.
    if isinstance(stmt, (ReturnStmt, MultiReturnStmt)) and _in_task(ctx):
        # I.L.ii(d): a task body is a VOID body. A bare RETURN ends the task (legal); a
        # value has nowhere to go, so the method's return contract is not consulted.
        _check_task_return(stmt, source_file)
    elif isinstance(stmt, ReturnStmt):
        method_or_init = ctx[4] if len(ctx) > 4 else None
        # A RETURN inside a LAMBDA returns from the lambda, not from the method
        # that holds it; the method's return contract does not apply (the walk
        # enters lambda bodies).
        if isinstance(method_or_init, MethodDecl) and not _in_lambda(ctx):
            _check_return_type(stmt, method_or_init, expr_types, source_file)
            _check_return_shape(stmt, method_or_init, source_file)
            # E2151 — a returned char literal must fit the declared char return's
            # code unit; nothing else is checked here. Skip the
            # pipe/multi/reference return shapes (as _check_return_type does).
            if not (
                getattr(method_or_init, "extra_returns", None)
                or getattr(method_or_init, "return_is_pipe", False)
                or getattr(method_or_init, "returns_is_reference", False)
                or getattr(method_or_init, "returns_is_mutable_reference", False)
            ):
                _check_char_conversion(
                    method_or_init.return_type,
                    getattr(stmt, "expr", None),
                    expr_types,
                    source_file,
                    getattr(stmt, "line", 0),
                    ctx[14] if len(ctx) > 14 else None,
                )
                # E10096 — the RETURN arm of the conversion rule. Rides the same
                # shape guard as the two checks above: a pipe / multi / reference
                # return is not a scalar conversion question.
                _check_return_coercion(
                    stmt,
                    expr_types,
                    _declared(method_or_init.return_type, _ctx_scope(ctx)),
                    source_file,
                    ctx[14] if len(ctx) > 14 else None,
                )
    elif isinstance(stmt, MultiReturnStmt):
        method_or_init = ctx[4] if len(ctx) > 4 else None
        if isinstance(method_or_init, MethodDecl) and not _in_lambda(ctx):
            _check_return_shape(stmt, method_or_init, source_file)
    # E5013 — FOR IN requires an array-shaped receiver in V1.
    if isinstance(stmt, ForInStmt):
        _check_for_in_array(stmt, expr_types, source_file, ctx[6] if len(ctx) > 6 else {})
    # E4012/E4020 — MATCH target must produce a value. E4013 —
    # duplicate WHEN pattern is unreachable. Covers both the
    # type-pattern MATCH (`MatchStmt`) and the value-pattern MATCH
    # (`ValueMatchStmt` — used for STATUS / enum case patterns).
    if isinstance(stmt, MatchStmt):
        _check_match_target_value(stmt, expr_types, source_file)
        _check_match_duplicate_when(stmt, source_file)
    if isinstance(stmt, ValueMatchStmt):
        if stmt.expr is not None:
            _check_match_target_value(stmt, expr_types, source_file)
        _check_value_match_duplicate(stmt, source_file)
        _check_value_match_type_arm(stmt, ctx[2] if len(ctx) > 2 else (), source_file)
    # E2057 / E2074 — `PANIC Cls(args)` constructs the error it raises, so its
    # arguments are checked against Cls's INITs exactly as a CREATE's are. It
    # was never asked: a PANIC whose arguments fit no INIT reached clang as
    # "no matching constructor" (CollisionNode's message-taking PANIC against a
    # zero-argument INIT).
    if isinstance(stmt, PanicStmt):
        _check_create_args(
            stmt,
            ctx[7] if len(ctx) > 7 else {},
            expr_types,
            source_file,
            ctx[11] if len(ctx) > 11 else None,
            ctx[12] if len(ctx) > 12 else None,
        )
    # The parent INIT a `SUPER(args)` calls, decided here as a CREATE's is, so
    # build_ir stamps it (`IrSuperInit.target`) rather than leaving the choice to
    # C++ overload resolution in the initializer list (translate request
    # super_init_target).
    if isinstance(stmt, SuperInitStmt):
        _resolve_super_init(
            stmt,
            ctx[5] if len(ctx) > 5 else None,
            expr_types,
            ctx[6] if len(ctx) > 6 else {},
            source_file,
            ctx[12] if len(ctx) > 12 else None,
        )
    # E2002 — VarDecl RHS type must match declared type.
    if isinstance(stmt, VarDecl):
        classes_by_name = ctx[6] if len(ctx) > 6 else {}
        cn = ctx[2] if len(ctx) > 2 else set()
        inames = ctx[8] if len(ctx) > 8 else set()
        _check_vardecl_type(
            stmt,
            expr_types,
            classes_by_name,
            source_file,
            ctx[13] if len(ctx) > 13 else frozenset(),
            ctx[14] if len(ctx) > 14 else None,
        )
        _check_vardecl_init_form(
            stmt,
            cn,
            inames,
            ctx[3] if len(ctx) > 3 else "",
            ctx[5] if len(ctx) > 5 else None,
            expr_types,
        )
        # Numeric coercion — constant range (E1027, extended
        # to folded literal arithmetic) + implicit-widening / narrowing-or-
        # sign-mix (E2007). Subsumes the old bare-literal-only range check.
        _check_numeric_coercion(
            stmt, expr_types, ctx[3] if len(ctx) > 3 else "", ctx[14] if len(ctx) > 14 else None
        )
        # E2151 — a char literal bound to a char slot must fit the slot's code
        # unit; that is all this call checks now (a cross-width char conversion
        # is E10096, from _check_numeric_coercion above).
        _check_char_conversion(
            stmt.type,
            stmt.init,
            expr_types,
            ctx[3] if len(ctx) > 3 else "",
            getattr(stmt, "line", 0),
            ctx[14] if len(ctx) > 14 else None,
        )
    # Statements with nested blocks and clauses — recursed AFTER the statement's
    # own checks, so an enclosing statement still reports before the statements
    # inside it. Derived from the node's fields: the names this
    # replaces missed VALUE MATCH's DEFAULT arm, both WHEN IMPLEMENTS arms, a
    # C-style FOR's init and step, and every VALUE MATCH arm's pattern (a
    # `WhenValueClause` holds `pattern`; the walk read `cond`).
    # A PARALLEL's body is a task's own: its RETURNs answer to the task (_IN_TASK_SLOT).
    _walk_nested(stmt, _task_ctx(ctx) if type(stmt).__name__ == "ParallelStmt" else ctx)


def _walk_expr(expr, ctx) -> None:
    """Does:    checks an expression tree: operands before their operator, then the per-kind
             checks (field access, subscript, CREATE, method call, collection literal,
             conversion, complex literal), then every child.
    When:    _walk_stmt and _walk_clause for each expression they hold; diagnose_expr_types
             for a CONSTANT initializer; itself, recursively.
    Expects: expr: an expression node, or None. ctx: the walk context tuple.
    Returns: nothing.
    Mutates: the verdict ledger (FORMAT_CALL_WELLFORMED, COMPLEX_PARENTHESIZED); whatever its
             checks stamp (`ConvertExpr.is_fallible` among them).
    Fails:   does nothing for None. A LAMBDA's children are walked with the in-LAMBDA
             context.
    Errors:  E2120 for a nested, unparenthesized two-part complex literal, reported without
             stopping and carrying a parenthesise fix. Its checks report their own codes,
             among them E2024, E2056, E5018, E2057, E8008, E2062, E2023, E7018, E5015, E2021,
             E8020, E8022, E5026, E2022, E2086, E2087, E2105, E2106 and every operand code of
             _check_binary and _check_unary.

    E2120 (number/complex): a two-part complex literal (`real +- coeff im`) found here is a
    nested sub-operand, since the bare top-level RHS is marked exempt in _walk_stmt, and it
    must be parenthesized so its boundary is unambiguous under a tighter operator
    (constitution I.C(f)). Pure-imaginary literals (`4im`, `im`) and parenthesized ones
    are fine. The children are read from the node's fields, so a LAMBDA's body and an N-D
    subscript's coordinates are reached too.
    """
    if expr is None:
        return
    if isinstance(expr, BinaryExpr):
        # Recurse first so children are diagnosed before the parent.
        _walk_expr(expr.left, ctx)
        _walk_expr(expr.right, ctx)
        _check_binary(expr, ctx)
        return
    src = ctx[3] if len(ctx) > 3 else ""
    if isinstance(expr, UnaryExpr):
        _walk_expr(expr.expr, ctx)
        _check_unary(expr, ctx[0], src, ctx[2])
        _check_class_unary_operand(expr, ctx)
        return
    if isinstance(expr, FieldAccess):
        # E2024 — field access on a primitive type. Method calls on
        # primitives are legal (`5->toString()`); field access is not.
        _check_non_object_field(expr, ctx[0], src)
    if isinstance(expr, IndexExpr):
        # E2056 — subscript on a scalar primitive (non-indexable).
        _check_index_receiver(expr, ctx[0], src)
        # E5018 — statically-negative literal subscript on a GENUINE
        # indexed sequence (array / String / ByteBuffer), NOT a user operator[] key.
        _check_negative_index(expr, ctx[0], src)
    if isinstance(expr, CreateExpr):
        # E2057 — CREATE arg count must match an INIT (local classes).
        local_classes = ctx[7] if len(ctx) > 7 else {}
        _check_create_args(
            expr,
            local_classes,
            ctx[0],
            src,
            ctx[11] if len(ctx) > 11 else None,
            ctx[12] if len(ctx) > 12 else None,
        )
    if isinstance(expr, MethodCallExpr):
        # E8008 — String-specific method called on a non-String primitive.
        # Runs first so the String-method case gets its more-specific message
        # before the general method-on-primitive check below fires.
        _check_string_method_on_non_string(expr, ctx[0], src)
        # E2062 — Stdio print-builtin argument-count check.
        _check_print_builtin_arity(expr, ctx[0], src)
        # E2023 — any method call on a primitive.
        _check_method_on_primitive(expr, ctx[0], src)
        # E7018 — method-call arg-count mismatch (local classes).
        _check_method_call_args(
            expr, ctx[0], ctx[7] if len(ctx) > 7 else {}, ctx[11] if len(ctx) > 11 else None
        )
        # E5015 — Array[T]->append(arg) element-type mismatch (collection arg-type).
        # BEFORE the general arg-kind check: run 2 makes `Array[int32]` a local
        # instance class, so E2021 would answer first with the generic code.
        _check_collection_append_type(
            expr,
            ctx[0],
            set(getattr(ctx[5], "type_params", []) or []) if len(ctx) > 5 else set(),
            src,
            ctx[6] if len(ctx) > 6 else None,
        )
        _check_method_arg_kinds(expr, ctx[0], ctx[7] if len(ctx) > 7 else {})
        # E2021 — wrong-type arg to a TYPE-PARAM param of an
        # instantiated generic (`Set[int32,…]->add("string")`); kernel/dep
        # generics that the local-class E2021 path skips.
        _check_generic_method_arg_type(expr, ctx[0], ctx[6] if len(ctx) > 6 else {}, src)
        # E8020 — format-template spec/type compat (`:x` on a float, …).
        if _check_format_template(expr, ctx[0], src) and _format_argument_count(expr) <= 9:
            # The positive branch: specs fit (or the runtime formats a dynamic
            # template), and at most nine arguments reach `$1`..`$9` (E8023).
            _vouch(expr, "FORMAT_CALL_WELLFORMED")
        # E5026 — `T[]->equals(other)` where T is a class/value-class that does
        # not IMPLEMENTS Equatable. Object-array (and value-class value-array)
        # equals compares element-wise via the element's own ->equals(); without
        # Equatable that lowering has no method and clang would reject. Primitives
        # (int/char/byte/float) compare structurally (memcmp/==) and are exempt.
        _check_array_equals_equatable(expr, ctx[0], ctx[6] if len(ctx) > 6 else {}, src)
    if isinstance(expr, ArrayLit):
        # E2022 — collection-literal elements must be the same type.
        _check_array_lit_uniformity(expr, ctx[0], src)
        # E10096/E2139/E2145/E2002 — each ELEMENT crosses into the slot's
        # element type and takes the scalar arm's admission.
        _check_array_lit_elements(expr, ctx[0], src, ctx[14] if len(ctx) > 14 else None)
    if isinstance(expr, ConvertExpr):
        # E2086/E2087 — `value AS/INTO T` use-site resolution.
        _check_convert_expr(expr, ctx)
    if isinstance(expr, ComplexLit):
        # E2120 (SCAFFOLD, number/complex) — a two-part complex literal
        # (`real ± coeff im`) found here is a nested sub-operand (the bare
        # top-level RHS is marked exempt in _walk_stmt) and must be
        # parenthesized so its boundary is unambiguous under a tighter operator
        # (constitution I.C(f)). Pure-imaginary literals
        # (`4im` / `im`, real is None) and parenthesized ones are fine.
        if (
            getattr(expr, "real", None) is None
            or getattr(expr, "was_parenthesized", False)
            or getattr(expr, "_complex_rhs_ok", False)
        ):
            _vouch_claim(expr, "COMPLEX_PARENTHESIZED")
        elif ces._ces:
            # `at=expr` supplies the real column and the
            # literal's extent (not a hardcoded col 0), and the
            # extent is what makes the fix possible: parenthesising needs to
            # know exactly where the literal starts and ends.
            from compiler.common.fixits import wrap_node

            _fix = wrap_node(expr, "(", ")", "parenthesise the complex literal", path=src or "")
            ces._ces.report_error(
                2120,
                src or "",
                getattr(expr, "line", 0) or 0,
                getattr(expr, "col", 0) or 0,
                stop_compilation=False,
                at=expr,
                fix=_fix,
            )
    # Recurse into every child, derived from the node's fields.
    # The six names this replaces (`obj`, `expr`, `index`, `value`, `args`,
    # `elements`) never reached a LAMBDA's body, an N-D subscript's coordinates,
    # or any expression kind that keeps its children under another name.
    if type(expr).__name__ == "LambdaExpr":
        ctx = _lambda_ctx(ctx)
    for child in _child_values(expr):
        if _is_statement_node(child):
            _walk_stmt(child, ctx)
        elif isinstance(child, list) and child and all(_is_statement_node(x) for x in child):
            _walk_block(child, ctx)
        elif isinstance(child, list):
            for e in child:
                if _is_expression_node(e):
                    _walk_expr(e, ctx)
        elif _is_expression_node(child):
            _walk_expr(child, ctx)


# ── E2086 / E2087 conversion use-site resolution ──────────────────────────
# Checked here because the evir emitter carries no error codes. A `value AS/INTO T` use
# site resolves against the merged (src,tgt)->kind registry built by the
# conversion-coherence pass. E2086: no conversion declared for the pair. E2087: `INTO`
# (lossless) demanded, but only an `AS` (lossy) conversion is declared. Both non-fatal
# (report_error). Conservative on an unresolved source type (skip rather than risk a
# false E2086) — e.g. a method-call-return source or a WHEN-IS-narrowed type-parameter
# source that expr_typing didn't reduce to the narrowed class. (The emitter's extra
# resolution fallbacks aren't replicated; their absence only ever suppresses a report,
# never invents one.)


def _vouch_conversion(expr, form_matches: bool) -> None:
    """Does:    vouches CONVERSION_EXISTS for a conversion, and CONVERSION_FORM_MATCHES
             when its AS/INTO keyword is the right one.
    When:    _check_convert_expr and _check_foreign_scalar_convert, on their positive
             branches.
    Expects: expr: the ConvertExpr. form_matches: whether the keyword fits the pair.
    Returns: nothing.
    Mutates: the program's verdict ledger, under the rule name "expr_diagnostics".
    Fails:   does nothing when no verdict ledger is open.
    Errors:  never.
    """
    from compiler.analyze.acceptance.obligations import CONVERSION_EXISTS, CONVERSION_FORM_MATCHES
    from compiler.analyze.acceptance.proof import vouch

    vouch(_program, expr, CONVERSION_EXISTS, "expr_diagnostics")
    if form_matches:
        vouch(_program, expr, CONVERSION_FORM_MATCHES, "expr_diagnostics")


_INTEGER_NAMES = primitives.names_of_kind("signed_int", "unsigned_int")


def foreign_scalar_names(program) -> frozenset:
    """Does:    names every FOREIGN_TYPE the C catalog classified as a scalar (`nfds_t`).
    When:    _check_convert_expr, deciding whether either side of a conversion is a foreign
             scalar; foreign_scalar_diagnostics.diagnose_foreign_scalars.
    Expects: program: the analyzed program, or None.
    Returns: the set of Envzn names; empty with no program or no catalog (`--single`).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return frozenset(
        tb.name
        for tb in (getattr(program, "foreign_type_binds", None) or ())
        if getattr(tb, "category", None) == "scalar"
    )


def _check_foreign_scalar_convert(
    expr, src: "str | None", tgt: "str | None", kind, scalars, source_file: str = ""
) -> None:
    """Does:    rules on `x AS F`, `x INTO F`, `f AS T` and `f INTO T` for a foreign scalar F.
    When:    _check_convert_expr, when either side is a foreign scalar.
    Expects: expr: the ConvertExpr. src, tgt: the two head names. kind: "AS" | "INTO".
             scalars: every foreign scalar's name. source_file: where the expression is.
    Returns: nothing.
    Mutates: expr.is_fallible for an AS; the acceptance ledger through _vouch_conversion.
    Fails:   a pair of the same type is admitted at once.
    Errors:  E2086 for a pair with no conversion: INTO a foreign scalar (its width is
             unknown, so no INTO can promise totality), INTO any integer but int128 out of
             one, or a partner that is not an integer. E2105 for `f AS int128`, which is
             total and owes INTO. Both are reported without stopping, and only when a CES
             engine is active.

    The one principle: a conversion is legal or illegal the same way on every platform;
    only its runtime outcome may depend on the platform.
    """
    if src == tgt:
        _vouch_conversion(expr, form_matches=True)
        return
    into_scalar = tgt in scalars
    partner = src if into_scalar else tgt
    legal = partner in _INTEGER_NAMES
    if legal and kind == "INTO":
        # Only `f INTO int128` is total on every platform: every C integer typedef of
        # 64 bits or fewer, signed or unsigned, fits it (D2).
        legal = not into_scalar and partner == "int128"
    if not legal:
        if ces._ces:
            ces._ces.report_error(
                2086,
                source_file or file_of(expr) or "",
                getattr(expr, "line", 0) or 0,
                0,
                stop_compilation=False,
                at=expr,
            )
        return
    if kind == "AS" and not into_scalar and partner == "int128":
        if ces._ces:
            ces._ces.report_error(
                2105,
                source_file or file_of(expr) or "",
                getattr(expr, "line", 0) or 0,
                0,
                stop_compilation=False,
                at=expr,
            )
        return
    if kind == "AS":
        expr.is_fallible = True
    _vouch_conversion(expr, form_matches=True)


def _check_convert_expr(expr, ctx) -> None:
    """Does:    resolves a `value AS T` / `value INTO T` use site against the conversion
             registry, stamps its fallibility, and checks that the keyword fits the pair.
    When:    _walk_expr, on each ConvertExpr.
    Expects: expr: the ConvertExpr. ctx: the walk context tuple; slot 9 is the merged
             (source, target) -> kind registry the conversion-coherence pass built.
    Returns: nothing.
    Mutates: expr.is_fallible for a fallible registered pair and for a fallible assembled
             decimal128 source; the verdict ledger through _vouch_conversion.
    Fails:   does nothing with no registry, an unresolved source type, an empty type token,
             or a type parameter its qualifier does not pin (the check is deferred to each
             template instance, never waived).
    Errors:  E2106 for `complex AS <real>`; E2086 for a pair with no registered operator;
             E2105 for a lossless pair spelled AS (a widening, a declared INTO, or a total
             decimal128 source); E2087 for INTO on a pair only an AS operator converts. Each
             is reported without stopping. A foreign-scalar pair goes to
             _check_foreign_scalar_convert. A CompilerInvariantError from _declared
             propagates.

    A type parameter pinned by its qualifier to one primitive IS that primitive inside the
    template, and the registry is keyed on concrete names, so it is resolved first: without
    that, `K IS binary` would make every `buf[i] INTO uint64` in StringKeyedDictionary an
    E2086. The enclosing method's qualifier is consulted before the class's (I.K.ix).
    A widening still needs a registered operator: an explicit conversion always lowers to an
    operator call, so an unregistered pair fails closed as E2086. Conversions
    INTO decimal128 are compiler-assembled and have no registry entry; the fallible half is
    stamped before returning, and only the total half's AS is refused. The conversions
    reference tabulates the fallible half as INTO, which disagrees with this code and with
    decimal128Smoke; that open question is not settled here. The evir emitter carries no
    error codes, so the check lives here.
    """
    registry = ctx[9] if len(ctx) > 9 else None
    if not registry:
        return
    expr_types = ctx[0]
    src_t = resolved_of(expr_types, getattr(expr, "value", None))
    if src_t is None:
        return
    # A TYPE PARAMETER pinned by its qualifier to one concrete primitive IS that
    # primitive inside the template, and the registry is keyed on concrete names
    # — so resolve before the lookup. Without this, `K IS binary` made every
    # `buf[i] INTO uint64` in StringKeyedDictionary an E2086, while the same
    # expression on a literal `binary` compiled.
    #
    # Both the enclosing CLASS and the enclosing METHOD are consulted: a generic
    # method carries its own qualifier (I.K.ix), and its parameter shadows the
    # class's of the same name.
    _encl_m = ctx[4] if len(ctx) > 4 else None
    _encl_c = ctx[5] if len(ctx) > 5 else None

    def _resolve_param(nm):
        """Does:    maps a type parameter its qualifier pins to one primitive onto that
                 primitive's name.
        When:    _check_convert_expr and _unbound_param, before the registry lookup.
        Expects: nm: a head type name, or None or "".
        Returns: the pinned primitive's name when the enclosing method, or failing that the
                 class, binds `nm` with a pinning qualifier; otherwise `nm` unchanged.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if not nm:
            return nm
        for _owner in (_encl_m, _encl_c):
            if _owner is None:
                continue
            if nm in (getattr(_owner, "type_params", None) or []):
                _pin = qualifier_pins_param_to_primitive(getattr(_owner, "qualifier", None), nm)
                if _pin:
                    return _pin
        return nm

    # A type parameter its qualifier does NOT pin has no conversion of its own:
    # which operator `src[i] INTO T` binds depends on what T is. The generic body
    # is never emitted — each instance is a concrete copy analyzed in the
    # full run, where this check sees the real pair and fails closed there. So
    # the check is deferred to the instance, never waived.
    def _unbound_param(nm):
        """Does:    tests whether a name is a type parameter of the enclosing method or class
                 that no qualifier pins to a primitive.
        When:    _check_convert_expr, to defer the check to each template instance.
        Expects: nm: a head type name, or None or "".
        Returns: True for such a parameter; False otherwise, and for None or "".
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (
            bool(nm)
            and _resolve_param(nm) == nm
            and any(
                nm in (getattr(_o, "type_params", None) or [])
                for _o in (_encl_m, _encl_c)
                if _o is not None
            )
        )

    tgt_t = _declared(getattr(expr, "target", None), _ctx_scope(ctx))
    if _unbound_param(head_name(src_t)) or _unbound_param(head_name(tgt_t)):
        return
    src = conversion_type_token(_resolve_param(head_name(src_t)), is_dynamic_array(src_t))
    tgt = conversion_type_token(_resolve_param(head_name(tgt_t)), is_dynamic_array(tgt_t))
    if not src or not tgt:
        return
    source_file = ctx[3] if len(ctx) > 3 else ""
    line = getattr(expr, "line", 0) or 0
    kind = getattr(expr, "kind", None)
    # A FOREIGN_TYPE scalar (`Nfds`). Its width is the
    # platform's, so the program cannot know it, and a conversion must be legal or
    # illegal the same way everywhere. Compiler-assembled, like decimal128 above:
    # a module-local type has no kernel CONVERSIONS host.
    _scalars = foreign_scalar_names(_program)
    if head_name(src_t) in _scalars or head_name(tgt_t) in _scalars:
        _check_foreign_scalar_convert(
            expr, head_name(src_t), head_name(tgt_t), kind, _scalars, source_file
        )
        return
    # E2106 (SCAFFOLD, number/complex) — `complex AS <real>` is a compile error:
    # projecting a complex onto a real is ambiguous (Re vs magnitude), so no
    # default is chosen (constitution I.D.i(g)). Fires before the registry
    # coherence check, which would otherwise surface the misleading generic
    # E2105 ("lossless — use INTO") because `complex INTO float64` exists.
    if kind == "AS" and head_name(src_t) == "complex" and head_name(tgt_t) in _REAL_NUMERIC_TYPES:
        if ces._ces:
            ces._ces.report_error(2106, source_file or "", line, 0, stop_compilation=False)
        return
    # A numeric widening (`int16 INTO int32`, any int → float, …) is lossless,
    # so it must NOT be requested with `AS` (E2105). It is NOT, however, exempt
    # from needing a registered operator: an explicit `x INTO T` / `x AS T`
    # ALWAYS lowers to a `<ns>::<fn>(value)` conversion-operator call (the
    # emitter has no intrinsic widening path), so a widening with no registered
    # OPERATOR INTO would emit malformed C++ (int8 INTO int32 → E9028). Fail
    # closed: an unregistered pair is a located E2086 at analysis time, never
    # reaching emit. The lossless integer/float widenings are registered as total
    # operators in PrimitiveConversions.ev.
    is_widening = primitives.widens_to(head_name(src_t) or "", head_name(tgt_t) or "")
    # Conversions INTO decimal128 are compiler-assembled (no registry operator):
    # the kernel can't construct a value-class primitive, so build_ir lowers each
    # inline. Exempt the supported sources from the E2086 "no operator" check (and
    # the AS/INTO coherence below): String (fallible parse) and the integer
    # primitives (exact widen). float/number/complex land here as they're added.
    if tgt == "decimal128" and src in _ASSEMBLED_DECIMAL_SRC:
        # STAMP THE FALLIBILITY, then return. The KEYWORD is right as written: the
        # inbound decimal set is deliberately the LOSSLESS-FALLIBLE cell —
        # "exact-when-representable, else FAILURE, never a silent round" — so it
        # is `INTO`, not `AS`.
        #
        # What matters here is the SHAPE. A fallible conversion returns the
        # pipe-XOR `(T value | STATUS status)` of I.M.i and must be consumed as
        # the condition of an `IF`/`WHILE`; using it as a plain value is E6064,
        # fired by `pipe_caller_diagnostics` off exactly this `is_fallible`
        # stamp. A REGISTERED pair gets stamped ~20 lines below, from
        # `entry.fallible`. An ASSEMBLED pair has no registry entry, so this
        # exemption stamps it itself — otherwise `decimal128 d = (f INTO
        # decimal128)` would pass analysis and emit a
        # `_EvTuple<Decimal128,_EvStatus>` into a bare `Decimal128` slot for
        # clang to refuse. Same finding, same code and same walk as a fallible
        # conversion used as a value anywhere: a conversion is the same shape as
        # a call. The TOTAL half (a ≤64-bit integer widening exactly) is not
        # stamped, because it genuinely returns a plain value.
        if src in _FALLIBLE_DECIMAL_SRC:
            expr.is_fallible = True
        # The positive branches: a decimal is assembled
        # from this source, and the form matches unless a total one is spelled AS.
        _vouch_conversion(expr, form_matches=not (kind == "AS" and src in _TOTAL_DECIMAL_SRC))
        # KEYWORD COHERENCE, checked on the way out — skipping it would let
        # `i AS decimal128` compile into a shape with no meaning (clang reporting
        # `no matching function for call to '_EvGet'`).
        #
        # ONLY THE TOTAL HALF. The split above is the authority and it states the
        # keyword directly: an integer widens exactly into decimal128's 34 digits
        # and owes an `INTO`; everything else rounds, signals `inexact`, or
        # parses, and owes an `AS`. So `AS` is wrong for the eight ≤64-bit
        # members — and RIGHT for the fallible half, which is why int128/uint128
        # are admitted where the other eight are refused, and why
        # `decimal128Smoke` spends a whole section on `float* AS decimal128`.
        #
        # NOTE, unresolved: the conversions reference tabulates the fallible half
        # as `INTO`, which disagrees with both this code and that smoke. It is not
        # settled here — deciding it either way is a language-rule change that
        # moves a designed feature, not a bug fix.
        if kind == "AS" and src in _TOTAL_DECIMAL_SRC and ces._ces:
            ces._ces.report_error(2105, source_file or "", line, 0, stop_compilation=False, at=expr)
        return
    entry = registry.get((src, tgt))
    # STAMP THE RESOLVED FALLIBILITY before any coherence verdict. The keyword
    # is the loss axis; the declaration's RETURN SHAPE is the fallibility axis
    # (I.D.viii(d)), and only the registry knows it. The value-position rule of
    # (e) — E6064 in `analyze/pipe_caller_diagnostics` — reads this flag instead
    # of re-resolving the pair, so the two checks cannot disagree about which
    # operator a use site bound. Stamped even when the coherence check below
    # then reports E2105/E2087: the pair resolved, the keyword is just wrong.
    if entry is not None and getattr(entry, "fallible", False):
        expr.is_fallible = True
    if entry is None:
        # No registered conversion operator → unconvertible (fail closed).
        if ces._ces:
            # `at=expr` — the ConvertExpr IS the offending construct, so the
            # caret covers `value INTO T` rather than pointing at column 0.
            # Mandatory; run_span_census CHECK A ratchets at=-less sites downward.
            ces._ces.report_error(2086, source_file or "", line, 0, stop_compilation=False, at=expr)
        return
    # The pair is convertible. Check AS/INTO coherence against its losslessness:
    # a widening or a declared `INTO` is lossless; a declared `AS` is lossy.
    lossless = is_widening or entry == "INTO"
    # The positive branches: the registry holds the pair, and the form matches
    # unless a lossless one is spelled AS or a lossy one INTO.
    _vouch_conversion(
        expr, form_matches=not ((kind == "AS" and lossless) or (kind == "INTO" and entry == "AS"))
    )
    if kind == "AS" and lossless:
        # `AS` implies a fallible/lossy conversion, but this pair is lossless —
        # there is no information to lose. Use `INTO`.
        if ces._ces:
            ces._ces.report_error(2105, source_file or "", line, 0, stop_compilation=False, at=expr)
        return
    if kind == "INTO" and entry == "AS":
        if ces._ces:
            ces._ces.report_error(2087, source_file or "", line, 0, stop_compilation=False, at=expr)


# ── E5025 object-array slot relocation (`:=`-for-objects) ─────────────────
# Checked here because the evir emitter carries no error codes. An object-array
# cell is handle-stored (`_ObjectArray` backing — element is String / a class /
# an interface), so `arr[i] = src` for an existing lvalue `src` would silently
# clone the owning handle; the relocation must use `:=` (move). Construction
# (`= CREATE`), clearing (`= NONE`), and rvalue results stay on `=` — they are
# genuine moves, not relocations of an existing object. This `:=`-for-objects
# rule is the one outward difference between `int32[]` and an object `T[]`.


def _check_object_array_slot_relocation(stmt, ctx) -> None:
    """Does:    rejects `arr[i] = src` that relocates an existing object into an
             object-array cell with `=`; the move is `:=`.
    When:    _walk_stmt, on each IndexedAssignStmt.
    Expects: stmt: the IndexedAssignStmt. ctx: the walk context tuple (slots 0, 2, 3, 8).
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for `:=`, for a right side that is not a VarRef, subscript, N-D
             subscript or field access (CREATE, NONE and rvalue results are genuine moves),
             or for a receiver that is not a growable (`T[]`, `T[N+]`) or N-D array of
             String, a class or an interface; a fixed `T[N]` receiver is not checked.
    Errors:  E5025, fatal, so the build fails.

    An object-array cell is handle-stored, so `=` from an existing lvalue would silently
    clone the owning handle. This `:=`-for-objects rule is the one outward difference between
    `int32[]` and an object `T[]`. 1-D and N-D cells carry the identical rule (I.J.i(d)).
    The evir emitter carries no error codes, so the check lives here.
    """
    if getattr(stmt, "op", "=") != "=":
        return
    expr = getattr(stmt, "expr", None)
    # Only an existing lvalue RHS would be clone/copied by `=`. `MultiIndexExpr`
    # is here so an N-D slot-to-slot `a[i,j] = a[k,l]` is caught too.
    if not isinstance(expr, (VarRef, IndexExpr, MultiIndexExpr, FieldAccess)):
        return
    target = getattr(stmt, "target", None)
    # An object cell is handle-stored whatever its ARITY: 1-D `a[i]` (IndexExpr)
    # and N-D `a[i,j]` (MultiIndexExpr) carry the identical relocation rule
    # (I.J.i(d) / the object-element N-D design). Both must reach the check.
    if not isinstance(target, (IndexExpr, MultiIndexExpr)):
        return
    expr_types = ctx[0]
    rt = resolved_of(expr_types, target.obj)
    # ...and the receiver may be either shape. An N-D TypeRef carries
    # `is_ndarray=True` and `is_array=False`, so testing only `is_array` (as this
    # did before object-element N-D existed) would silently skip every N-D cell.
    if rt is None or not (is_dynamic_array(rt) or is_ndarray(rt)):
        return
    name = head_name(rt)
    class_names = ctx[2] if len(ctx) > 2 else set()
    interface_names = ctx[8] if len(ctx) > 8 else set()
    if name == "String" or name in class_names or name in interface_names:
        source_file = ctx[3] if len(ctx) > 3 else ""
        if ces._ces:
            ces._ces.report_fatal(
                5025,
                file_of(stmt) or source_file or "",
                getattr(stmt, "line", 0) or 0,
                getattr(stmt, "col", 0) or 0,
                at=stmt,
            )


# ── E8020 format-template spec/type-letter linter ─────────────────────────
# Checked here because the evir emitter carries no error codes. The parser's
# E8005/E8011/E8017 family already catches placeholder-index / arg-count
# mismatches on a literal template; this is the *type-aware* check the parser
# can't make. The arg types the integer-base letters (d/x/X/o/b) accept.
# DERIVED — the hand-written set carried `char`, which is not a primitive (the
# characters are char8/char16/char32).
_FMT_NUMERIC_INT_TYPES: frozenset[str] = primitives.names_of_kind(*primitives.INT_KINDS, "char")
# `binary`/`ByteBuffer`/`DynamicByteBuffer` accept the integer-base letters
# (render each byte in that base).
_FMT_BINARY_TYPES: frozenset[str] = frozenset(
    {
        "binary",
        "ByteBuffer",
        "DynamicByteBuffer",
    }
)
# Letters that demand an integer-family / char / binary-family arg
# ('s' is universal — handled separately).
_FMT_INT_ONLY_TYPE_LETTERS: frozenset[str] = frozenset({"d", "x", "X", "o", "b"})


def _format_argument_count(expr) -> int:
    """Does:    counts the arguments a format call hands its template.
    When:    _walk_expr, vouching FORMAT_CALL_WELLFORMED only for at most nine ($1..$9).
    Expects: expr: a MethodCallExpr.
    Returns: the argument count; after the rewrite to `CREATE Formatter(...)->format(template,
             args...)` the template, the first argument, is not counted.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    args = list(getattr(expr, "args", None) or [])
    obj = getattr(expr, "obj", None)
    if isinstance(obj, CreateExpr) and obj.class_name == "Formatter":
        return max(len(args) - 1, 0)
    return len(args)


def _check_format_template(expr, expr_types: dict, source_file: str) -> bool:
    """Does:    checks a literal `format()` template's specs against its arguments: a `:` that
             opens no spec (E8022), and a type letter the argument's static type cannot take
             (E8020, e.g. `:x` on a float64).
    When:    _walk_expr, on each MethodCallExpr; tests/test_format_linter.
    Expects: expr: a MethodCallExpr, before or after the format rewrite to
             `CREATE Formatter()->format("...", <FormatArgument a>...)`. expr_types: the
             resolved expression types. source_file: where the call is.
    Returns: True when the template is well formed as far as can be known here: every spec
             judged and fitting, or a dynamic template, which the runtime formats. False
             for a method other than `format`, and for a spec that did not fit or could
             not be judged.
    Mutates: nothing.
    Fails:   a non-literal template, an empty one, and the placeholder errors the parser
             already reports (E8005, E8011, E8017) are passed over.
    Errors:  E8022, reported with stop_compilation left on, so it raises
             RecoverableError like a fatal and the build fails. E8020 through
             _check_spec_type_compat, reported without stopping.

    Only a literal (StringLit) template is linted. This is the type-aware check the parser
    cannot make. The evir emitter carries no error codes, so the check lives here.
    """
    if getattr(expr, "method", None) != "format":
        return False
    obj = getattr(expr, "obj", None)
    args = list(expr.args or [])
    if (
        isinstance(obj, CreateExpr)
        and obj.class_name == "Formatter"
        and args
        and isinstance(args[0], StringLit)
    ):
        # The call as the format rewrite leaves it (analyze/format_calls):
        # `"…"->format(a)` is `CREATE Formatter()->format("…", <FormatArgument a>)`.
        # Each argument is read back out of its FormatArgument — the value as
        # written (`format_replaced` when a value class became its `toString()`).
        obj, args = args[0], [_format_argument_value(a) for a in args[1:]]
    if not isinstance(obj, StringLit):
        return True
    tmpl = obj.value or ""
    if not tmpl:
        return True
    well_formed = True
    line = getattr(expr, "line", 0) or 0
    n = len(tmpl)
    arg_count = len(args)
    i = 0
    while i < n:
        if tmpl[i] != "$":
            i += 1
            continue
        if i + 1 < n and tmpl[i + 1] == "$":  # `$$` escape
            i += 2
            continue
        if i + 1 >= n:
            i += 1
            continue
        nxt = tmpl[i + 1]
        if not ("1" <= nxt <= "9"):
            # Parser already caught $0 / $10+ / $<non-digit>.
            i += 2 if ("0" <= nxt <= "9") else 1
            continue
        idx = int(nxt) - 1
        if idx >= arg_count:  # parser caught E8017
            i += 2
            continue
        if i + 2 >= n or tmpl[i + 2] != ":":  # no `:spec`
            i += 2
            continue
        # E8022: the `:` opens a spec, and nothing after it parses as
        # one — the runtime would swallow the colon and print nothing for it. A
        # literal colon after a placeholder is `$:`.
        if _format_spec_length(tmpl, i + 3, n) == 0 and ces._ces:
            ces._ces.report_error(8022, source_file, line, getattr(obj, "col", 0) or 0, at=obj)
            well_formed = False
            i += 3
            continue
        letter = _scan_format_spec_type_letter(tmpl, i + 3, n)
        if letter is not None and not _check_spec_type_compat(
            letter, args[idx], expr_types, source_file, line
        ):
            well_formed = False
        i += 3
    return well_formed


def _walk_format_spec(tmpl: str, start: int, end: int):
    """Does:    scans one format spec the way `Formatter.parseSpec` does: fill and align or
             align, sign, width, grouping separator, type letter.
    When:    _format_spec_length and _scan_format_spec_type_letter, the one mirror both
             read, so the length (E8022) and the letter (E8020) cannot drift apart.
    Expects: tmpl: the template. start: the index just past the spec's `:`. end: the
             template's length.
    Returns: (the index where the spec ends, its type letter or None).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    p = start
    if p + 1 < end and tmpl[p + 1] in ("<", ">", "^"):  # fill+align
        p += 2
    elif p < end and tmpl[p] in ("<", ">", "^"):  # align
        p += 1
    if p < end and tmpl[p] in ("+", "-"):  # sign
        p += 1
    while p < end and "0" <= tmpl[p] <= "9":  # width
        p += 1
    if p < end and tmpl[p] in (",", "_"):  # grouping separator
        p += 1
    letter = None
    if p < end and tmpl[p] in ("d", "x", "X", "o", "b", "s"):
        letter = tmpl[p]
        p += 1
    return p, letter


def _format_spec_length(tmpl: str, start: int, end: int) -> int:
    """Does:    counts the characters `Formatter.parseSpec` consumes from `start`.
    When:    _check_format_template, to find a `:` that opens an empty spec (E8022).
    Expects: tmpl, start, end: as _walk_format_spec takes them.
    Returns: the spec's length; 0 when the spec is empty.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _walk_format_spec(tmpl, start, end)[0] - start


def _scan_format_spec_type_letter(tmpl: str, start: int, end: int):
    """Does:    reads a format spec's type letter.
    When:    _check_format_template, before the E8020 type check.
    Expects: tmpl, start, end: as _walk_format_spec takes them.
    Returns: one of d, x, X, o, b, s; None when the spec has no type letter.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _walk_format_spec(tmpl, start, end)[1]


def _format_argument_value(a):
    """Does:    recovers the value a format argument was written as, from the FormatArgument
             CREATE the format rewrite built around it.
    When:    _check_format_template, reading the rewritten call's arguments.
    Expects: a: one argument of the rewritten format call.
    Returns: `format_replaced` when a value class became its `toString()`, else the CREATE's
             first argument; `a` itself when it is not such a CREATE or has no arguments.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(a, CreateExpr) and getattr(a, "format_arg", False):
        replaced = getattr(a, "format_replaced", None)
        if replaced is not None:
            return replaced
        if a.args:
            return a.args[0]
    return a


def _check_spec_type_compat(
    letter: str, arg, expr_types: dict, source_file: str, line: int
) -> bool:
    """Does:    checks that a format spec's type letter fits its argument's static type: the
             integer-base letters d, x, X, o, b take an integer, a char or a binary-family
             value; `s` takes anything.
    When:    _check_format_template, for each spec with a type letter.
    Expects: letter: the spec's type letter. arg: the argument expression. expr_types: the
             resolved expression types. source_file, line: where the call is.
    Returns: True only when it judged the letter and it fits, the positive branch a proof
             reads; False otherwise.
    Mutates: nothing.
    Fails:   returns False without reporting when the argument's type is unresolved,
             unknown, or an array.
    Errors:  E8020 for a letter the type cannot take, reported without stopping.
    """
    at = resolved_of(expr_types, arg)
    if at is None or is_dynamic_array(at):
        return False
    tn = head_name(at)
    if tn is None or tn == "?":
        return False
    if letter == "s":  # `:s` is universal
        return True
    if letter in _FMT_INT_ONLY_TYPE_LETTERS:
        if tn in _FMT_NUMERIC_INT_TYPES or tn in _FMT_BINARY_TYPES:
            return True
        if ces._ces:
            ces._ces.report_error(8020, source_file or "", line, 0, stop_compilation=False)
        return False
    return True


# ── Diagnostic fires ──────────────────────────────────────────────────────


def _mark_complex_rhs_ok(expr) -> None:
    """Does:    exempts a bare two-part complex literal at a whole-value position from the
             E2120 parenthesis rule.
    When:    _walk_stmt, on a declaration's init, an assignment's value and each RETURN
             value, before the expressions are walked.
    Expects: expr: the value expression, or None.
    Returns: nothing.
    Mutates: sets `_complex_rhs_ok` on the literal, which _walk_expr reads.
    Fails:   does nothing unless `expr` itself is an unparenthesized complex literal with a
             real part; a literal nested inside a larger expression is not exempted.
    Errors:  never.
    """
    if (
        isinstance(expr, ComplexLit)
        and getattr(expr, "real", None) is not None
        and not getattr(expr, "was_parenthesized", False)
    ):
        setattr(expr, "_complex_rhs_ok", True)


_COMPLEX_ARITH_OPS: frozenset[str] = frozenset({"+", "-", "*", "/"})


def _produces_complex(expr, expr_types) -> bool:
    """Does:    tests whether an expression evaluates to a `complex`.
    When:    _check_binary, for the E2118 ordering check; itself, recursively.
    Expects: expr: an expression, or None. expr_types: the resolved expression types.
    Returns: True for an expression typed `complex`, a complex literal, `+ - * /` with a
             complex side, or unary minus on a complex; False otherwise and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Complex literals stay untyped until build_ir fills them, so the analyzer cannot type
    them on its own. A fully numeric expression that never touches a complex term is not
    complex, so this stays narrow. Unary minus once read a field no node has, so `-c < x`
    escaped E2118 to clang.
    """
    if expr is None:
        return False
    t = resolved_of(expr_types, expr)
    if head_name(t) == "complex":
        return True
    if isinstance(expr, ComplexLit):
        return True
    if isinstance(expr, BinaryExpr) and expr.op in _COMPLEX_ARITH_OPS:
        return _produces_complex(expr.left, expr_types) or _produces_complex(expr.right, expr_types)
    if isinstance(expr, UnaryExpr) and getattr(expr, "op", None) == "-":
        # A UnaryExpr holds its operand in `expr`: `-c` is complex when `c` is, so
        # `-c < x` is refused by E2118 rather than reaching clang.
        return _produces_complex(expr.expr, expr_types)
    return False


def _fixed_nd_dims(resolved) -> list:
    """Does:    reads the written extents of a FIXED N-D array: `T[3,4]` -> [3, 4].
    When:    _check_ndarray_arith, comparing two fixed operands' shapes.
    Expects: resolved: a ResolvedType, or None.
    Returns: the extents as a list; [] for anything but a fixed N-D array, including the
             type spine `T[,]`, which names a rank and no extents.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.analyze.resolve_names import _unreferenced

    current = _unreferenced(resolved)
    if current is None or current.kind is not TypeKind.FIXED_NDARRAY:
        return []
    return [d.value for d in current.dims]


def _check_ndarray_arith(e: BinaryExpr, expr_types: dict, source_file: str) -> None:
    """Does:    checks element-wise `+`, `-`, `*` on N-D arrays: a numeric element, both sides
             N-D, equal rank, and equal extents when both are fixed.
    When:    _check_binary, for `+`, `-` and `*`.
    Expects: e: the BinaryExpr. expr_types: the resolved expression types. source_file:
             where it is.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when neither side is N-D, so scalar arithmetic is untouched, and
             reports nothing with no CES engine.
    Errors:  E2132 for a non-primitive element, asked first since it is the more basic
             complaint; E2125 for a shape mismatch, including an N-D array against a scalar
             (no broadcast in V1; stride-0 broadcast is V2). Both fatal, so the build fails.
    """
    lt = resolved_of(expr_types, e.left)
    rt = resolved_of(expr_types, e.right)
    l_nd = lt is not None and is_ndarray(lt)
    r_nd = rt is not None and is_ndarray(rt)
    if not (l_nd or r_nd):
        return

    # E2132 — the ELEMENT must be numeric. Whole-array `+`/`-`/`*` is defined
    # element-wise (Hadamard), which is meaningless for a String / class / struct
    # cell; the object backing deliberately omits the operators, so without this
    # the user would get a raw clang template error instead of a located
    # diagnostic. Checked BEFORE conformance: a wrong element type is the more
    # fundamental complaint, and E2125 ("same shape") would be a confusing lead.
    # Element-type check, not backing-type: a BLITTABLE struct element has no
    # `operator+` either, so "non-primitive" is exactly the right gate.
    for t in (lt, rt):
        if t is None or not is_ndarray(t):
            continue
        elem = head_name(t)
        if elem is not None and not primitives.is_primitive(elem):
            if ces._ces:
                line = (
                    getattr(e, "line", 0)
                    or getattr(e.left, "line", 0)
                    or getattr(e.right, "line", 0)
                    or 0
                )
                ces._ces.report_fatal(2132, source_file or "", line, 0)
            return

    ok = l_nd and r_nd and len(array_dims(lt)) == len(array_dims(rt))
    if ok:
        ld = _fixed_nd_dims(lt)
        rd = _fixed_nd_dims(rt)
        if ld and rd and ld != rd:  # both fixed → dims must match (compile-time)
            ok = False
    if not ok and ces._ces:
        line = (
            getattr(e, "line", 0) or getattr(e.left, "line", 0) or getattr(e.right, "line", 0) or 0
        )
        ces._ces.report_fatal(2125, source_file or "", line, 0)


def _check_binary(e: BinaryExpr, ctx) -> None:
    """Does:    sends a BinaryExpr to the operand checks of its operator family: N-D
             arithmetic, bitwise and shift, `#`, wrapping, BEQUALS/BNEQUALS, set algebra,
             comparison, approximate equality, value-class and class arithmetic, `^`.
    When:    _walk_expr, after both operands have been walked.
    Expects: e: the BinaryExpr. ctx: the walk context tuple (slots 0, 1, 2, 3, 6, 7).
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an operator no family tracks, and reports nothing with no
             CES engine.
    Errors:  directly, each fatal so the build fails: E2118 (ordering on a complex or a
             boolean), E2025 (a char against a number, complex, decimal or float; a boolean
             equated with another primitive), E8013 (String `==`), E2168 (array `==`),
             E2069 (`==` on a module class), E2060 (ordering on a module class with no
             ordering operator), E2119 (a non-numeric or not decimal-clean `≈`/`≉`
             operand), E2019 (an arithmetic operator the value class does not define),
             E2084 (non-numeric `^`). Through its checks: E2125, E2132, E2031, E2153, E2134,
             E2034-E2036, E2121, E2060, E2061 and the comparison and operator-validity
             codes.

    Comparison: E2118 for complex comes first so it gets its dedicated message; `number` is
    ordered (I.D.g.v) and must not be re-added there. A char compares only with a code point
    or an integer (I.D.i(b.ii)), so a float is a refused partner. A boolean has no order and
    equals only a boolean (I.D.i(b.iii)). String `==` is rejected (I.E.iii.c). E2069
    and E2060 key on the module's own classes, not kernel ones. The value-class arithmetic
    refusal is asked before E2121 ("decimal stays clean"),
    since an operator that does not exist cannot have a clean counterpart.
    """
    expr_types, cloneable, class_names, source_file = ctx[:4]
    op = e.op
    # N-D element-wise arithmetic conformance (E2125) — keep clang from ever
    # seeing a `+`/`-`/`*` between mismatched `_NdArray<…>` types.
    if op in ("+", "-", "*"):
        _check_ndarray_arith(e, expr_types, source_file)
    if op in _BITWISE_BINARY_OPS:
        _check_integer_operand(e.left, expr_types, op, side="left", source_file=source_file)
        _check_integer_operand(e.right, expr_types, op, side="right", source_file=source_file)
        return
    # Hash-combine `#` (I.F.ii(a)) — WordKey operands only.
    if op == "#":
        _check_hash_operand(e.left, expr_types, "left operand", source_file, class_names)
        _check_hash_operand(e.right, expr_types, "right operand", source_file, class_names)
        return
    # Wrapping operators (&+ &- &*, I.F.ii(a.iv)) — integer operands only.
    if op in _WRAP_BINARY_OPS:
        _check_wrap_operand(e.left, expr_types, op, side="left", source_file=source_file)
        _check_wrap_operand(e.right, expr_types, op, side="right", source_file=source_file)
        return
    # L-1 anchor: BEQUALS / BNEQUALS reject non-primitive operands.
    # When operands are float, the emitter handles the bit-cast lowering.
    # When operands are non-primitive (String, class, struct), reject.
    if op in _BIT_EQ_OPS:
        _check_primitive_operand(e.left, expr_types, op, side="left", source_file=source_file)
        _check_primitive_operand(e.right, expr_types, op, side="right", source_file=source_file)
        return
    # L-15.2: set-algebra operators require Set-typed operands of the
    # same element type.
    if op in _SET_ALGEBRA_OPS:
        _check_setop_operands(e, expr_types, cloneable, class_names, source_file=source_file)
        return
    # E2025: comparison operands must be type-compatible at the
    # "obvious-mismatch" tier (primitive↔String, primitive↔class,
    # String↔class). Primitive↔primitive and class↔class are skipped
    # — implicit widening and inheritance dispatch own those compatibility
    # checks respectively.
    if op in _COMPARISON_BINARY_OPS:
        # E2118 — ordering `<`/`<=`/`>`/`>=` on a `complex` operand is a compile
        # error: ℂ has no canonical total order (I.D.g.v). Fires before
        # _check_comparison_operands so the complex case gets the dedicated
        # message rather than the generic clang catch-all (E9028). `==`/`!=`
        # stay valid (complex is Equatable).
        #
        # COMPLEX ONLY — the predicate is `_produces_complex` alone. `number`
        # ordering is deliberately not checked, because `number` IS ordered
        # (I.D.g.v): it lowers to Number.isLessThan /
        # isLessThanOrEqual via _NUMBER_OP_METHOD. Do not re-add `number` here.
        if op in _ORDER_OPS and (
            _produces_complex(e.left, expr_types) or _produces_complex(e.right, expr_types)
        ):
            if ces._ces:
                line = (
                    getattr(e, "line", 0)
                    or getattr(e.left, "line", 0)
                    or getattr(e.right, "line", 0)
                    or 0
                )
                ces._ces.report_fatal(2118, source_file or "", line, 0)  # raises
        # E2025 — a CODE POINT against a VALUE-CLASS-BACKED partner
        # (`number`, `decimal128`, `complex`) is not a comparison the language
        # defines. I.D.i(b.ii) gives a char "the six comparisons, which order
        # code points"; a `number` is not a code point, and the lowering does
        # not exist — `Number::isLessThan(char32_t)` has no overload — so all
        # 42 of these cases were admitted here and refused by clang.
        # E2118 keeps the `complex` ORDERING sentence (ℂ has no order at all);
        # everything else reaching here is "incompatible types in comparison".
        _lt = resolved_of(expr_types, e.left)
        _rt = resolved_of(expr_types, e.right)
        _lp = (
            primitives.get(primitives.canonical(head_name(_lt) or "") or "")
            if _lt is not None
            else None
        )
        _rp = (
            primitives.get(primitives.canonical(head_name(_rt) or "") or "")
            if _rt is not None
            else None
        )
        # `float` is in the partner set: I.D.i(b.ii) enumerates a code point's comparison partners
        # as "another code point of the same width or an integer" — a float is
        # neither, and `char32_t < double` is a C++ arithmetic comparison over a
        # code-unit number, not a question about text. The rule
        # names the legal set, so this is the same refusal the value classes take, under the
        # same code.
        _vc = ("number", "complex", "decimal", "float")
        if (
            _lp is not None
            and _rp is not None
            and (
                (_lp.kind == "char" and _rp.kind in _vc) or (_rp.kind == "char" and _lp.kind in _vc)
            )
        ):
            if ces._ces:
                _line = (
                    getattr(e, "line", 0)
                    or getattr(e.left, "line", 0)
                    or getattr(e.right, "line", 0)
                    or 0
                )
                ces._ces.report_fatal(
                    2025, source_file or "", _line, getattr(e, "col", 0) or 0, at=e
                )
        # ── I.D.i(b.iii) — a BOOLEAN has no ORDER, and its equality is
        # boolean-to-boolean only.
        #
        # The matrix measured all six comparisons ADMITTED against every
        # integer width, both floats and all three chars — 96 rows of a
        # question the language does not answer. `<` between two truth values
        # asks whether FALSE comes before TRUE, which is an artefact of the
        # C++ lowering, not a fact about the type; and `ok == 1` is the classic
        # truthiness bug, which reads as a comparison and is not one.
        #
        # ORDERING takes E2118 (generalized this day from "`complex`" to
        # "`complex` or `boolean`"): both are types on which the ordering
        # operators are simply not defined, which is the sentence E2118
        # already says. It fires whenever EITHER side is a boolean, including
        # boolean-against-boolean — a boolean has no order against anything.
        #
        # EQUALITY takes E2025 unchanged — the same code the char rule uses
        # for a partner that is not a code point. It fires only when the OTHER
        # side is a PRIMITIVE that is not a boolean: a String partner is
        # E8013's sentence, and a class partner E2069's.
        _bl = resolved_of(expr_types, e.left)
        _br = resolved_of(expr_types, e.right)
        _blp = (
            primitives.get(primitives.canonical(head_name(_bl) or "") or "")
            if _bl is not None
            else None
        )
        _brp = (
            primitives.get(primitives.canonical(head_name(_br) or "") or "")
            if _br is not None
            else None
        )
        _l_bool = _blp is not None and _blp.kind == "boolean"
        _r_bool = _brp is not None and _brp.kind == "boolean"
        if (_l_bool or _r_bool) and not (is_dynamic_array(_bl) or is_dynamic_array(_br)):
            _bline = (
                getattr(e, "line", 0)
                or getattr(e.left, "line", 0)
                or getattr(e.right, "line", 0)
                or 0
            )
            if op in _ORDER_OPS:
                if ces._ces:
                    ces._ces.report_fatal(
                        2118, source_file or "", _bline, getattr(e, "col", 0) or 0, at=e
                    )
            elif op in ("==", "!=") and _l_bool != _r_bool:
                _other = _brp if _l_bool else _blp
                if _other is not None and ces._ces:
                    ces._ces.report_fatal(
                        2025, source_file or "", _bline, getattr(e, "col", 0) or 0, at=e
                    )
        # E2069 — `==`/`!=` on a (module) class LHS is unsupported: pointer-
        # identity is rarely intended; value-equality belongs on a named method
        # (`recv->equals(other)`). The evir emitter carries no error codes by
        # design, so this fires at analysis time and both backends reject it.
        # Keyed on the module's own classes (class_names).
        if op in ("==", "!="):
            lt = resolved_of(expr_types, e.left)
            lname = head_name(lt) if lt is not None else None
            # E8013 — `==`/`!=` on a String compares references, not content;
            # this is a compile error (use `->equals()`), as the constitution
            # states (I.E.iii.c). It fails closed at analysis rather than at the emit
            # catch-all (E9039). Keyed on either operand
            # being a String.
            rt = resolved_of(expr_types, e.right)
            rname = head_name(rt) if rt is not None else None
            if "String" in (lname, rname):
                if ces._ces:
                    ces._ces.report_fatal(8013, source_file or "", getattr(e, "line", 0) or 0, 0)
            # E2168 — `==`/`!=` on a native array (`T[]`, `T[N]`, `T[N+]`, N-D).
            # No array backing defines `operator==`, so this reached clang as
            # E9028 ("invalid operands to binary expression"). Value-equality is
            # `a->equals(b)` (I.J.i(e.i)): a length check, then one memcmp for a
            # unique-representation element. EMPTY on either side is the absence
            # test, not a content compare, and is left to its own rules.
            if (_is_native_array_type(lt) or _is_native_array_type(rt)) and not (
                type(e.left).__name__ == "NoneLit" or type(e.right).__name__ == "NoneLit"
            ):
                if ces._ces:
                    ces._ces.report_fatal(
                        2168,
                        file_of(e) or source_file or "",
                        getattr(e, "line", 0) or 0,
                        getattr(e, "col", 0) or 0,
                        at=e,
                    )  # raises
            # Key on the MODULE's OWN classes (local_class_names, ctx[7]) exactly
            # like the emitter's _implementing_classes — NOT all 170 incl. kernel
            # deps, else `String == String` (a kernel class) would wrongly fire.
            local_class_names = ctx[7] if len(ctx) > 7 else {}
            if lname is not None and lname != "?" and lname in local_class_names:
                line = getattr(e.left, "line", 0) or 0
                if ces._ces:
                    ces._ces.report_fatal(2069, source_file or "", line, 0)  # raises
        # E2060 — an ORDERING operator on a class LHS needs an ordering operator
        # method on that class. Must live HERE, inside the comparison branch:
        # _COMPARISON_BINARY_OPS returns below, so the arithmetic check further
        # down is unreachable for `<`/`>`/`<=`/`>=`. Without this the expression
        # passes analyze and dies at clang with "invalid operands to binary
        # expression", naming C++ types the developer never wrote.
        #
        # Any ONE of the four satisfies all four: the emitter derives the missing
        # ones from `__op_lt__`, which is what lets a class declare `operator <`
        # alone. Keyed on the module's own classes for the same reason E2069 is —
        # kernel types (String, decimal128) have their own operator paths and must
        # not be caught here.
        if op in _ORDER_OPS:
            lt = resolved_of(expr_types, e.left)
            lname = head_name(lt) if lt is not None else None
            classes_by_name = ctx[6] if len(ctx) > 6 else {}
            local_class_names = ctx[7] if len(ctx) > 7 else {}
            if (
                lname is not None
                and lname != "?"
                and lname in local_class_names
                and not _class_declares_ordering(lname, classes_by_name)
            ):
                if ces._ces:
                    # `e.left` is the class-typed operand with no ordering.
                    ces._ces.report_fatal(
                        2060,
                        file_of(e.left) or source_file or "",
                        getattr(e.left, "line", 0) or 0,
                        getattr(e.left, "col", 0) or 0,
                        at=e.left,
                    )  # raises
        # E2121 — the COMPARISON half of "decimal stays clean". `_DECIMAL_CLEAN_OPS`
        # names the six comparisons, but the arithmetic call site sits below this
        # branch's `return`, so a comparison is checked here. One door, two callers.
        _check_decimal_clean(e, op, expr_types, source_file)
        _check_comparison_operands(e, expr_types, source_file)
        return
    # E2119 (SCAFFOLD, number/complex) — `≈`/`≉` are number-only relational
    # operators (constitution I.F.ii.c). A non-numeric operand (String, class,
    # boolean, complex) is a compile error. Without this the construct fell to
    # the generic clang catch-all (E9028). Numeric operands (`number` / int* /
    # float* / char / byte) widen in and pass.
    if op in _APPROX_OPS:
        lt = resolved_of(expr_types, e.left)
        rt = resolved_of(expr_types, e.right)
        lname = head_name(lt) if lt is not None else None
        rname = head_name(rt) if rt is not None else None
        # decimal128 ≈/≉ — RELATIVE-tolerance approximate equality (Decimal128.
        # closeTo). The counterpart must be decimal128 or an integer that widens
        # exactly into it; a float / number / complex / String operand keeps
        # "decimal clean" and is E2119 (rather than a clang-rejecting closeTo).
        if lname == "decimal128" or rname == "decimal128":
            for operand, nm in ((e.left, lname), (e.right, rname)):
                if (
                    nm is not None
                    and nm != "?"
                    and nm != "decimal128"
                    and nm not in _DECIMAL_APPROX_WIDEN
                ):
                    if ces._ces:
                        line = getattr(operand, "line", 0) or getattr(e, "line", 0) or 0
                        # `operand` is the side that is not decimal-clean.
                        ces._ces.report_fatal(
                            2119,
                            file_of(operand) or source_file or "",
                            line,
                            getattr(operand, "col", 0) or 0,
                            at=operand,
                        )  # raises
            return
        for operand in (e.left, e.right):
            t = resolved_of(expr_types, operand)
            name = head_name(t) if t is not None else None
            if name is not None and name != "?" and name not in _APPROX_VALID_TYPES:
                if ces._ces:
                    line = getattr(operand, "line", 0) or getattr(e, "line", 0) or 0
                    # `operand` is the non-numeric side.
                    ces._ces.report_fatal(
                        2119,
                        file_of(operand) or source_file or "",
                        line,
                        getattr(operand, "col", 0) or 0,
                        at=operand,
                    )  # raises
        return
    # E2019 — an arithmetic operator the VALUE CLASS DOES NOT DEFINE. Asked BEFORE
    # E2121 because an operator that does not exist cannot have a clean
    # counterpart: "which counterpart does `%` want" is unanswerable when `%` is
    # not an operation on a `Decimal128` at all. Same precedence as for the
    # destination — legality first, conformance second.
    #
    # `expr_typing.VALUE_CLASS_ARITH_OPS` is the one table, mirroring build_ir's
    # three operator maps, so the typer and this refusal cannot disagree. Today
    # that means `%` against any of the three, and `~/` against `complex` or
    # `decimal128`. Those rows typed UNKNOWN, which made every slot arm return
    # early — so `number r = f % n` was admitted in all four slots and clang
    # answered `no viable conversion` / `invalid operands`.
    if op in ("+", "-", "*", "/", "~/", "%"):
        for _vc_side in (e.left, e.right):
            _vct = resolved_of(expr_types, _vc_side)
            _vcn = (
                None
                if is_dynamic_array(_vct) or is_ndarray(_vct)
                else _value_class_of_name(head_name(_vct))
            )
            if _vcn is not None and op not in VALUE_CLASS_ARITH_OPS[_vcn]:
                if ces._ces:
                    _vcline = getattr(e, "line", 0) or getattr(_vc_side, "line", 0) or 0
                    ces._ces.report_fatal(
                        2019, source_file or "", _vcline, getattr(e, "col", 0) or 0, at=e
                    )
                break
    # E2121 — "decimal stays clean". A decimal128 operand on an
    # arithmetic/comparison op combines only with another decimal128 or a widening
    # integer; a float/number/complex counterpart would emit `d.__op_plus__(double)`
    # (etc.) that clang rejects. Mirror the E2119 ≈-clean check. Integer operands
    # widen in (build_ir `_widen_into_decimal`); decimal128 op decimal128/int falls
    # through to the normal operator handling below.
    _check_decimal_clean(e, op, expr_types, source_file)
    # E2019: arithmetic operator not valid for the operand type. Narrow scope —
    # fires only on String operands for ops other than `+` (which is
    # concatenation). Class-typed operands are covered by E2060 in the emitter;
    # numeric-on-numeric is fine. arithmetic ops (+, -, *, /, %) on a
    # class-typed LHS require an operator method on that class. V1 supports
    # `+`/`-` only via `OPERATOR +/-(...)` (→ __op_plus__/__op_minus__); *,/,%
    # are never overloadable. Checked here because the evir emitter carries no
    # error codes. Runs BEFORE _check_operator_validity so a class LHS gets
    # E2060/E2061; a String/non-class LHS falls through to the E2019 path.
    # Fires (raises) for a class LHS; a no-op otherwise.
    if op in {"+", "-", "*", "/", "%"}:
        _check_class_arith_operand(e, ctx)
    # E2084 — `^` (power) requires numeric operands.
    if op == "^":
        for operand in (e.left, e.right):
            t = resolved_of(expr_types, operand)
            name = head_name(t) if t is not None else None
            # `number` and `complex` are powers too: both backing classes declare
            # `OPERATOR ^`. `decimal128` does not, so it stays refused.
            if (
                name is not None
                and name != "?"
                and name not in _NUMERIC_TYPES
                and name not in _POWER_VALUE_CLASSES
            ):
                if ces._ces:
                    ces._ces.report_fatal(
                        2084, source_file or "", getattr(e, "line", 0) or 0, 0
                    )  # raises
        return
    if op in {"-", "*", "/", "~/", "%"}:
        _check_operator_validity(e, expr_types, op, source_file)
        return


def _class_declares_method(lname, method_name, classes_by_name, _seen=None) -> bool:
    """Does:    tests whether a class or its EXTENDS chain declares a method of a given name.
    When:    _class_declares_ordering, and _check_class_arith_operand for the operator
             methods (`__op_plus__` and the rest).
    Expects: lname: the class name. method_name: the method to find. classes_by_name: the
             class table. _seen: declaration ids already visited, or None.
    Returns: True when found; False when the class is unknown or no declaration in the chain
             has it.
    Mutates: _seen, when passed.
    Fails:   an EXTENDS cycle stops at the first repeated declaration.
    Errors:  never.

    Each parent is resolved by module from its edge ref, never by
    a joined name looked up again.
    """
    _seen = _seen if _seen is not None else set()
    cd = classes_by_name.get(lname)
    # Walk the declarations, each parent resolved by module from its edge ref — never a joined name
    # looked up again.
    while cd is not None and cd.nid not in _seen:
        _seen.add(cd.nid)
        if any(
            getattr(m, "name", None) == method_name for m in (getattr(cd, "methods", None) or [])
        ):
            return True
        cd = parent_declaration(cd, classes_by_name)
    return False


# Overloadable arithmetic operators → their mangled method name (the parser's
# operator table, parse/parser/decl_method.py `_parse_method_unspanned`).
# A class LHS is valid for one of these iff it (or its EXTENDS chain) declares the
# method; otherwise E2060. `%` has no operator-method form (the parser can't name
# one), so it stays non-overloadable → E2061.
_ARITH_OP_METHOD = {
    "+": "__op_plus__",
    "-": "__op_minus__",
    "*": "__op_times__",
    "/": "__op_divide__",
    # NOT the ordering operators. `<`/`>`/`<=`/`>=` never reach this map:
    # _check_binary handles _COMPARISON_BINARY_OPS and RETURNS before the
    # arithmetic dispatch below, so an entry here would be dead code that reads
    # as if comparisons were covered. They are checked in that branch instead,
    # via _class_declares_ordering.
}

# The ordering operators a class may declare, in the order the emitter prefers
# when deriving. `__op_lt__` is the canonical one.
_ORDERING_METHODS = ("__op_lt__", "__op_gt__", "__op_lte__", "__op_gte__")


def _is_native_array_type(t) -> bool:
    """Does:    tests whether a type is a native array: `T[]`, `T[N]`, `T[N+]` or N-D, not
             an element of one or an `Array[T]` wrapper class.
    When:    _check_binary, for the E2168 array `==` refusal.
    Expects: t: a ResolvedType, or None.
    Returns: resolve_names.is_array_like's answer.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return is_array_like(t)


def _class_declares_ordering(lname, classes_by_name) -> bool:
    """Does:    tests whether a class or its EXTENDS chain declares any ordering operator.
    When:    _check_binary, before E2060 on `<`, `<=`, `>`, `>=`.
    Expects: lname: the class name. classes_by_name: the class table.
    Returns: True when any of `__op_lt__`, `__op_gt__`, `__op_lte__`, `__op_gte__` is found.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Declaring `operator <` alone is the recommended form; the emitter derives the other
    three from it, so validity cannot be keyed on the exact method name. Keying it on any
    ordering operator is what lets `Money`, which declares `<` and `>`, answer `<=` and `>=`.
    """
    return any(_class_declares_method(lname, m, classes_by_name) for m in _ORDERING_METHODS)


def _check_class_arith_operand(e, ctx) -> None:
    """Does:    checks arithmetic `+ - * / %` with a class operand: the class, or its
             EXTENDS chain, must declare the matching operator method.
    When:    _check_binary, for `+`, `-`, `*`, `/`, `%`.
    Expects: e: the BinaryExpr. ctx: the walk context tuple (slots 0, 3, 6).
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when the operator method is declared, when neither side is a
             class, or with no CES engine. A class on the right is judged only when the
             left is not a class, and only for `+ - * /`.
    Errors:  E2060 for a class with no matching operator method, on whichever side holds
             it, with the `text-concat` situation and a `->format()` detail for String or
             DynamicString `+`; E2061 for `%` on a class LHS, which has no operator-method
             form. Both fatal, so the build fails.

    The check keys on a genuine class type, dependencies included, so
    `DateTime + TimeDuration` and `Matrix * Matrix` are allowed. String IS in the class
    table, so text `+` takes E2060. A primitive left with a class right, `n + s`, would reach
    the emitter as E9039 at column 0; the operator method lives on the class and the class is
    not the receiver, so it is a legality question and is refused here. The evir emitter
    carries no error codes.
    """
    expr_types = ctx[0]
    source_file = ctx[3] if len(ctx) > 3 else ""
    classes_by_name = ctx[6] if len(ctx) > 6 else {}
    op = e.op
    lt = resolved_of(expr_types, e.left)
    lname = head_name(lt) if lt is not None else None
    if lname is None or lname == "?" or lname not in classes_by_name:
        # THE OTHER OPERAND ORDER. `a + b` desugars to the LEFT operand's
        # `__op_plus__`, so this check has always keyed on the left — and a
        # PRIMITIVE left with a class right therefore fell straight through it.
        # `int32 + String` reached the emitter with no resolved type and became
        # E9039, the generic emit catch-all, at column 0: the developer got
        # "could not lower this construct to C++" for writing `n + s`.
        #
        # It cannot be made to work by any lowering — the operator method lives
        # on the class and the class is not the receiver — so this is a legality
        # question, which means it belongs here and not in the backend. It is not
        # integer-specific: a float takes the same refusal, and `boolean + String`
        # takes E2152.
        _rt = resolved_of(expr_types, e.right)
        _rname = head_name(_rt) if _rt is not None else None
        _ropm = _ARITH_OP_METHOD.get(op)
        if (
            _ropm is not None
            and _rname is not None
            and _rname != "?"
            and _rname in classes_by_name
            and not _class_declares_method(_rname, _ropm, classes_by_name)
            and ces._ces
        ):
            _rsit = _rdet = None
            if op == "+" and _rname in ("String", "DynamicString"):
                _rsit = "text-concat"
                _rdet = (
                    '`String msg = count + " items"`  ->  '
                    '`String msg := ("$1 items")->format(count)`'
                )
            ces._ces.report_fatal(
                2060,
                file_of(e.right) or source_file or "",
                getattr(e.right, "line", 0) or 0,
                getattr(e.right, "col", 0) or 0,
                at=e.right,
                situation=_rsit,
                detail=_rdet,
            )
        return
    line = getattr(e.left, "line", 0) or 0
    opm = _ARITH_OP_METHOD.get(op)
    if opm is not None:
        if _class_declares_method(lname, opm, classes_by_name):
            return  # overloaded — valid
        if ces._ces:
            # `e.left` is the class operand the operator was applied to.
            #
            # A TEXT LHS gets the `text-concat` situation, which names
            # `->format()`. This is the material W8001 used to carry as a style
            # warning; it belongs on the refusal, because `+` on text is not a
            # style choice that could be waved through — String declares no
            # `operator +` and this error is unconditional. Restricted to the
            # String pair: `ByteBuffer + ByteBuffer` is refused for the same
            # reason but its answer is `->concat()`, which is what the code's
            # generic example already shows.
            _sit = _det = None
            if op == "+" and lname in ("String", "DynamicString"):
                _sit = "text-concat"
                # W8001's example/corrected pair, verbatim. `detail` is the
                # channel for a concrete per-site line beneath the location;
                # the situation message itself is held to <=10 words, so the
                # before/after cannot live there.
                _det = (
                    '`String msg = "hello" + " " + name`  ->  '
                    '`String msg := ("hello $1")->format(name)`'
                )
            ces._ces.report_fatal(
                2060,
                file_of(e.left) or source_file or "",
                line,
                getattr(e.left, "col", 0) or 0,
                at=e.left,
                situation=_sit,
                detail=_det,
            )  # raises
    elif ces._ces:  # `%` — no operator-method form
        ces._ces.report_fatal(
            2061,
            file_of(e.left) or source_file or "",
            line,
            getattr(e.left, "col", 0) or 0,
            at=e.left,
        )  # raises


def _check_class_unary_operand(e, ctx) -> None:
    """Does:    rejects unary `-` or `+` on a class-typed operand.
    When:    _walk_expr, on each UnaryExpr.
    Expects: e: the UnaryExpr. ctx: the walk context tuple (slots 0, 3, 6).
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for other operators, for an operand whose type is unknown or not
             in the class table (number, complex, decimal and the primitives), or with no
             CES engine.
    Errors:  E2061, fatal, so the build fails.

    The parser declares only BINARY operator methods, so unary arithmetic on a class is
    never overloadable; a named method such as `->negate()` is the surface. Without this the
    emitter would apply C++ `-` to the class's owning handle, which clang rejects.
    """
    op = getattr(e, "op", None)
    if op not in ("-", "+"):
        return
    expr_types = ctx[0]
    source_file = ctx[3] if len(ctx) > 3 else ""
    classes_by_name = ctx[6] if len(ctx) > 6 else {}
    operand = getattr(e, "expr", None)
    t = resolved_of(expr_types, operand) if operand is not None else None
    name = head_name(t) if t is not None else None
    if name is None or name == "?" or name not in classes_by_name:
        return
    if ces._ces:
        line = getattr(operand, "line", 0) or getattr(e, "line", 0) or 0
        # `operand` is the class value the unary operator was applied to.
        ces._ces.report_fatal(
            2061,
            file_of(operand) or source_file or "",
            line,
            getattr(operand, "col", 0) or 0,
            at=operand,
        )  # raises


def _check_unary(
    e: UnaryExpr,
    expr_types: dict,
    source_file: str = "",
    class_names: frozenset | set = frozenset(),
) -> None:
    """Does:    sends a UnaryExpr to its operand check: `#` to the WordKey check, BNOT to the
             integer check, `++`/`--` to the numeric and lvalue checks (L-4), postfix `!`
             to the integer check.
    When:    _walk_expr, after the operand has been walked.
    Expects: e: the UnaryExpr. expr_types: the resolved expression types. source_file: where
             it is. class_names: the class names, for `#`.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for any other operator, or for a `!` operand of unknown type.
    Errors:  E2153, E2031, E2032, E2033 through its checks; E2085 for a factorial `!` on a
             non-integer, fatal, so the build fails. A check's ValueError with no CES engine
             propagates.
    """
    op = e.op
    if op == "#":
        _check_hash_operand(e.expr, expr_types, "operand", source_file, class_names)
        return
    if op == "BNOT":
        _check_integer_operand(e.expr, expr_types, op, side="operand", source_file=source_file)
        return
    if op in _INCDEC_UNARY_OPS:
        _check_numeric_operand(e.expr, expr_types, op, source_file)
        _check_lvalue_operand(e.expr, op, source_file)
        return
    # E2085 — postfix factorial `!` requires an INTEGER operand.
    if op == "!post":
        t = resolved_of(expr_types, e.expr)
        name = head_name(t) if t is not None else None
        if name is not None and name != "?" and name not in _INTEGER_TYPES:
            if ces._ces:
                ces._ces.report_fatal(
                    2085, source_file or "", getattr(e, "line", 0) or 0, 0
                )  # raises
        return


def _check_hash_operand(
    operand, expr_types: dict, side: str, source_file: str, class_names
) -> None:
    """Does:    checks that a `#` operand (both forms, I.F.ii(a)) is a WordKey: an integer,
             a char or an octet.
    When:    _check_binary for binary `#`; _check_unary for prefix `#`.
    Expects: operand: the operand expression. expr_types: the resolved expression types.
             side: the words naming it in the detail. source_file: where it is.
             class_names: the class names.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an unresolved or unknown type, for a type parameter or any
             other non-primitive that is not a class, or with no CES engine.
    Errors:  E2153 for an array, a non-WordKey primitive (a float, decimal128, number,
             complex, boolean) or a class, fatal, so the build fails; the detail names the
             operand's type.

    A WordKey's value IS a bit pattern, so mod 2^64 is a fold and not a reinterpretation. A
    type parameter's body is checked against its instantiations, and `WordKey` is the
    constraint that admits it.
    """
    t = resolved_of(expr_types, operand)
    if t is None:
        return
    name = head_name(t)
    if name is None or name == "?":  # UNKNOWN_TYPE sentinel
        return
    canon = primitives.canonical(name) or name
    if is_dynamic_array(t):
        bad = True
    elif primitives.get(canon) is not None:
        bad = canon not in _WORDKEY_TYPES
    else:
        bad = name in class_names
    if bad and ces._ces:
        ces._ces.report_fatal(
            2153,
            source_file,
            getattr(operand, "line", 0) or 0,
            getattr(operand, "col", 0) or 0,
            detail=(
                f"the `#` {side} has type `{_format_type(t)}`; "
                f"`#` takes an integer, a char or `binary`"
            ),
            at=operand,
        )


def _check_wrap_operand(
    operand, expr_types: dict, op: str, side: str, source_file: str = ""
) -> None:
    """Does:    checks that an operand of the wrapping operators `&+ &- &*` is a fixed-width
             integer (int8..int128, uint8..uint128, byte).
    When:    _check_binary, for each side of a wrapping operator.
    Expects: operand: the operand expression. expr_types: the resolved expression types. op:
             the operator. side: "left" or "right". source_file: where it is.
    Returns: nothing.
    Mutates: writes a detail line naming the operand's type to stderr.
    Fails:   does nothing for an unresolved or unknown type.
    Errors:  E2134, fatal, so the build fails, with the `<side>_operand` situation; with no
             CES engine only the stderr line is written.

    Float has no wrap (IEEE +-inf), `number` promotes and `decimal128` rounds, so a
    non-integer operand is a compile error caught here rather than in the emitter
    (phase-responsibility contract).
    """
    t = resolved_of(expr_types, operand)
    if t is None:
        return
    name = head_name(t)
    if name is None or name == "?":  # UNKNOWN_TYPE sentinel — never fire on uncertainty
        return
    if is_dynamic_array(t) or name not in _WRAP_INT_TYPES:
        import sys as _sys

        print(
            f"  detail: wrapping `{op}` {side} operand has type `{_format_type(t)}` (integer-only)",
            file=_sys.stderr,
        )
        if ces._ces:
            ces._ces.report_fatal(
                2134,
                source_file,
                getattr(operand, "line", 0) or 0,
                getattr(operand, "col", 0) or 0,
                situation=f"{side}_operand",
            )


def _check_integer_operand(
    operand, expr_types: dict, op: str, side: str, source_file: str = ""
) -> None:
    """Does:    checks that an operand of a bitwise, shift or rotate operator, or of BNOT, is
             an integer primitive (L-3).
    When:    _check_binary for BAND, BOR, BXOR and the shifts and rotates; _check_unary for
             BNOT.
    Expects: operand: the operand expression. expr_types: the resolved expression types. op:
             the operator. side: "left", "right" or "operand". source_file: where it is.
    Returns: nothing.
    Mutates: writes a detail line naming the operator, side and type to stderr.
    Fails:   does nothing for an unresolved type or the `?` sentinel.
    Errors:  E2031, fatal, so the build fails, with the `<side>_operand` situation; with no
             CES engine, a ValueError carrying the same facts.
    """
    t = resolved_of(expr_types, operand)
    if t is None:
        return
    name = head_name(t)
    is_array = is_dynamic_array(t)
    if is_array or name not in _INTEGER_TYPES:
        if name == "?":  # UNKNOWN_TYPE sentinel
            return
        # Surface the operand-type detail *with* the E2031 fire — the
        # CES-routed report_fatal carries only code + location, so the
        # operand-type info (which side, what type) lives in the extra
        # context we pass through `report_fatal`'s extra-line channel.
        # Without this, users see a bare "operands must be integer" with
        # no clue which operand or what type tripped it.
        import sys as _sys

        print(
            f"  detail: `{op}` {side} operand has type `{_format_type(t)}`",
            file=_sys.stderr,
        )
        if ces._ces:
            ces._ces.report_fatal(
                2031,
                file_of(operand) or source_file,
                getattr(operand, "line", 0) or 0,
                getattr(operand, "col", 0) or 0,
                at=operand,
                situation=f"{side}_operand",
            )
        raise ValueError(
            f"Bitwise/shift operator `{op}` requires integer primitive "
            f"operands; {side} operand has type "
            f"`{_format_type(t)}`."
        )


def _check_primitive_operand(
    operand, expr_types: dict, op: str, side: str, source_file: str = ""
) -> None:
    """Does:    checks that a BEQUALS / BNEQUALS operand is an active primitive (the L-1
             anchor), rejecting String, class and struct operands before clang sees them.
    When:    _check_binary, for each side of BEQUALS and BNEQUALS.
    Expects: operand: the operand expression. expr_types: the resolved expression types. op:
             the operator. side: "left" or "right". source_file: where it is.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an unresolved type or the `?` sentinel.
    Errors:  E2031, fatal, so the build fails, with the `<side>_operand` situation; with no
             CES engine, a ValueError.
    """
    t = resolved_of(expr_types, operand)
    if t is None:
        return
    name = head_name(t)
    if name == "?":
        return
    # BEQUALS/BNEQUALS valid on any active primitive operand.
    if primitives.is_active(name):
        return
    if ces._ces:
        # `operand` is the non-integer side of the bitwise/shift operator.
        ces._ces.report_fatal(
            2031,
            file_of(operand) or source_file,
            getattr(operand, "line", 0) or 0,
            getattr(operand, "col", 0) or 0,
            at=operand,
            situation=f"{side}_operand",
        )
    raise ValueError(
        f"`{op}` only valid on primitive operands; {side} operand has type `{_format_type(t)}`."
    )


def _check_numeric_operand(operand, expr_types: dict, op: str, source_file: str = "") -> None:
    """Does:    checks that a `++` / `--` operand is a numeric primitive (L-4).
    When:    _check_unary, for the increment and decrement operators.
    Expects: operand: the operand expression. expr_types: the resolved expression types. op:
             the operator. source_file: where it is.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an unresolved type or the `?` sentinel.
    Errors:  E2032, fatal, so the build fails; with no CES engine, a ValueError.
    """
    t = resolved_of(expr_types, operand)
    if t is None:
        return
    name = head_name(t)
    if name == "?":
        return
    if name in _NUMERIC_TYPES:
        return
    if ces._ces:
        ces._ces.report_fatal(2032, source_file, getattr(operand, "line", 0) or 0, 0)
    raise ValueError(
        f"`{op}` requires a numeric primitive operand; operand has type `{_format_type(t)}`."
    )


def _check_lvalue_operand(operand, op: str, source_file: str = "") -> None:
    """Does:    checks that a `++` / `--` operand is an lvalue (L-4): a variable, a field, a
             1-D subscript or self.
    When:    _check_unary, after the numeric check.
    Expects: operand: the operand expression. op: the operator. source_file: where it is.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  E2033 for anything else (a literal, a computed expression, a method call, a
             CREATE), fatal, so the build fails; with no CES engine, a ValueError.
    """
    if isinstance(operand, (VarRef, FieldAccess, IndexExpr, SelfRef)):
        return
    if ces._ces:
        ces._ces.report_fatal(2033, source_file, getattr(operand, "line", 0) or 0, 0)
    raise ValueError(
        f"`{op}` requires an lvalue (variable, field, or indexed) "
        f"operand; got a non-lvalue expression."
    )


def _check_match_target_value(
    stmt: "MatchStmt | ValueMatchStmt", expr_types: dict, source_file: str = ""
) -> None:
    """Does:    checks that a MATCH target produces a value, not `void`.
    When:    _walk_stmt, on each MatchStmt and each ValueMatchStmt that has a subject.
    Expects: stmt: the MatchStmt or ValueMatchStmt. expr_types: the resolved expression
             types. source_file: where it is.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an unresolved target type.
    Errors:  E4012, fatal, so the build fails; with no CES engine, a ValueError.

    E4012 and E4020 cover the same rule from two catalog categories (`control:match-void`
    and `control:match-on-non-value`); E4012 is the one reported.
    """
    t = resolved_of(expr_types, stmt.expr)
    if t is None:
        return
    name = head_name(t)
    if name != "void":
        return
    if ces._ces:
        # At the subject, the expression that produces nothing.
        ces._ces.report_fatal(
            4012,
            file_of(stmt.expr) or source_file,
            getattr(stmt.expr, "line", 0) or getattr(stmt, "line", 0) or 0,
            getattr(stmt.expr, "col", 0) or 0,
            at=stmt.expr,
        )
    raise ValueError(
        "[E4012] MATCH target expression has type `void` — "
        "only a value-producing expression may be matched."
    )


def _check_value_match_type_arm(stmt: ValueMatchStmt, class_names, source_file: str = "") -> None:
    """Does:    rejects a value-MATCH arm that names a TYPE without binding it, `WHEN Circle:`.
    When:    _walk_stmt, on each ValueMatchStmt.
    Expects: stmt: the ValueMatchStmt. class_names: the known class names. source_file:
             where it is.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  E4031 for the first arm whose pattern is a bare VarRef naming a known class,
             fatal, so the build fails; with no CES engine, a ValueError.

    A well-formed GROUP match parses as a `MatchStmt` (type + bind name). The bind-less
    spelling `WHEN Circle:` is the ENUM arm form, so it parses as a `ValueMatchStmt` and the
    type name is lowered as an EXPRESSION, emitting `if (subject == Circle)`, which clang
    rejects with "'Circle' does not refer to a value". The developer never wrote a comparison
    and never named a C++ type, so that error is unreadable. The rule needs no
    group registry: an enum case is never a class name, and a STATUS kind parses as a
    StatusLit, so a value arm whose pattern names a known class can only be the bind-less
    type arm.
    """
    for wc in getattr(stmt, "when_clauses", None) or []:
        pat = getattr(wc, "pattern", None)
        if type(pat).__name__ != "VarRef":
            continue
        name = getattr(pat, "name", None)
        if not name or name not in (class_names or ()):
            continue
        line = getattr(wc, "line", 0) or getattr(stmt, "line", 0) or 0
        if ces._ces:
            ces._ces.report_fatal(4031, source_file, line, 0)
        raise ValueError(
            f"[E4031] MATCH arm `WHEN {name}:` names a type but binds nothing — "
            f"write `WHEN {name} <name>:` to bind the member, or use an enum "
            f"case if a closed set of CASES was intended."
        )


def _check_match_duplicate_when(stmt: MatchStmt, source_file: str = "") -> None:
    """Does:    rejects a WHEN type that appears twice in one type-pattern MATCH; the second
             arm is unreachable.
    When:    _walk_stmt, on each MatchStmt.
    Expects: stmt: the MatchStmt. source_file: where it is.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with fewer than two arms. Arms compare by the type as written
             (`qualified_type_name`), so `a::X` and `b::X` differ, and generic-argument
             variants are not normalized.
    Errors:  E4013, fatal, so the build fails; with no CES engine, a ValueError naming both
             clauses.
    """
    clauses = getattr(stmt, "when_clauses", None) or []
    if len(clauses) < 2:
        return
    seen: dict[str, int] = {}
    for i, cl in enumerate(clauses):
        # The arm type as written: `a::X` and `b::X` are different arms.
        key = cl.qualified_type_name if getattr(cl, "type_name", None) else None
        if not key:
            continue
        if key in seen:
            if ces._ces:
                ces._ces.report_fatal(4013, source_file, getattr(stmt, "line", 0) or 0, 0)
            raise ValueError(
                f"[E4013] Duplicate WHEN pattern `{key}` — the "
                f"second occurrence (clause #{i + 1}) is unreachable "
                f"because clause #{seen[key] + 1} already matches it."
            )
        seen[key] = i


def _check_value_match_duplicate(stmt: ValueMatchStmt, source_file: str = "") -> None:
    """Does:    rejects a WHEN pattern that appears twice in one value MATCH, and vouches
             WHEN_UNIQUE when every arm was keyed and none repeats.
    When:    _walk_stmt, on each ValueMatchStmt.
    Expects: stmt: the ValueMatchStmt. source_file: where it is.
    Returns: nothing.
    Mutates: the verdict ledger (WHEN_UNIQUE).
    Fails:   condition-form arms and patterns _pattern_key cannot key are skipped, and then
             nothing is vouched.
    Errors:  E4013, fatal, so the build fails; with no CES engine, a ValueError naming both
             clauses.

    Only literal-flavored patterns compare; a computed or method-call pattern is a
    condition-form WHEN, where structural equality is too risky to call unreachable without
    evaluation.
    """
    clauses = getattr(stmt, "when_clauses", None) or []
    judged_all = all(
        not getattr(cl, "is_condition", False)
        and _pattern_key(getattr(cl, "pattern", None)) is not None
        for cl in clauses
    )
    if len(clauses) < 2:
        if judged_all:
            _vouch_claim(stmt, "WHEN_UNIQUE")  # one arm: nothing to repeat
        return
    seen: dict[str, int] = {}
    for i, cl in enumerate(clauses):
        if getattr(cl, "is_condition", False):
            continue  # condition-form — skip
        pat = getattr(cl, "pattern", None)
        key = _pattern_key(pat)
        if key is None:
            continue
        if key in seen:
            if ces._ces:
                ces._ces.report_fatal(4013, source_file, getattr(stmt, "line", 0) or 0, 0)
            raise ValueError(
                f"[E4013] Duplicate WHEN pattern `{key}` — the "
                f"second occurrence (clause #{i + 1}) is unreachable "
                f"because clause #{seen[key] + 1} already matches it."
            )
        seen[key] = i
    if judged_all:
        _vouch_claim(stmt, "WHEN_UNIQUE")  # every arm keyed, none repeated


def _pattern_key(pat) -> str | None:
    """Does:    makes a comparison key for a value-MATCH pattern, for duplicate detection.
    When:    _check_value_match_duplicate.
    Expects: pat: the arm's pattern expression, or None.
    Returns: a tagged key ("int:", "float:", "str:", "char:", "bool:", "status:", "ref:")
             for a literal, a STATUS kind or a bare name (usually an enum case); None for
             anything else, which may evaluate differently per call, and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if pat is None:
        return None
    if isinstance(pat, INTEGER_LITERALS):
        return f"int:{pat.value}"
    if isinstance(pat, FloatLit):
        return f"float:{pat.value}"
    if isinstance(pat, StringLit):
        return f"str:{pat.value}"
    if isinstance(pat, CharLit):
        return f"char:{pat.value}"
    if isinstance(pat, BoolLit):
        return f"bool:{pat.value}"
    if isinstance(pat, StatusLit):
        return f"status:{pat.kind}"
    if isinstance(pat, VarRef):
        # Bare identifiers in WHEN position usually name an enum
        # case (e.g. `WHEN RED:`). Use the name as the key.
        return f"ref:{pat.name}"
    return None


def _class_exposes_iterator(name: "str | None", classes_by_name: dict) -> "bool | None":
    """Does:    tests whether a class, or an ancestor on its EXTENDS chain, declares
             `METHOD iterator()`, the method FOR IN lowers to.
    When:    _check_iterable_receiver.
    Expects: name: the class name, or None. classes_by_name: the class table.
    Returns: True when found; False when the whole chain resolves without it; None when
             the chain reaches a name not in the table, the class itself included, which
             is undecidable, so the caller stays silent.
    Mutates: nothing.
    Fails:   an EXTENDS cycle ends the walk with False.
    Errors:  never.

    Each parent is followed by its bare name: never qualified, never argued.
    """
    seen: set[str] = set()
    cur = name
    while cur is not None and cur not in seen:
        seen.add(cur)
        decl = classes_by_name.get(cur)
        if decl is None:
            return None  # unresolved link in the chain — undecidable
        for mm in getattr(decl, "methods", None) or []:
            if getattr(mm, "name", None) == "iterator":
                return True
        # The parent by its bare name: never qualified, never argued.
        parent = parent_name(decl)
        if parent is None:
            return False
        cur = parent or None
    return False


def _interface_exposes_iterator(t) -> bool:
    """Does:    tests whether an INTERFACE receiver (`Dictionary[K,V,H] d`) declares or
             inherits `iterator()`, which the class table, holding no interface, cannot
             answer.
    When:    _check_iterable_receiver, after the class check.
    Expects: t: the receiver's ResolvedType.
    Returns: True when `iterator` is among the interface's visible methods; False for a
             type that is not an interface, an interface the tables do not know, and when
             no program or symbol tables are published.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    tables = getattr(_program, "symbols", None)
    decl = getattr(t, "decl", None)
    if tables is None or decl is None or getattr(t, "kind", None) is not TypeKind.INTERFACE:
        return False
    key = (decl.name, decl.module) if decl.module else decl.name
    if not tables.is_interface(key):
        key = decl.name
        if not tables.is_interface(key):
            return False
    hierarchy = tables.hierarchy or build_type_hierarchy(tables)
    return "iterator" in hierarchy.visible_methods(key)


def _vouch_iterable(stmt) -> None:
    """Does:    vouches the FOR IN gate's positive branch:
             LOOP_ITERABLE_IS_ITERABLE and LOOP_VARIABLE_BOUND.
    When:    _check_iterable_receiver, on an array, a kernel collection, or a class or
             interface that exposes `iterator()`.
    Expects: stmt: the loop statement.
    Returns: nothing.
    Mutates: the program's verdict ledger, for each of the two claims still outstanding on
             the statement.
    Fails:   does nothing when no ledger is open or it holds no entry for the statement.
    Errors:  never.

    The element type of such a receiver is what the typer binds the loop variable to, which
    is why the second claim rides on the first.
    """
    from compiler.analyze.acceptance import obligations
    from compiler.analyze.acceptance.proof import vouch

    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(stmt):
        return
    for claim in (obligations.LOOP_ITERABLE_IS_ITERABLE, obligations.LOOP_VARIABLE_BOUND):
        if claim.name in ledger.entry_of(stmt).outstanding:
            vouch(_program, stmt, claim, "expr_diagnostics")


def _check_iterable_receiver(
    stmt,
    expr_types: dict,
    source_file: str,
    classes_by_name: dict,
    *,
    code: int,
    kw: str,
    hint: str,
) -> None:
    """Does:    checks that a loop's receiver can be iterated: array-shaped storage, a kernel
             collection class, or a class or interface exposing `iterator()`.
    When:    _check_for_in_array, for FOR IN (code 5013).
    Expects: stmt: the loop statement. expr_types: the resolved expression types.
             source_file: where it is. classes_by_name: the class table. code, kw, hint:
             the scalar-primitive code, the loop keyword and the message tail.
    Returns: nothing.
    Mutates: the verdict ledger through _vouch_iterable.
    Fails:   does nothing for an unresolved or unknown type, for String under any keyword
             but FOR IN, and for a class whose iterability is undecidable or a name that is
             no class.
    Errors:  E5022 for FOR IN over a String; E<code> for a scalar primitive; E5009
             for a class whose whole EXTENDS chain has no `iterator()`, which
             used to reach clang as E9028. All fatal, so the build fails; with no CES
             engine, a ValueError.
    """
    t = resolved_of(expr_types, stmt.iterable)
    if t is None:
        return
    name = head_name(t)
    if name in (None, "?"):
        return
    if (
        is_dynamic_array(t)
        or (array_dims(t) if is_fixed_array(t) else None)
        or is_sso_array(t)
        or _written_is_storage(stmt.iterable)
    ):
        _vouch_iterable(stmt)
        return
    _cc = _collection_class_names()
    if _cc and name in _cc:
        _vouch_iterable(stmt)
        return
    if name == "String":
        # FOR IN over String is E5022; FOREACH accepts it.
        if kw == "FOR IN":
            if ces._ces:
                ces._ces.report_fatal(5022, source_file, getattr(stmt, "line", 0) or 0, 0)
            raise ValueError(
                "[E5022] FOR IN does not support String — iterate over a char[] or use ->forEach()."
            )
        return
    if primitives.is_active(name):
        if ces._ces:
            ces._ces.report_fatal(code, source_file, getattr(stmt, "line", 0) or 0, 0)
        raise ValueError(f"[E{code}] {kw} {hint}; `{name}` is a scalar primitive.")
    # E5009 — a known class that exposes no `iterator()` is not
    # iterable. Only fire when the class's iterability is DEFINITIVELY False
    # (its whole EXTENDS chain is resolved and carries no `iterator()`); an
    # undecidable chain (None) or an unknown/non-class name stays silent so
    # the analyzer never false-rejects a legitimately-iterable receiver.
    if _class_exposes_iterator(name, classes_by_name) is True or _interface_exposes_iterator(t):
        _vouch_iterable(stmt)
        return
    if _class_exposes_iterator(name, classes_by_name) is False:
        if ces._ces:
            ces._ces.report_fatal(5009, source_file, getattr(stmt, "line", 0) or 0, 0)
        raise ValueError(
            f"[E5009] {kw} target is not iterable — `{name}` exposes no `iterator()` method."
        )


def _check_for_in_array(
    stmt: ForInStmt, expr_types: dict, source_file: str = "", classes_by_name: dict | None = None
) -> None:
    """Does:    checks that a FOR IN iterates something iterable: an open `T[]`, a fixed
             `T[N]`, an SSO `T[N+]`, set storage `{T}`, dict storage `{K:V}`, a kernel
             collection class, or a class exposing `iterator()`.
    When:    _walk_stmt, on every ForInStmt.
    Expects: stmt: the ForInStmt. expr_types: the resolved expression table. source_file:
             the file reported in. classes_by_name: class name -> declaration, or None.
    Returns: nothing.
    Mutates: nothing of its own; the shared gate vouches an iterable receiver.
    Fails:   does nothing when the iterable's type is unknown, or its class's iterability
             cannot be decided.
    Errors:  through _check_iterable_receiver: E5013 for a scalar primitive, E5022 for
             String, E5009 for a class that is definitively not iterable; each is fatal, so the
             build fails. With no CES engine, a ValueError naming the code.
    """
    _check_iterable_receiver(
        stmt,
        expr_types,
        source_file,
        classes_by_name or {},
        code=5013,
        kw="FOR IN",
        hint="expects an array-shaped iterable",
    )


def _check_decimal_clean(e, op: str, expr_types: dict, source_file: str) -> None:
    """Does:    enforces "decimal stays clean": a `decimal128` operand of an
             arithmetic or comparison operator combines only with another `decimal128`
             or an integer that widens exactly into one.
    When:    _check_binary, from TWO positions: its comparison branch and its arithmetic
             path.
    Expects: e: the BinaryExpr. op: its operator. expr_types: the resolved expression
             table. source_file: the file reported in.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an operator outside _DECIMAL_CLEAN_OPS, when neither side
             is `decimal128`, for an unknown (`?`) counterpart, or with no CES engine.
    Errors:  E2121 on a `float`/`number`/`complex` (or any other non-widening)
             counterpart; it is fatal, so the build fails.

    A `float`/`number`/`complex` counterpart would emit `d.__op_plus__(double)` (or, for a
    comparison, a `float < Decimal128` with no overload) that clang rejects. Mirrors the
    E2119 ≈-clean check. An integer operand widens in (build_ir `_widen_into_decimal`),
    and `decimal128 op decimal128/int` falls through to the normal handling.

    Called from two positions.
    `_DECIMAL_CLEAN_OPS` names the six comparisons, but the comparison branch of
    `_check_binary` `return`s ~180 lines ABOVE the arithmetic call site, so the comparison
    branch calls this too; otherwise `float32/float64 <cmp> decimal128` would be admitted
    and refused by clang.
    """
    if op not in _DECIMAL_CLEAN_OPS:
        return
    lt = resolved_of(expr_types, e.left)
    rt = resolved_of(expr_types, e.right)
    lname = head_name(lt) if lt is not None else None
    rname = head_name(rt) if rt is not None else None
    if not (lname == "decimal128" or rname == "decimal128"):
        return
    for operand, nm in ((e.left, lname), (e.right, rname)):
        if nm is not None and nm != "?" and nm != "decimal128" and nm not in _DECIMAL_APPROX_WIDEN:
            if ces._ces:
                line = getattr(e, "line", 0) or getattr(operand, "line", 0) or 0
                ces._ces.report_fatal(2121, source_file or "", line, 0)  # raises


def _check_for_bounds(stmt: ForStmt, expr_types: dict, source_file: str = "") -> None:
    """Does:    checks that a counted FOR's `FROM`, `TO` and (when present) `STEP`
             bounds are whole numbers: integer primitives, not arrays.
    When:    _walk_stmt, on every ForStmt.
    Expects: stmt: the ForStmt. expr_types: the resolved expression table. source_file:
             the file reported in.
    Returns: nothing.
    Mutates: nothing.
    Fails:   skips a bound whose type is unknown (None or `?`), never firing on
             uncertainty; skips a `char` or `binary` bound, deferred to E2144.
    Errors:  E4014 for a float, boolean, array or other non-integer bound; it is fatal,
             so the build fails. With no CES engine, a ValueError naming E4014.

    THE CODE HAS ALWAYS CHECKED FOR AN INTEGER; the catalog text said "must be numeric",
    and the two disagreed in a way that read as nonsense from either side. A `float`
    bound, which IS numeric, was refused with the sentence "FOR loop bounds must be
    numeric", while a `char8` bound, which is not numeric at all, satisfied
    `_INTEGER_TYPES` and passed this check. The text is now "a FOR loop counts, so its
    bounds must be whole numbers", which is what the code has always enforced and which
    answers the float case honestly.

    The CHAR/OCTET half now agrees with that sentence rather than contradicting it: a code
    point and a bit pattern are not whole numbers either, and they are deferred to E2144
    ("an octet, code point, boolean or float is neither counter nor index"), the one code
    that already says this about a counter position, from `octet_diagnostics`. So both
    halves of the old contradiction are closed by one rule: the bound must be a whole
    number, and whichever code owns the offending kind says so in its own words.
    """
    for label, side in (("from", stmt.from_expr), ("to", stmt.to_expr), ("step", stmt.step)):
        if side is None:
            continue
        t = resolved_of(expr_types, side)
        if t is None:
            continue
        name = head_name(t)
        if name == "?" or name is None:
            continue
        # E2144's kinds, deferred: a code point or an octet in a counter
        # position has its own sentence, fired by `octet_diagnostics`. Leaving
        # them in `_INTEGER_TYPES` would have this check pass them silently,
        # which is the half of the contradiction the docstring above names.
        _cp = primitives.get(primitives.canonical(str(name)) or str(name))
        # `boolean` is NOT deferred: `octet_diagnostics`'s `ForStmt` arm covers
        # only the octet and the code point, so a boolean bound would go silent.
        # E4014 keeps it, and its new sentence is true of a boolean too.
        if _cp is not None and _cp.kind in ("char", "binary"):
            continue
        is_array = is_dynamic_array(t)
        if is_array or name not in _INTEGER_TYPES:
            if ces._ces:
                ces._ces.report_fatal(4014, source_file, getattr(stmt, "line", 0) or 0, 0)
            raise ValueError(
                f"[E4014] a FOR loop counts, so its bounds must be whole "
                f"numbers; `{label}` operand has type `{_format_type(t)}`."
            )


_COUNTER_COMPARISONS = frozenset({"<", "<=", ">", ">=", "!="})


def _check_loop_counter_width(stmt, expr_types: dict, source_file: str = "") -> None:
    """Does:    rejects a WHILE, DO … WHILE / DO … UNTIL or C-style FOR whose condition compares
             a stepped counter with a bound whose type can hold a value the counter's cannot,
             and vouches LOOP_COUNTER_SPANS_BOUND when no comparison does.
    When:    _walk_stmt, on every WhileStmt, DoWhileStmt and CStyleForStmt. A counted
             `FOR i = 0 UNTIL n` types its counter from its bounds and is not checked.
    Expects: stmt: the loop. expr_types: the resolved expression table. source_file: the file
             reported in.
    Returns: nothing.
    Mutates: the verdict ledger: LOOP_COUNTER_SPANS_BOUND, when every comparison was judged and
             none fired.
    Fails:   judges only a comparison (`<`, `<=`, `>`, `>=`, `!=`) that is the whole condition
             or a conjunct of an `AND` chain, one of whose operands is a bare variable of a
             fixed-width integer type that the loop body (or the C-style FOR's step) steps by an
             integer literal: `c = c + k`, `c = c - k`, `c += k`, `c -= k`, `c++`, `c--`. A
             counter compared through a helper call, or stepped by a non-literal, is not seen.
             When either operand's type is unknown it does not fire and does not vouch.
    Errors:  E4115, fatal, so the build fails. With no CES engine, a ValueError naming E4115.

    The verdict follows the step's direction. A counter stepped up must reach the bound's
    largest value, so it fires when the bound's type has a larger maximum: a wider bound,
    int64 against uint32, an unsigned bound against a signed counter of the same width. A
    counter stepped down must reach the bound's smallest value, so it fires when the bound's
    type has a smaller minimum. An integer-literal bound is judged by its value, not its type.
    """
    steps = list(stmt.body or [])
    if isinstance(stmt, CStyleForStmt) and stmt.step is not None:
        steps.append(stmt.step)

    def _conjuncts(cond) -> list:
        """Does:    lists the comparisons a condition requires: itself, or each conjunct of
                 an AND chain.
        When:    the enclosing check, on the loop condition.
        Expects: cond: the condition expression, or None.
        Returns: the BinaryExpr comparisons; [] for any other shape.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if not isinstance(cond, BinaryExpr):
            return []
        if cond.op in ("&&", "AND"):
            return _conjuncts(cond.left) + _conjuncts(cond.right)
        return [cond] if cond.op in _COUNTER_COMPARISONS else []

    def _directions(block, name: str) -> set:
        """Does:    names the directions a block steps the variable `name` by a literal.
        When:    the enclosing check, once per candidate counter.
        Expects: block: a statement list (or a C-style step statement). name: the counter.
        Returns: a subset of {"up", "down"}; empty when the block never steps it so.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        found: set = set()
        for st in block:
            if (
                isinstance(st, AssignStmt)
                and st.name == name
                and not st.chain
                and st.op == "="
                and isinstance(st.expr, BinaryExpr)
                and st.expr.op in ("+", "-")
                and isinstance(st.expr.left, VarRef)
                and st.expr.left.name == name
                and isinstance(st.expr.right, IntLit)
                and st.expr.right.value != 0
            ):
                up = (st.expr.op == "+") == (st.expr.right.value > 0)
                found.add("up" if up else "down")
            if (
                isinstance(st, ExprStmt)
                and isinstance(st.expr, UnaryExpr)
                and st.expr.op in ("++post", "++pre", "--post", "--pre")
                and isinstance(st.expr.expr, VarRef)
                and st.expr.expr.name == name
            ):
                found.add("up" if st.expr.op.startswith("++") else "down")
            for inner in _statement_blocks(st):
                found |= _directions(inner, name)
        return found

    def _fixed_width(resolved):
        """Does:    reads a resolved type as a fixed-width integer primitive.
        When:    the enclosing check, on each operand's type.
        Expects: resolved: a ResolvedType, or None.
        Returns: "?" when the type is unknown; the Primitive for a scalar signed or unsigned
                 integer; None for anything else.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        name = head_name(resolved)
        if resolved is None or name in (None, "?"):
            return "?"
        if is_dynamic_array(resolved):
            return None
        prim = primitives.get(primitives.canonical(str(name)) or str(name))
        if prim is None or prim.kind not in ("signed_int", "unsigned_int"):
            return None
        return prim

    def _text(e) -> str:
        """Does:    renders a bound for the diagnostic's detail.
        When:    the enclosing check, when it fires.
        Expects: e: the bound expression.
        Returns: `name`, `.field`, `obj.field`, `obj->method()` or a literal's text; "the
                 bound" for any other shape.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if isinstance(e, VarRef):
            return e.name
        if isinstance(e, SelfRef):
            return ""
        if isinstance(e, FieldAccess):
            return f"{_text(e.obj)}.{e.field}"
        if isinstance(e, MethodCallExpr):
            return f"{_text(e.obj)}->{e.method}()"
        if isinstance(e, IntLit):
            return str(e.text or e.value)
        return "the bound"

    judged_all = True
    for cmp in _conjuncts(stmt.cond):
        for counter, bound in ((cmp.left, cmp.right), (cmp.right, cmp.left)):
            if not isinstance(counter, VarRef):
                continue
            directions = _directions(steps, counter.name)
            if not directions:
                continue
            counter_prim = _fixed_width(resolved_of(expr_types, counter))
            bound_prim = _fixed_width(resolved_of(expr_types, bound))
            if counter_prim == "?" or bound_prim == "?":
                judged_all = False
                continue
            if counter_prim is None or bound_prim is None:
                continue
            low, high = primitives.int_range(counter_prim)
            bound_low: int | None
            bound_high: int | None
            if isinstance(bound, IntLit):
                bound_low, bound_high = bound.value, bound.value
            else:
                bound_low, bound_high = primitives.int_range(bound_prim)
            if low is None or high is None or bound_low is None or bound_high is None:
                continue
            if not (
                ("up" in directions and bound_high > high)
                or ("down" in directions and bound_low < low)
            ):
                continue
            line = getattr(cmp, "line", 0) or getattr(stmt, "line", 0) or 0
            detail = (
                f"`{counter.name}` is {counter_prim.name}; `{_text(bound)}` is {bound_prim.name}"
            )
            if ces._ces:
                ces._ces.report_fatal(4115, source_file, line, 0, at=cmp, detail=detail)
            raise ValueError(
                f"[E4115] a loop counter is narrower than the bound it runs to: {detail}."
            )
    if judged_all:
        _vouch(stmt, "LOOP_COUNTER_SPANS_BOUND")


_VALUE_CLASS_NAMES: set = set()


def _set_value_class_names(names: set) -> None:
    """Does:    publishes the program's VALUE CLASS names for the `=`/`:=` operator rule.
    When:    diagnose_expr_types, once per program before any body is walked, so
             _check_assignment_op_form (reached from call sites that carry only name
             sets) can tell a value class from an owning one.
    Expects: names: the VALUE CLASS names, or None / empty.
    Returns: nothing.
    Mutates: the module-level _VALUE_CLASS_NAMES, replaced by `names` (an empty set for
             None).
    Fails:   never.
    Errors:  never.
    """
    global _VALUE_CLASS_NAMES
    _VALUE_CLASS_NAMES = names or set()


def _check_assignment_op_form(
    name,
    op,
    init,
    is_array,
    class_names,
    interface_names,
    source_file,
    line,
    class_decl=None,
    indexed=False,
    rhs_type_name=None,
) -> bool:
    """Does:    applies the unified `=` / `:=` operator rule (constitution I.G.b, *operator IS
             the meaning*) to one binding: `=` assigns a VALUE, `:=` establishes
             OWNERSHIP, so an owning object is bound with `:=`, never `=`.
    When:    _check_vardecl_init_form (a declaration), _check_assign_init_form (a
             reassignment, a field write, the RETURNS-result form) and
             _check_indexed_assign_init_form (`arr[i] = rhs`).
    Expects: name: the resolved LHS type name, or None. op: `=`, `:=` or `=@`. init: the
             RHS node, or None. is_array: whether the LHS is an array. class_names,
             interface_names: the known class and interface names. source_file, line:
             the fallback location. class_decl: the enclosing class, or None.
             indexed: True for an indexed target. rhs_type_name: the RHS's own type
             name, or None.
    Returns: True where it judged the binding and found it fits (VALUE_FORM_FITS): an
             array literal; a primitive-element array; `:=` / `=@`
             (this rule restricts only `=`); EMPTY on an object; or `=` of a value it
             recognises: a String literal, a primitive, STATUS, an enum, a STRUCT (the
             class's own PRIVATE ones too), a type parameter that admits no owning type,
             or a C pointer between a FOREIGN_TYPE handle and UNSAFE.HANDLE.
    Mutates: nothing.
    Fails:   returns False with no CES engine, for a None `init`, for `=` on an array or
             an unresolved type, and for a name it cannot classify; these stay owed.
    Errors:  through report_error, which stops the method's walk, so the build fails:
             E5006 for EMPTY on a primitive, String, ByteBuffer, STATUS, enum or STRUCT;
             E3023 for `=` from a move-only `opaque`, of a VALUE CLASS (copy it with
             `:= value->clone()`), of a class or interface handle (not indexed), or of a
             type parameter that admits an owning type; E2020 for `=` of a
             non-literal String (not indexed). It returns False after each when the
             reporter returns.

    The two value-like `=` exceptions on an owning object are a String LITERAL
    (`String s = "x"`; String is the only object with a literal) and EMPTY on an object
    (`MyClass c = EMPTY`; absence, not a copy). This closes two holes at once: a String `=`
    field-copy that would slip to a `std::move` clang reject, and E3023, the
    object-multi-owner code, which fires here.

    An array literal is built in place, so either operator binds it (the `:=` rule is
    CREATE's). A VALUE CLASS takes `:=` too (I.J(b)), in an indexed target as well as a
    named one. A C
    pointer has no Envzn owner, so `=` copies it.
    """
    if not ces._ces or init is None:
        return False
    if is_array and type(init).__name__ == "ArrayLit":
        # An array literal is built in place, so either operator binds it: `=` fits
        # for any element type (the `:=` rule is CREATE's).
        return True
    if (
        is_array
        and name
        and primitives.is_primitive(
            name if template_names.is_instance_name(name) else name.split("[", 1)[0].strip()
        )
    ):
        # A primitive-element array is copied by value under `=`, element by
        # element, with no owner to lose: `=` fits as `:=` does.
        return True
    if not name or is_array:
        # `:=` / `=@` bind anything here (the rule restricts only `=`); an `=` on an
        # array or on a value whose type did not resolve is not judged.
        return op != "="
    # Strip a parametric tail so a generic LHS matches its class: `Array[E]`
    # → `Array`, `Dictionary[K,V,H]` → `Dictionary`. (A `CREATE()` on the RHS
    # infers the same type from the LHS, so `Array[E] r = CREATE()` is still an
    # object `=` and must be `:=`.)
    base = name if template_names.is_instance_name(name) else name.split("[", 1)[0].strip()  # M1
    # EMPTY (absence) is legal ONLY on an object handle (class / interface). It is
    # never legal on a primitive (a primitive is never absent) nor on String /
    # ByteBuffer (immutable, always present — an empty one is `""`, not absent).
    # This holds under both `=` and `:=`. E5006.
    if isinstance(init, NoneLit):
        if base in ("String", "ByteBuffer") or primitives.is_active(base):
            ces._ces.report_error(5006, source_file, line, 0)
            return False
        # A STATUS, an enum and a STRUCT are values with no absent state either
        # (I.D.iv (c)): a STATUS is always one of its three kinds, an enum always
        # one of its cases, a struct always its fields.
        symbols = getattr(_program, "symbols", None)
        if base == "STATUS" or (
            symbols is not None
            and base not in class_names
            and base not in interface_names
            and (symbols.is_enum(base) or symbols.is_struct(base))
        ):
            ces._ces.report_error(
                5006,
                file_of(init) or source_file,
                getattr(init, "line", 0) or line,
                getattr(init, "col", 0) or 0,
                at=init,
                detail=f"`{base}` is a value and is never absent",
            )
            return False
        return True  # EMPTY: absence, never a copy
    # The remaining rules constrain only the value operator `=`; `:=` / `=@` are
    # the ownership / reference operators and bind any object freely.
    if op != "=":
        return True
    # A move-only `opaque` (I.D.v (c)) is bound like an object: `:=` moves it, and
    # `=` from another `opaque` would give one value two owners. `rhs_type_name` is
    # the RHS's own type, which every caller passes (a declaration's `name` is its
    # LHS). A C handle on the right is not an `opaque`: `opaque o = f` wraps it
    # into a fresh box (I.I.viii (c.i)), so it stays legal.
    if primitives.is_move_only(rhs_type_name):
        ces._ces.report_error(
            3023,
            file_of(init) or source_file,
            getattr(init, "line", 0) or line,
            getattr(init, "col", 0) or 0,
            at=init,
        )
        return False
    # For an INDEXED target (`arr[i] = rhs`) only the GENERIC arm below
    # applies: a CONCRETE `VALUE CLASS Pt[]` element is legally `=`-copied, and a
    # concrete owning-class element move-constructs from an rvalue `CREATE` —
    # neither is the copy-of-a-deleted-handle this rule guards. So skip the concrete
    # String / class arms for indexed and check only owning-admitting type-params.
    # A VALUE CLASS takes `:=` too (I.J(b)): `=` would make a copy of a class
    # implicit. A copy is written `:= v->clone()`, in an indexed target as well as
    # a named one.
    if base in _VALUE_CLASS_NAMES:
        ces._ces.report_error(
            3023,
            file_of(init) or source_file,
            getattr(init, "line", 0) or line,
            getattr(init, "col", 0) or 0,
            at=init,
            detail=f"`{base}` is a value class; copy it with `:= value->clone()`",
        )
        return False
    if not indexed:
        # String: the one legal `=` RHS is a string literal; computed/copy → `:=`.
        if base == "String":
            if not isinstance(init, StringLit):
                ces._ces.report_error(2020, source_file, line, 0)
                return False
            return True
        # An owning object (class / interface handle, incl. ByteBuffer): a non-EMPTY
        # `=` RHS — a CREATE / clone() / copy, or a `""` literal into a ByteBuffer
        # (which has no literal form) — is ownership and must use `:=`.
        # A VALUE CLASS IS A VALUE, and `=` is its operator.
        #
        # The rule this arm enforces is about OWNERSHIP: `=` on an owning class
        # handle would copy a deleted handle, so `:=` is required. A VALUE CLASS
        # has no owning handle — it is copied by value, its copy constructor is
        # not deleted, and `:=` would be asking for a deep copy of something that
        # has no depth.
        #
        # The INDEXED branch a few lines above already carved this out ("a
        # CONCRETE `VALUE CLASS Pt[]` element is legally `=`-copied"); the
        # non-indexed arm simply never got the same test, so
        # `BinaryWord key = CREATE BinaryWord(...)` was reported as
        # "Value assigned to two variables" when there was only ever ONE owner,
        # and the suggested fix (`:=`) was wrong for the type.
        if base in class_names or base in interface_names:
            # `init` is the RHS that establishes ownership — the subject of the
            # rule and the thing the fix rewrites. Reported at `line, 0` with no
            # node before this, so an ownership error in a long line had no
            # caret at all.
            ces._ces.report_error(
                3023,
                file_of(init) or source_file,
                getattr(init, "line", 0) or line,
                getattr(init, "col", 0) or 0,
                at=init,
            )
            return False
    # The GENERIC arm of the same rule. `base` is a template
    # type-param whose constraint ADMITS an owning object (e.g. `GIVEN V IS
    # Cloneable, PRIMITIVE`): for the object instantiations, `=` copy-constructs
    # the deleted owning handle → clang reject (E9028) an instantiation the
    # analyzer admitted. Reject `=` here (phase contract: the emitter never sees
    # it); the author uses `:= DUPLICATE`, which the emitter lowers per-
    # instantiation (object → clone+move; primitive → plain copy). A purely
    # PRIMITIVE / BLITTABLE-constrained param keeps `=`.
    if (
        class_decl is not None
        and base in (getattr(class_decl, "type_params", None) or [])
        and qualifier_param_admits_owning(getattr(class_decl, "qualifier", None), base)
    ):
        # Generic arm of the same rule — same subject, same anchor.
        ces._ces.report_error(
            3023,
            file_of(init) or source_file,
            getattr(init, "line", 0) or line,
            getattr(init, "col", 0) or 0,
            at=init,
        )
        return False
    # Judged only where the value is recognised: a type parameter (which admits no
    # owning type, or it was refused just above) or a primitive. Anything else — a
    # STRUCT, an ENUM, a name this rule does not classify — stays owed.
    if class_decl is not None and base in (getattr(class_decl, "type_params", None) or []):
        return True
    # A C pointer between a typed FOREIGN_TYPE handle and the untyped UNSAFE.HANDLE
    # slot, either way (`o.store.h = value`, `value = d.store.h` inside `opaque`):
    # a pointer value with no Envzn owner, so `=` copies it.
    c_pointers = {"HANDLE"} | {
        getattr(b, "name", "") for b in (getattr(_program, "foreign_type_binds", None) or ())
    }
    if base in c_pointers and (rhs_type_name or "").split("[", 1)[0].strip() in c_pointers:
        return True
    # The other values `=` takes (I.F.iv(c.i), I.M(a)): STATUS, an enum, a STRUCT.
    symbols = getattr(_program, "symbols", None)
    if base == "STATUS" or (
        symbols is not None and (symbols.is_enum(base) or symbols.is_struct(base))
    ):
        return True
    # A class's own PRIVATE STRUCT or ENUM (I.K.i(a.ii)) is scoped to the class, not
    # hoisted into the module's tables, and is the same value either way.
    if any(
        type(d).__name__ in ("StructDecl", "EnumDecl") and getattr(d, "name", None) == base
        for d in (getattr(class_decl, "nested_decls", None) or [])
    ):
        return True
    return primitives.is_primitive(base)


def _check_vardecl_init_form(
    stmt: VarDecl,
    class_names,
    interface_names,
    source_file: str,
    class_decl=None,
    expr_types: "dict | None" = None,
) -> None:
    """Does:    checks a declaration's initializer form against its declared type, its
             `=`/`:=` operator and the initializer's shape: a named array CREATE's
             element, a one-character string into a char, an UNSAFE handle store, and
             the unified `=`/`:=` rule.
    When:    _walk_stmt, on every VarDecl, after _check_vardecl_type.
    Expects: stmt: the VarDecl. class_names, interface_names: the known class and
             interface names. source_file: the file reported in. class_decl: the
             enclosing class, or None. expr_types: the resolved expression table, or
             None.
    Returns: nothing.
    Mutates: vouches VALUE_FORM_FITS on `stmt` where the form fits: a blittable array
             bound by `=` from an array literal, CREATE or EMPTY; an admitted `=` into
             an UNSAFE handle; a binding _check_assignment_op_form judged to fit.
    Fails:   does nothing with no CES engine, or when the declaration has no type or no
             initializer.
    Errors:  a refused conversion (E10096, or an octet's E2139/E2145/E2147/E2149) when
             `CREATE U[](n)` does not match the declared `T[]`; E8016 for a
             one-character string literal into a char, through report_error, which
             stops the method's walk; through _check_unsafe_handle_store, E3051 or a
             refused conversion; through _check_assignment_op_form, E5006, E2020 or
             E3023. Each fails the build.

    W8001 is retired: its material moved into E2060's
    `text-concat` situation, since every `String + String` is already refused by E2060.
    """
    if not ces._ces:
        return
    t = stmt.type
    init = stmt.init
    if t is None or init is None:
        return
    op = getattr(stmt, "op", "=")
    line = getattr(stmt, "line", 0)
    is_array = getattr(t, "is_array", False)
    # `T[] xs := CREATE U[](n)` — the named array CREATE (CreateExpr.array_element)
    # allocates a `U[]`, so it lands only in a declared array of the same element.
    _elem = getattr(init, "array_element", None) if isinstance(init, CreateExpr) else None
    if _elem is not None:
        _want = primitives.canonical(t.name) or t.name
        _got = primitives.canonical(_elem.name) or _elem.name
        if (
            not is_array
            or getattr(t, "is_ndarray", False)
            or t.fixed_dims
            or _got != _want
            or (_elem.namespace or None) != (t.namespace or None)
        ):
            from compiler.analyze.support import report_refused_conversion
            from compiler.common.ast_nodes import TypeRef as _TypeRef

            report_refused_conversion(
                _declared(_TypeRef(_elem.name, namespace=_elem.namespace, is_array=True)),
                _declared(t),
                source_file,
                line,
                getattr(init, "col", 0) or 0,
                at=init,
            )
            return
    # E8016 — single-character string literal where a char is expected (use '…').
    if (
        t.name in ("char", "char8", "char16", "char32")
        and not is_array
        and isinstance(init, StringLit)
        and len(init.value) == 1
    ):
        ces._ces.report_error(8016, source_file, line, 0, at=stmt)
    # A blittable array (primitive, enum or STRUCT element) bound with `=` from a fresh
    # value — an array literal, `CREATE(n)` or `CREATE()` — is a value: move and copy
    # coincide (I.J(d), `int32[] primes = [2, 3]`).
    # `=` from another array is not judged here.
    symbols = getattr(_program, "symbols", None)
    blittable = primitives.is_primitive(t.name) or (
        symbols is not None and (symbols.is_enum(t.name) or symbols.is_struct(t.name))
    )
    if (
        is_array
        and op == "="
        and not t.is_ndarray
        and blittable
        and type(init).__name__ in ("ArrayLit", "CreateExpr", "EmptyLit")
    ):
        _vouch_value_form(stmt)
    handle_target = _unsafe_handle_target(stmt, class_decl)
    if handle_target is not None:
        if (
            _check_unsafe_handle_store(
                stmt, handle_target, init, expr_types, class_decl, source_file
            )
            and op == "="
        ):
            _vouch_value_form(stmt)
        return
    # E2020 / E3023 — the unified `=`-on-an-object rule (declaration form).
    rhs_t = resolved_of(expr_types, init) if expr_types is not None else None
    if _check_assignment_op_form(
        t.name,
        op,
        init,
        is_array,
        class_names,
        interface_names,
        source_file,
        line,
        class_decl,
        rhs_type_name=head_name(rhs_t)
        if rhs_t is not None and not is_dynamic_array(rhs_t)
        else None,
    ):
        _vouch_value_form(stmt)


def _check_assign_init_form(
    stmt: "AssignStmt | SelfAssignStmt",
    expr_types: dict,
    class_names,
    interface_names,
    source_file: str,
    class_decl=None,
) -> None:
    """Does:    applies the unified `=`/`:=` rule (E2020 / E3023) to a reassignment: a
             bare-name write (`s = expr`), a field write (`.field = CREATE ...`), the
             RETURNS-result form (`result = .source`) and a chained target
             (`a.b = ...`).
    When:    _walk_stmt, on every AssignStmt and SelfAssignStmt.
    Expects: stmt: the AssignStmt or SelfAssignStmt. expr_types: the resolved expression
             table. class_names, interface_names: the known class and interface names.
             source_file: the file reported in. class_decl: the enclosing class, or
             None.
    Returns: nothing.
    Mutates: vouches VALUE_FORM_FITS on `stmt` where the form fits: an admitted `=` into
             an UNSAFE handle; `=` of a PRIMITIVE value (not an UNSAFE handle);
             EMPTY into a slot typed by a type parameter (I.D.iv(c)); a
             primitive FOREIGN result; a C handle into an `opaque` field (I.I.viii(c.i));
             a pipe slot into a primitive field; a binding _check_assignment_op_form
             judged to fit.
    Fails:   does nothing with no CES engine or no RHS. A value it cannot type stays
             owed.
    Errors:  through _check_unsafe_handle_store, E3051 or a refused conversion; through
             _check_assignment_op_form, E5006 (EMPTY into a String, ByteBuffer or
             primitive field, I.D.vii(b)), E2020 or E3023. Each fails the build.

    The LHS type is not on the node, so it is inferred from the RHS (an `=`
    object-to-object copy is the signal); EMPTY, a pipe slot (`$=`, `$RETURNED`, `$=[1]`),
    a class-less CREATE and a FOREIGN call instead take the target's declared type (a
    FOREIGN call: its BIND's return type). Skipping a chained target would let the copy
    through as a silent move that left `b` readable.
    """
    if not ces._ces:
        return
    # A chained target (`h.owned = b`) is judged the same way: the LHS
    # type is inferred from the RHS here for every form, and `=` of an owning
    # object is a copy whichever field receives it. Skipping the chain let the
    # copy through as a silent move that left `b` readable.
    init = getattr(stmt, "expr", None)
    if init is None:
        return
    handle_target = _unsafe_handle_target(stmt, class_decl)
    if handle_target is not None:
        if (
            _check_unsafe_handle_store(
                stmt, handle_target, init, expr_types, class_decl, source_file
            )
            and getattr(stmt, "op", "=") == "="
        ):
            _vouch_value_form(stmt)
        return
    t = resolved_of(expr_types, init)
    name = head_name(t) if t is not None else None
    is_array = is_dynamic_array(t) if t is not None else False
    from compiler.analyze.acceptance.proof import is_proven as _typed
    from compiler.common.resolved_type import TypeKind as _Kind

    if (
        _typed(t)
        and t.kind is _Kind.PRIMITIVE
        and getattr(stmt, "op", "=") == "="
        and not isinstance(init, NoneLit)
        and not _is_unsafe_handle(t)
        and not _targets_unsafe_handle(stmt, class_decl)
    ):
        # A value the resolver types PRIMITIVE is bound by `=`. An `UNSAFE` handle is
        # assigned like an owned object handle: its form
        # waits on that rule, so it is left owed here.
        _vouch_value_form(stmt)
        return
    if isinstance(init, NoneLit) and not getattr(stmt, "chain", None):
        # EMPTY has no type of its own; its target's declared type decides it. A
        # String / ByteBuffer field is always present, so `.name = EMPTY` is E5006,
        # as `String s = EMPTY` is (I.D.vii(b)) — and so is a primitive's.
        declared = None
        if isinstance(stmt, SelfAssignStmt) and class_decl is not None:
            field = next((f for f in class_decl.fields if f.name == stmt.field), None)
            declared = field.type if field is not None else None
        elif isinstance(stmt, AssignStmt):
            symbols = getattr(_program, "symbols", None)
            declared = (
                symbols.bound_assign_targets.get(getattr(stmt, "nid", None))
                if symbols is not None
                else None
            )
        if declared is not None and vars(declared).get("_type_parameter"):
            # A slot declared with a type parameter, in an instance body: EMPTY there
            # is T's default (I.D.iv(c)) — a String instance's `.value =
            # EMPTY` is `""`, not absence. Whether it lands is the T-slot rule's
            # (EMPTY_SLOT_IS_HANDLE); its form fits under either operator, as
            # EMPTY's does everywhere, being no copy of anything.
            _vouch_value_form(stmt)
            return
        if declared is not None:
            if _check_assignment_op_form(
                declared.name,
                getattr(stmt, "op", "="),
                init,
                bool(declared.is_array or declared.fixed_dims),
                class_names,
                interface_names,
                source_file,
                getattr(stmt, "line", 0),
                class_decl,
                rhs_type_name=declared.name,
            ):
                _vouch_value_form(stmt)
            return
    # A pipe slot (`$=`, `$RETURNED`, and one slot of several, `$=[1]`) or a
    # class-less CREATE takes its type from the place it is written to.
    takes_target_type = (
        type(init).__name__ == "PipeResultExpr"
        or (
            type(init).__name__ == "IndexExpr"
            and type(getattr(init, "obj", None)).__name__ == "PipeResultExpr"
        )
        or (isinstance(init, CreateExpr) and not init.class_name)
    )
    if (
        not _typed(t)
        and isinstance(init, MethodCallExpr)
        and isinstance(init.obj, VarRef)
        and init.obj.name == "FOREIGN"
    ):
        # A FOREIGN call's value has its BIND's declared return type.
        record = (getattr(_program, "call_resolutions", None) or {}).get(init.nid)
        bind = record.decl if record is not None else None
        if (
            bind is not None
            and type(bind).__name__ == "ForeignDecl"
            and bind.return_type is not None
            and not bind.extra_returns
        ):
            from compiler.analyze.resolve_names import resolve_operand
            from compiler.common.resolved_type import TypeKind

            returned = resolve_operand(_program, bind.return_type)
            if (
                getattr(stmt, "op", "=") == "="
                and _typed(returned)
                and returned.kind is TypeKind.PRIMITIVE
                and not _is_unsafe_handle(returned)
            ):
                # A primitive value (the `UNSAFE` handle rule is not built yet).
                _vouch_value_form(stmt)
                return
            name = bind.return_type.name
            is_array = bool(bind.return_type.is_array or bind.return_type.fixed_dims)
    if (
        not _typed(t)
        and takes_target_type
        and isinstance(stmt, SelfAssignStmt)
        and not stmt.chain
        and class_decl is not None
    ):
        field = next((f for f in class_decl.fields if f.name == stmt.field), None)
        if field is not None and field.type.name == "opaque" and getattr(stmt, "op", "=") == "=":
            # An `opaque` field is assigned a C handle directly: the auto-wrap of
            # I.I.viii(c.i) (`.db = handle`), not an object copy.
            _vouch_value_form(stmt)
            return
        if field is not None and getattr(stmt, "op", "=") == "=":
            from compiler.analyze.resolve_names import resolve_operand

            declared_field = resolve_operand(_program, field.type)
            if (
                _typed(declared_field)
                and declared_field.kind is _Kind.PRIMITIVE
                and not _is_unsafe_handle(declared_field)
            ):
                # A primitive field. An `UNSAFE` handle field from a pipe slot is left
                # owed: whether the slot's call hands over an owning handle is not
                # seen here.
                _vouch_value_form(stmt)
                return
        if field is not None:  # the field's declared TypeRef
            name = field.type.name
            is_array = bool(field.type.is_array or field.type.fixed_dims)
    if not _typed(t) and takes_target_type and isinstance(stmt, AssignStmt) and not stmt.chain:
        # A value that takes its type from the target — a pipe slot (`$=`,
        # `$RETURNED`) or a class-less `CREATE(…)`: judge the form by the
        # target's declared type, which the value must fit (E10096) anyway.
        symbols = getattr(_program, "symbols", None)
        declared = (
            symbols.bound_assign_targets.get(getattr(stmt, "nid", None))
            if symbols is not None
            else None
        )
        if declared is not None:  # the target's declared TypeRef
            name = declared.name
            is_array = bool(declared.is_array or declared.fixed_dims)
    if _check_assignment_op_form(
        name,
        getattr(stmt, "op", "="),
        init,
        is_array,
        class_names,
        interface_names,
        source_file,
        getattr(stmt, "line", 0),
        class_decl,
        rhs_type_name=name,
    ):
        _vouch_value_form(stmt)


def _vouch_claim(node, claim_name: str) -> None:
    """Does:    vouches the obligation `claim_name` on `node` from a rule's positive branch,
             where the node owes it.
    When:    the expression walk and its checks: COMPLEX_PARENTHESIZED in _walk_expr,
             WHEN_UNIQUE in the MATCH duplicate check, ASSIGNMENT_TYPES_COMPATIBLE in the
             numeric coercion arms.
    Expects: node: an AST node. claim_name: an obligation's name in
             acceptance.obligations.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   does nothing when the program has no ledger, the node has no entry, or the
             entry does not owe the claim.
    Errors:  never.
    """
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(node) or not ledger.entry_of(node).owes(claim_name):
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    vouch(_program, node, getattr(owed, claim_name), "expr_diagnostics")


def _is_unsafe_handle(resolved) -> bool:
    """Does:    tests whether a resolved type is an `UNSAFE.HANDLE`, `UNSAFE.MUTEX` or
             `UNSAFE.CONDVAR` (I.I.viii(b)), to which only an owning handle may be
             assigned.
    When:    the `=`/`:=` form checks and the UNSAFE handle helpers below, deciding
             whether a value or a target is such a handle.
    Expects: resolved: a ResolvedType, or None.
    Returns: True when its declaration is named HANDLE, MUTEX or CONDVAR; False for None
             or a type with no declaration.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        resolved is not None
        and resolved.decl is not None
        and resolved.decl.name in ("HANDLE", "MUTEX", "CONDVAR")
    )


def _targets_unsafe_handle(stmt, class_decl) -> bool:
    """Does:    tests whether the place `stmt` writes is declared an `UNSAFE` handle, or
             is not known.
    When:    _check_assign_init_form, before vouching `=` of a primitive value.
    Expects: stmt: an AssignStmt or SelfAssignStmt. class_decl: the enclosing class, or
             None.
    Returns: True for a handle target, and also (conservatively) for a chained target,
             a field write with no class, or a target whose declared type is not found;
             False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.analyze.resolve_names import resolve_operand

    if isinstance(stmt, SelfAssignStmt):
        if stmt.chain or class_decl is None:
            return True
        field = next((f for f in class_decl.fields if f.name == stmt.field), None)
        written = field.type if field is not None else None
    else:
        symbols = getattr(_program, "symbols", None)
        written = (
            symbols.bound_assign_targets.get(stmt.nid)
            if symbols is not None and not stmt.chain
            else None
        )
    if written is None:
        return True
    return _is_unsafe_handle(resolve_operand(_program, written))


def _check_unsafe_handle_store(stmt, target, init, expr_types, class_decl, src: str) -> bool:
    """Does:    judges a value stored into an `UNSAFE` handle: it takes another `UNSAFE`
             handle, an owned handle, a `FOREIGN::` call or EMPTY, never a
             borrow (REFERENCE / MUTABLE REFERENCE / SHARED MUTABLE
             REFERENCE) and never a primitive.
    When:    _check_vardecl_init_form and _check_assign_init_form, when the target is an
             UNSAFE handle.
    Expects: stmt: the declaration or assignment. target: the handle's resolved type.
             init: the RHS node. expr_types: the resolved expression table, or None.
             class_decl: the enclosing class, or None. src: the fallback file.
    Returns: True where it admitted the value: EMPTY, a FOREIGN call, a pipe slot (its
             type is the slot rule's, E10096), an unborrowed UNSAFE handle, or a fresh
             owned object (a call's result, a CREATE, a DUPLICATE), whose release is
             then the developer's (I.I.viii(b)).
    Mutates: nothing.
    Fails:   returns False for a value whose type is not proven, left unjudged.
    Errors:  E3051 for an owned object read from a place (a variable, field or element)
             that still owns it and will free it; a refused conversion (E10096, or an
             octet's code) for a borrow, a primitive or anything else. Each is fatal,
             so the build fails. With no CES engine, E3051 is a ValueError.
    """
    from compiler.analyze.acceptance.proof import is_proven
    from compiler.analyze.arg_ownership_diagnostics import _arg_is_borrow
    from compiler.common.resolved_type import TypeKind

    if isinstance(init, NoneLit) or _is_foreign_call(init):
        return True
    slot = init.obj if isinstance(init, IndexExpr) else init
    if type(slot).__name__ == "PipeResultExpr":
        return True  # the slot's own type is the slot rule's (E10096)
    value = resolved_of(expr_types, init) if expr_types is not None else None
    if not is_proven(value):
        return False
    borrowed = (
        _arg_is_borrow(init, expr_types)
        or value.kind is TypeKind.REFERENCE
        or (
            isinstance(init, FieldAccess)
            and isinstance(init.obj, SelfRef)
            and class_decl is not None
            and any(
                f.name == init.field and (f.is_reference or f.is_mutable_reference)
                for f in class_decl.fields
            )
        )
    )
    if not borrowed and _is_unsafe_handle(value):
        return True
    if not borrowed and value.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.INTERFACE):
        if isinstance(init, (VarRef, FieldAccess, IndexExpr, MultiIndexExpr)):
            # A place that still owns its object destroys it; the handle would hold
            # freed memory. The handle takes a fresh copy.
            what = (
                f"`{init.name}`"
                if isinstance(init, VarRef)
                else f"`.{init.field}`"
                if isinstance(init, FieldAccess)
                else "the element"
            )
            if ces._ces:
                ces._ces.report_fatal(
                    3051,
                    file_of(init) or src,
                    getattr(init, "line", 0) or getattr(stmt, "line", 0) or 0,
                    getattr(init, "col", 0) or 0,
                    at=init,
                    detail=(
                        f"{what} still owns its `{head_name(value)}` and destroys it, so the "
                        f"handle would point at freed memory — store a fresh copy, "
                        f"`->clone()`, and release it before the holder is destroyed"
                    ),
                )
            raise ValueError("E3051: an UNSAFE handle would hold memory its owner frees")
        # A fresh owned object (a call's result, a CREATE, a DUPLICATE): the handle
        # takes it, and releasing it is the developer's (I.I.viii(b)).
        return True
    from compiler.analyze.support import report_refused_conversion

    report_refused_conversion(
        value,
        target,
        file_of(init) or src,
        getattr(stmt, "line", 0) or 0,
        getattr(init, "col", 0) or 0,
        at=init,
    )
    return False


def _unsafe_handle_target(stmt, class_decl):
    """Does:    resolves the type of the place `stmt` writes, when that place is declared
             an `UNSAFE` handle.
    When:    _check_vardecl_init_form and _check_assign_init_form, before the `=`/`:=`
             rule, to route a handle store to _check_unsafe_handle_store.
    Expects: stmt: a VarDecl, AssignStmt or SelfAssignStmt. class_decl: the enclosing
             class, or None.
    Returns: the handle's ResolvedType; None when the target is chained, a field write
             has no class, the declared type is unknown, an array, or not written
             `HANDLE` / `MUTEX` / `CONDVAR`, or does not resolve to an UNSAFE handle.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.analyze.resolve_names import resolve_operand

    if isinstance(stmt, SelfAssignStmt):
        if stmt.chain or class_decl is None:
            return None
        field = next((f for f in class_decl.fields if f.name == stmt.field), None)
        written = field.type if field is not None else None
    elif isinstance(stmt, VarDecl):
        written = stmt.type
    else:
        symbols = getattr(_program, "symbols", None)
        written = (
            symbols.bound_assign_targets.get(stmt.nid)
            if symbols is not None and not stmt.chain
            else None
        )
    # An UNSAFE handle is written `UNSAFE.HANDLE` / `.MUTEX` / `.CONDVAR` (the name is
    # the bare kind); any other written type is no handle, and is not resolved here.
    if (
        written is None
        or written.is_array
        or written.fixed_dims
        or written.name not in _UNSAFE_HANDLE_NAMES
    ):
        return None
    target = resolve_operand(_program, written)
    return target if _is_unsafe_handle(target) else None


_UNSAFE_HANDLE_NAMES = frozenset({"HANDLE", "MUTEX", "CONDVAR"})


def _is_foreign_call(expr) -> bool:
    """Does:    tests whether an expression is a `FOREIGN::name(...)` call.
    When:    _check_unsafe_handle_store, which admits a FOREIGN call's result into an
             UNSAFE handle.
    Expects: expr: any expression node.
    Returns: True for a MethodCallExpr whose receiver is the VarRef `FOREIGN`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        isinstance(expr, MethodCallExpr)
        and isinstance(expr.obj, VarRef)
        and expr.obj.name == "FOREIGN"
    )


def _vouch_value_form(stmt) -> None:
    """Does:    vouches VALUE_FORM_FITS on a statement, where the form rule judged the
             binding and it fits.
    When:    _check_vardecl_init_form and _check_assign_init_form, on each positive
             branch.
    Expects: stmt: the declaration or assignment.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   does nothing when the program has no ledger, the statement has no entry,
             or its entry does not owe VALUE_FORM_FITS.
    Errors:  never.
    """
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(stmt):
        return
    from compiler.analyze.acceptance.obligations import VALUE_FORM_FITS
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(stmt).owes(VALUE_FORM_FITS.name):
        vouch(_program, stmt, VALUE_FORM_FITS, "expr_diagnostics")


def _check_indexed_assign_init_form(
    stmt, expr_types: dict, class_names, interface_names, source_file: str, class_decl=None
) -> None:
    """Does:    applies the unified `=`/`:=` rule (E2020/E3023) to an indexed
             target: `arr[i] = rhs` that copies an owning object must use
             `:= DUPLICATE`, never `=`, which copy-constructs the deleted owning handle.
    When:    _walk_stmt, on every IndexedAssignStmt.
    Expects: stmt: the IndexedAssignStmt. expr_types: the resolved expression table.
             class_names, interface_names: the known class and interface names.
             source_file: the file reported in. class_decl: the enclosing class, or
             None.
    Returns: nothing; the rule's verdict is not used, so nothing is vouched here.
    Mutates: nothing.
    Fails:   does nothing with no CES engine or no RHS.
    Errors:  through _check_assignment_op_form with `indexed` set: E3023 for a VALUE
             CLASS, a move-only `opaque`, or a type parameter that admits an owning type;
             E5006 for a misplaced EMPTY. Each fails the build.

    As in _check_assign_init_form, the LHS type is inferred from the RHS.
    """
    if not ces._ces:
        return
    init = getattr(stmt, "expr", None)
    if init is None:
        return
    t = resolved_of(expr_types, init)
    name = head_name(t) if t is not None else None
    is_array = is_dynamic_array(t) if t is not None else False
    _check_assignment_op_form(
        name,
        getattr(stmt, "op", "="),
        init,
        is_array,
        class_names,
        interface_names,
        source_file,
        getattr(stmt, "line", 0),
        class_decl,
        indexed=True,
        rhs_type_name=name,
    )


# DEAD-CANDIDATE 2026-12-03 — no caller: the W10095 check that used _char_conversion_warns
# is retired (E10096 refuses every cross-width char conversion), and _char_norm's only
# caller was _char_conversion_warns. Remove after a clean full run:
# def _char_norm(name: "str | None") -> "str | None":
#     """Does:    canonicalizes the `char` alias to `char32` (an owned `char` is a `char32`).
#     When:    _char_conversion_warns, its only caller.
#     Expects: name: a type name, or None.
#     Returns: "char32" for "char"; any other name, or None, unchanged.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#     """
#     return "char32" if name == "char" else name
#
#
# def _char_conversion_warns(src: "str | None", dst: "str | None") -> bool:
#     """Does:    tests whether an implicit `src` -> `dst` char-type conversion changes the
#              code unit, the W10095 trigger.
#     When:    no caller: the W10095 check in _check_char_conversion that used it is retired.
#     Expects: src, dst: type names, or None.
#     Returns: True for every distinct char-type pair except `char16 -> char32` (a
#              non-surrogate UTF-16 unit is the same UTF-32 scalar); False for a non-char
#              or same-type pair.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#
#     Mirrors clang's `-Wcharacter-conversion` (verified empirically).
#     """
#     s, d = _char_norm(src), _char_norm(dst)
#     chars = {"char8", "char16", "char32"}
#     if s not in chars or d not in chars or s == d:
#         return False
#     return not (s == "char16" and d == "char32")


def _check_char_literal_fits(target_type, lit, source_file: str, line: int) -> None:
    """Does:    refuses a char LITERAL whose code point the declared char slot cannot hold
             WHOLE.
    When:    _check_char_conversion and _check_numeric_coercion, on a char literal bound
             to a char slot.
    Expects: target_type: the declared slot's TypeRef. lit: the CharLit. source_file,
             line: the location.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine, for a non-char slot, or for a literal that
             is not one character.
    Errors:  E2151 when the narrowest char that holds the code point is wider than the
             slot; it reports and continues (the RecoverableError is caught), and the
             error fails the build.

    The question is the LOCKED one `primitives.smallest_char_for` answers: a `char8` is a
    UTF-8 code unit, so its boundary is U+007F, not 0xFF (`'ç'`, U+00E7, is two UTF-8 bytes
    and no single char8), and a `char16` holds one non-surrogate BMP unit. Read from the
    SLOT because a literal that did not fit keeps char32, so its own stamp no longer says
    what was asked of it. Without this check the case is SILENT: the literal stays char32,
    and no other check looks at a literal RHS, so `char8 c = 'ç'` would emit the code point U+00E7
    into a `char8_t`, a code point where a code unit was declared.
    """
    if not ces._ces:
        return
    tp = primitives.get(
        primitives.canonical(getattr(target_type, "name", "") or "")
        or (getattr(target_type, "name", "") or "")
    )
    if tp is None or tp.kind != "char" or tp.bit_width is None:
        return
    value = getattr(lit, "value", None)
    if not isinstance(value, str) or len(value) != 1:
        return
    narrowest = primitives.get(primitives.smallest_char_for(ord(value)))
    if narrowest is None or narrowest.bit_width is None:
        return
    if narrowest.bit_width > tp.bit_width:
        from compiler.common.ces import RecoverableError

        try:
            ces._ces.report_error(2151, source_file or "", line or 0, 0, at=lit)
        except RecoverableError:
            pass


def _check_char_conversion(
    target_type,
    src_node,
    expr_types: dict,
    source_file: str,
    line: int,
    declaring_target: "str | None" = None,
) -> None:
    """Does:    hands a char literal bound to a char slot to _check_char_literal_fits;
             nothing else is checked here any more.
    When:    _walk_stmt, on a VarDecl and on a RETURN from a single-value method.
    Expects: target_type: the declared LHS or return TypeRef. src_node: the assigned or
             returned expression. expr_types: the resolved expression table.
             source_file, line: the location. declaring_target: the primitive a
             conversion OPERATOR declares it returns, or None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine, a missing type or expression, an array
             slot, a crossing into the operator's own declaring_target (the door
             defining itself), and for every non-literal value.
    Errors:  E2151, through _check_char_literal_fits, which reports and continues.

    W10095 (implicit cross-char-type conversion, clang `-Wcharacter-conversion` parity)
    is retired here: a cross-width char conversion is now E10096 from the shared
    `coercion_kind` door in every position (declaration, assignment, argument and return),
    so the warning would
    double-report a site that is already an error, and its `char16 -> char32` exemption is
    exactly the hole the rule closes. A char literal context-types to the slot, so it
    is no cross-type reinterpret, UNLESS the slot's CODE UNIT cannot carry the code point
    (`char8 x` given U+0100): that is E2151's question.
    """
    if not ces._ces or target_type is None or src_node is None:
        return
    if (
        declaring_target is not None
        and primitives.canonical(str(getattr(target_type, "name", ""))) == declaring_target
    ):
        return
    if getattr(target_type, "is_array", False):
        return
    if isinstance(src_node, CharLit):
        # A char literal context-types to the slot, so there is no cross-type
        # reinterpret to warn about — UNLESS the slot's CODE UNIT cannot carry
        # the code point, in which case the literal kept char32 and the slot is
        # a narrowing the developer wrote in full view. That is E2151's
        # sentence, the offset minus the offset: `char8 x = '\U00000100'` is
        # `char8 a = '\U000000FF' + 1` with the addition already done, and a
        # compile-time-known code point outside the width's range deserves the
        # same refusal whether or not an operator put it there. (Without it the
        # literal silently stays char32 and only the runtime notices.)
        _check_char_literal_fits(target_type, src_node, source_file, line)
        return
    if isinstance(src_node, (*INTEGER_LITERALS, FloatLit, BoolLit, StringLit)):
        return
    st = resolved_of(expr_types, src_node)
    if st is None or is_dynamic_array(st):
        return
    return


# ── The non-literal declaration-init check (E2002) ───────────────────────────
#
# A non-literal RHS needs no general compatibility lattice: the
# numeric lattice is already decided for a non-literal RHS by E2007 (narrowing)
# and E10096 (implicit conversion) —
#
#   int64 a = i32   legal (widen)      int32 a = i64    E2007
#   float64 a = i32 legal (widen)      int32 a = f64    E2007
#   char32 a = i32  legal (kernel)     int32 a = ch     E10096
#   number a = i32  legal (widen in)   int32 a = nm     E10096
#   uint32 a = i32  E2007 (sign)
#
# What remains is not a lattice but a short, enumerable residue that would reach
# clang or — worse — compile silently:
#
#   boolean a = i32 / f64 / ch   LEGAL, and C++ applies a truthiness conversion
#   char32  a = f64              LEGAL, a float landing in a char
#   int32 a = w / Widget a := i32 / String a := w / Widget a := st   clang
#
# This check owns exactly that residue. It never adjudicates two numerics —
# widths and signs belong to E2007/E10096, and firing here as well would double
# report. It stays silent on `number`/`complex`/`decimal128`/`opaque` (they have
# conversion surfaces), on enums (enum-to-int is a named hazard of the original
# deferral and is untouched), on type parameters, on arrays, and on any type it
# cannot name confidently.
_K_STRING, _K_BOOL, _K_INT, _K_FLOAT, _K_CHAR, _K_CLASS = (
    "string",
    "bool",
    "int",
    "float",
    "char",
    "class",
)
# The value-class numerics get a kind ONLY against a text type. They stay in
# `_E2002_EXEMPT` for every other partner — widening a primitive into `number`
# is implicit and legal (I.D.g) — but "each has a conversion surface" never
# covered TEXT: that surface is the explicit `INTO String` / `AS <numeric>`,
# and `String s = d` had been admitted here and refused by clang. So
# `String s = <primitive-number>` fails with E2002, as it does for
# every other numeric primitive.
_K_VALNUM = "valnum"
_VALUE_NUMERICS = frozenset({"number", "complex", "decimal128", "Number", "Complex", "Decimal128"})
# The TEXT family, not just `String`. `interfaces.ev:137` declares
# `GROUP Text { String, DynamicString, ByteBuffer, DynamicByteBuffer }` and the
# constitution names that declaration the authority for the set; the two VIEW
# classes are the same family and are included for the same reason — a
# primitive is not a text value under any of these spellings, in either
# direction: any assignment of a primitive to a String instance is an error, and
# so is one to any of the Text Group classes.
_KIND_OF = {
    "String": _K_STRING,
    "DynamicString": _K_STRING,
    "ByteBuffer": _K_STRING,
    "DynamicByteBuffer": _K_STRING,
    "StringView": _K_STRING,
    "ByteBufferView": _K_STRING,
    "boolean": _K_BOOL,
    "int8": _K_INT,
    "int16": _K_INT,
    "int32": _K_INT,
    "int64": _K_INT,
    "uint8": _K_INT,
    "uint16": _K_INT,
    "uint32": _K_INT,
    "uint64": _K_INT,
    # THE 128-BIT PAIR BELONGS HERE TOO. Without them this check falls silent on
    # them entirely: `rk`/`dk` come back None, `int128` is neither a declared class
    # nor a struct, and the function returns before reaching any rule. So
    # `String s := <int128>` would be admitted and emitted as a raw `__int128` into
    # an `_ev_unique<String>`, and `int128 v := <String>` as a `const String*` into
    # an `__int128`.
    "int128": _K_INT,
    "uint128": _K_INT,
    "binary": _K_INT,
    "float32": _K_FLOAT,
    "float64": _K_FLOAT,
    "char": _K_CHAR,
    "char8": _K_CHAR,
    "char16": _K_CHAR,
    "char32": _K_CHAR,
}
# Types this check must NOT judge: value-class-backed numerics and the
# type-erasure primitive all carry conversion surfaces of their own.
# Both spellings: the lowercase primitive surface names AND the compiler-known
# backing value-classes. Each carries its own conversion surface — widening a
# primitive INTO a `number` is implicit and legal (I.D.g), so this check must
# not adjudicate them in either direction: the obvious exceptions are Complex,
# Number, and Decimal128.
_E2002_EXEMPT = frozenset(
    {
        "number",
        "complex",
        "decimal128",
        "opaque",
        "Number",
        "Complex",
        "Decimal128",
        "STATUS",
        "VOID",
        "LAMBDA",
    }
)
# (declared_kind, rhs_kind) pairs that are legal and must stay silent. Every
# other cross-kind pair in `_KIND_OF` fires. Same-kind pairs never reach here.
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
_E2002_OK = frozenset({
    (_K_FLOAT, _K_INT),    # integer widens into a float (I.D)
    (_K_CHAR,  _K_INT),    # `char32 c = 0x0B` — the kernel idiom
    (_K_INT,   _K_CHAR),   # owned by E10096; do not double-report
    (_K_INT,   _K_BOOL),   # owned by E10096
    # float -> int is a NARROWING and E2007 says so precisely ("narrowing
    # conversion requires AS"). Without this line the kind rule
    # claimed it first and replaced a specific message with a generic one —
    # caught by re-running the ground-truth matrix, not by any gate.
    (_K_INT,   _K_FLOAT),
})
# fmt: on


def _check_vardecl_string_primitive(
    stmt,
    init,
    declared,
    expr_types,
    classes_by_name,
    struct_names,
    source_file: str,
    declaring_target: "str | None" = None,
) -> None:
    """Does:    refuses a NON-literal declaration initializer whose KIND does not fit the
             declared type: a primitive into a text, object or struct instance, or the
             reverse (E2002), and a boolean crossing against another primitive (E10096).
    When:    _check_vardecl_type, for every initializer that is not a literal.
    Expects: stmt: the VarDecl. init: its initializer. declared: the declared TypeRef.
             expr_types: the resolved expression table. classes_by_name: class name ->
             declaration. struct_names: the STRUCT names. source_file: the fallback
             file. declaring_target: the primitive a conversion OPERATOR declares it
             returns, or None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   silent, by design, on: a declared type that is unknown or the operator's
             own declaring_target; an array, fixed or N-D declaration or
             RHS; two types of the same kind (widths and signs are E2007 / E10096's);
             `number`/`complex`/`decimal128`/`opaque`, their value classes, STATUS, VOID
             and LAMBDA, except a value-class numeric facing TEXT;
             an `=@` binding (E2048 / E2075 own it); ENUMS and type parameters; and the
             pairs in _E2002_OK.
    Errors:  a refused conversion, fatal: E10096 for a boolean against another primitive
             (I.D.i(b.iii)), E2139/E2149 for a `binary` value into a char or boolean.
             E2002 for any other cross-kind pair, anchored on the RHS; it reports and
             continues (the RecoverableError is caught). Each fails the build.

    THE RULE: assigning a primitive to a text instance is
    an error and so is the reverse; the same holds for an object or struct instance; the
    exceptions are `Number`, `Complex` and `Decimal128`.

    The boolean slot is asked BEFORE the exempt set and the `_KIND_OF` lookups, because
    both were where the hole was: `boolean x = i128` and `number`/`decimal128`/`complex`
    partners were admitted and then refused by clang (three of the matrix's 71 BROKEN
    rows). Its code is E10096, not E2002, so the declaration agrees with the assignment,
    return and argument arms. A `String` or a class
    on the other side is not a conversion question, and E2002 is the right sentence for
    `boolean x = someWidget`. An OCTET into a `char` or `boolean` is I.D.i's own refusal
    (the five octet refusals).

    `$!` reaches here already typed `String` (expr_typing types it from I.M.i(c)), so
    `int myerr := $!` is caught by the ordinary LHS/RHS path rather than by anything
    pipe-aware, which is the point: the token is ordinary once it carries its type.
    """
    if declared is None or init is None:
        return
    declared_name = getattr(declared, "name", None)
    if declared_name in (None, "?"):
        return
    # Inside a conversion operator, a crossing INTO the type the
    # operator declares it RETURNS is the operator's whole job, and this arm's
    # kind rule is exactly what would refuse it (`OPERATOR INTO (FROM char8 v)
    # RETURNS float32 { float32 result = v }` is _K_FLOAT vs _K_CHAR, six of
    # them in `PrimitiveConversions.ev`). The declared-target admission is the
    # same one `coercion.CoerceKind.NARROW_BY_OPERATOR` names for the numeric
    # arms — stated here rather than routed through `coercion_kind` because
    # this rule is about KINDS, not widths, and never called it.
    if (
        declaring_target is not None
        and primitives.canonical(str(declared_name)) == declaring_target
    ):
        return
    # An ARRAY or N-D declaration is a different shape; leave it alone.
    if (
        getattr(declared, "is_array", False)
        or getattr(declared, "fixed_dims", None)
        or getattr(declared, "is_ndarray", False)
    ):
        return
    rhs_t = resolved_of(expr_types, init)
    rhs_name = head_name(rhs_t)
    if rhs_name in (None, "?", "UNKNOWN"):
        return
    if (
        is_dynamic_array(rhs_t)
        or (array_dims(rhs_t) if is_fixed_array(rhs_t) else None)
        or is_ndarray(rhs_t)
    ):
        return
    # ── I.D.i(b.iii): the BOOLEAN slot, both ways ────────────────────────────
    # Asked BEFORE the exempt set and before the `_KIND_OF` lookups, because
    # both of those are where the hole was. `_KIND_OF` knows no 128-bit width,
    # so `boolean x = i128` and `boolean x = u128` fell through the whole check
    # and were ADMITTED while every narrower width took E2002; and `number` /
    # `decimal128` / `complex` sit in `_E2002_EXEMPT`, so those three admitted
    # here and were then refused by clang.
    #
    # The CODE is E10096, not E2002 — this arm is the one place the boolean
    # crossing was reported differently at a DECLARATION than at an assignment,
    # return or argument, all three of which already say E10096 through
    # `report_refused_conversion`. Which of the two to keep is settled by what
    # each says: E2002 is "RHS type incompatible with declared type" and its
    # remedy is `int32 x = 42` — a shape complaint with no door in it, while a
    # crossing IS a conversion question and E10096's remedy names the door. So
    # the four arms agree, and they agree on the
    # conversion code.
    #
    # Restricted to a PRIMITIVE partner: a `String` or a class on the other
    # side is not a conversion question at all, and E2002 is the right sentence
    # for `boolean x = someWidget`.
    _dn = primitives.canonical(str(declared_name)) or str(declared_name)
    _rn = primitives.canonical(str(rhs_name)) or str(rhs_name)
    if (_dn == "boolean") != (_rn == "boolean"):
        _other_name = _rn if _dn == "boolean" else _dn
        if primitives.get(_other_name) is not None:
            from compiler.analyze.support import report_refused_conversion

            report_refused_conversion(
                rhs_t,
                _declared(declared),
                file_of(init) or source_file or "",
                getattr(init, "line", 0) or getattr(stmt, "line", 0) or 0,
                getattr(init, "col", 0) or 0,
                at=init,
            )
            return
    if declared_name in _E2002_EXEMPT or rhs_name in _E2002_EXEMPT:
        # Exempt, except a value-class numeric facing TEXT (see `_K_VALNUM`).
        _text_vs_valnum = (
            declared_name in _VALUE_NUMERICS and _KIND_OF.get(str(rhs_name)) == _K_STRING
        ) or (rhs_name in _VALUE_NUMERICS and _KIND_OF.get(str(declared_name)) == _K_STRING)
        if not _text_vs_valnum:
            return
    # A REFERENCE / MUTABLE REFERENCE binding is a different rule set (E2048/
    # E2075 own it); an `=@` decl is not a value assignment.
    if getattr(stmt, "op", "=") == "=@":
        return
    dname = str(declared_name)
    rname = str(rhs_name)
    dk = _KIND_OF.get(dname) or (_K_VALNUM if dname in _VALUE_NUMERICS else None)
    rk = _KIND_OF.get(rname) or (_K_VALNUM if rname in _VALUE_NUMERICS else None)
    # A name this table does not know is a class, interface, enum, struct or
    # type parameter. Only judge it against a KNOWN primitive kind, and only
    # when it is a DECLARED CLASS — that leaves enums and type params alone.
    if dk is None and rk is None:
        return
    # A STRUCT counts as an object instance here, exactly like a class. Any
    # other unknown name — an ENUM, a type parameter, a generic — is left
    # alone: enum-to-int is legal and a named hazard of the original deferral.
    if dk is None:
        if dname not in (classes_by_name or {}) and dname not in (struct_names or frozenset()):
            return
        dk = _K_CLASS
    if rk is None:
        if rname not in (classes_by_name or {}) and rname not in (struct_names or frozenset()):
            return
        rk = _K_CLASS
    if dk == rk:
        return  # widths/signs are E2007's and E10096's
    # An OCTET landing in a `char` or `boolean` slot is not a kind mismatch
    # between two numbers-ish things; it is I.D.i's own refusal, and the
    # numeric arm never sees these two targets. `(_K_CHAR, _K_INT)` is in the
    # OK set for `char32 c = 0x0B`, which is a LITERAL adopting its slot — a
    # `binary` VALUE is not that. (the five octet refusals.)
    if rname == "binary" and dk in (_K_CHAR, _K_BOOL):
        from compiler.analyze.support import report_refused_conversion

        report_refused_conversion(
            rhs_t,
            _declared(declared),
            file_of(init) or source_file or "",
            getattr(init, "line", 0) or getattr(stmt, "line", 0) or 0,
            getattr(init, "col", 0) or 0,
            at=init,
        )
        return
    if (dk, rk) in _E2002_OK:
        return
    bad = f"a `{rhs_name}` value"
    if ces._ces:
        from compiler.common.ces import RecoverableError

        try:
            # ANCHOR ON THE RHS, not the declaration. `stmt`'s span runs to the
            # end of the initialiser, so this drew a caret across the whole
            # line when only the right-hand side is wrong — the same error I
            # made on W10002. `init` is what the fix rewrites.
            ces._ces.report_error(
                2002,
                file_of(init) or source_file or "",
                getattr(init, "line", 0) or getattr(stmt, "line", 0) or 0,
                getattr(init, "col", 0) or 0,
                detail=f"`{stmt.name}` is declared `{declared_name}` but the RHS is {bad}",
                at=init,
            )
        except RecoverableError:
            pass


def _check_vardecl_type(
    stmt: VarDecl,
    expr_types: dict,
    classes_by_name: dict,
    source_file: str = "",
    struct_names=frozenset(),
    declaring_target: "str | None" = None,
) -> None:
    """Does:    checks that a declaration's initializer fits its declared type: a LITERAL
             initializer here, a non-literal one in _check_vardecl_string_primitive.
    When:    _walk_stmt, on every VarDecl, before _check_vardecl_init_form.
    Expects: stmt: the VarDecl. expr_types: the resolved expression table.
             classes_by_name: class name -> declaration. source_file: the fallback file.
             struct_names: the STRUCT names. declaring_target: the primitive a
             conversion OPERATOR declares it returns, or None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a CONSTANT (it has its own literal-type validator), a
             declaration with no initializer, an unknown declared type, or a literal
             into a type other than String, boolean, an integer, binary, a float or a
             char. A literal fits an equal kind, an int literal fits a float, and an
             int literal fits a char (the kernel writes `0x0B` as a char).
    Errors:  E2002 for any other literal (`int32 x = "hello"`, `String s = 42`,
             `boolean b = "yes"`, `String s = TRUE`), anchored on the literal; it is
             fatal, so the build fails. With no CES engine, a ValueError naming E2002.
             A non-literal initializer's errors are _check_vardecl_string_primitive's.

    A non-literal case needs no general compatibility lattice: the numeric lattice is
    already decided for a non-literal RHS by E2007 and E10096, so what is left is a short
    residue that would reach clang or compile silently.
    """
    if getattr(stmt, "is_constant", False):
        return
    init = stmt.init
    if init is None:
        return
    declared = stmt.type
    # NON-LITERAL RHS: one bounded family, not the general lattice.
    #
    # A general check is not possible yet — cross-width, enum-to-int and
    # generic-iterator patterns need the widening rule before it can run
    # without false-positiving the kernel. But every hazard it names is
    # NUMERIC or CLASS shaped. `String` against a primitive is neither: there
    # is no implicit conversion between them in either direction, at any
    # width, through any hierarchy. So this one pair is decidable today.
    #
    # It is worth deciding, because unchecked, the whole family reaches clang:
    # every one of these produces E9028 and no analyzer diagnostic:
    # `int myerr := s`, `int myerr = s`, `int32 x := s`, `boolean b = s`,
    # `float64 f = s`, `String s := n`. The literal path rejects
    # `int32 x = "hello"` and always has — and its battery case uses exactly
    # that literal, so the code fired, coverage stayed green, and the variable
    # form was never covered.
    if not isinstance(init, (StringLit, *INTEGER_LITERALS, FloatLit, CharLit, BoolLit)):
        _check_vardecl_string_primitive(
            stmt,
            init,
            declared,
            expr_types,
            classes_by_name,
            struct_names,
            source_file,
            declaring_target,
        )
        return
    if declared is None:
        return
    declared_name = getattr(declared, "name", None)
    if declared_name in (None, "?"):
        return
    # Skip when declared is itself a class (CREATE / class-typed
    # assignment is handled elsewhere; the literal path is for
    # primitive / String declarations).
    if declared_name not in (
        "String",
        "boolean",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "binary",
        "float32",
        "float64",
        "char",
        "char8",
        "char16",
        "char32",
    ):
        return

    # Categorize the literal kind.
    if isinstance(init, StringLit):
        lit_kind = "string"
    elif isinstance(init, INTEGER_LITERALS):
        lit_kind = "int"
    elif isinstance(init, FloatLit):
        lit_kind = "float"
    elif isinstance(init, BoolLit):
        lit_kind = "bool"
    else:  # CharLit
        lit_kind = "char"

    if declared_name == "String":
        decl_kind = "string"
    elif declared_name == "boolean":
        decl_kind = "bool"
    elif declared_name in ("char", "char8", "char16", "char32"):
        decl_kind = "char"
    elif declared_name in ("float32", "float64"):
        decl_kind = "float-or-int"  # accept both float / int literals
    else:  # integer family
        decl_kind = "int"

    # Compatibility rules — literals fit on these axes:
    if lit_kind == decl_kind:
        return
    if decl_kind == "float-or-int" and lit_kind in ("float", "int"):
        return
    if decl_kind == "int" and lit_kind == "int":
        return
    # Numeric→char and char→numeric literals: also accepted (the
    # kernel uses `0x0B` as char literal, etc.).
    if decl_kind == "char" and lit_kind == "int":
        return
    # All other combinations fire.
    if ces._ces:
        # `init` is the literal RHS — the subject, and what the fix rewrites.
        ces._ces.report_fatal(
            2002,
            file_of(init) or source_file,
            getattr(init, "line", 0) or getattr(stmt, "line", 0) or 0,
            getattr(init, "col", 0) or 0,
            at=init,
        )
    raise ValueError(
        f"[E2002] Type mismatch — `{stmt.name}` declared as "
        f"`{_format_type(declared)}` but the literal RHS is a "
        f"{lit_kind} literal."
    )


def _int_literal_value(expr):
    """Does:    reads the integer value of an integer-literal initializer, honouring a
             leading unary minus (`int8 x = -200`).
    When:    _check_int_literal_range, _check_int_literal_fits_int and
             _int_literal_lands_in_float, range-checking a literal.
    Expects: expr: an expression node.
    Returns: the int value; None when `expr` is not a plain integer literal or its
             negation.
    Mutates: nothing.
    Fails:   returns None for a variable, method call or compound RHS, which would need
             constant folding this check does not do in V1.
    Errors:  never.
    """
    if isinstance(expr, INTEGER_LITERALS):
        return expr.value
    if isinstance(expr, UnaryExpr) and expr.op == "-" and isinstance(expr.expr, INTEGER_LITERALS):
        return -expr.expr.value
    return None


# The range table lives in `primitives.int_range` so the TYPER can
# ask the same question (an integer literal adopts an operand's type when its value
# fits). Kept as a local name so the call sites below read unchanged.
_int_type_range = primitives.int_range


# ── Numeric coercion (literal polymorphism, widening, narrowing) ──────────────

# Same-sign widening ladder, built from the primitive table. A numeric value of
# type S may be used where type D is expected, without an explicit conversion,
# only when `_can_widen(S, D)` — same sign-family and not narrower, any integer
# to float64, or float32 to float64. Everything else (narrowing, sign-mixing,
# int→float32) requires an explicit conversion method (E2007).
_NUM_WIDEN: dict[str, tuple[str, int]] = {
    p.name: (p.kind, p.bit_width)
    for p in primitives.all_active()
    if p.kind in ("signed_int", "unsigned_int", "float") and p.bit_width is not None
}


# `_can_widen` is the single widening lattice from primitives.py (signed/
# unsigned same-family, any integer → any float, float32 → float64).
_can_widen = primitives.widens_to


def _fold_const(expr):
    """Does:    folds a compile-time-constant numeric expression to its Python value, so
             `100 + 28` folds to 128 and the range check sees the post-fold value
             (constitution I.D.ii).
    When:    _check_numeric_coercion, _crossing_shape_of, _value_upper_bound_bits,
             _check_octet_no_match, _constant_locals and _check_array_lit_elements;
             recursively on each operand.
    Expects: expr: an expression node.
    Returns: an int or float: integer and float literals, a leading unary `-`, postfix
             factorial up to 20! (the largest that fits int64), `^` with an integer
             exponent 0..64 and a base of magnitude at most 2^32, and `+ - * / ~/ %`
             over constant operands. Two integers divide as integers, truncating
             (I.F.ii(a.ii): `7 / 2` is 3); a float `/` by zero folds to IEEE +-inf or
             nan, so the float literal-range check (E1027) rejects `1.0/0.0`. None when
             `expr` is not a numeric constant.
    Mutates: nothing.
    Fails:   returns None for a non-constant, a factorial or power outside its bound,
             and an integer `/`, `~/` or `%` by zero (the runtime PANIC, not a
             fold).
    Errors:  never; a ZeroDivisionError or ValueError in the arithmetic folds to None.

    `^` and `!` are folded too, so `int32 i = 3! ^ 2` is range-checked rather than
    reported as a narrowing. A huge exponent is a runtime PANIC (`ev_ipow` traps on
    `__builtin_mul_overflow`), and a negative or float exponent is the float64 `_ev_pow`
    path; neither is folded.
    """
    if isinstance(expr, INTEGER_LITERALS):
        return expr.value
    if isinstance(expr, FloatLit):
        return expr.value
    if isinstance(expr, UnaryExpr) and expr.op == "-":
        v = _fold_const(expr.expr)
        return None if v is None else -v
    # Postfix factorial `3!` (parsed as UnaryExpr("!post", …)). Bounded at 20!,
    # which is the largest that fits int64 — beyond it the fold would compute an
    # arbitrarily large Python int to answer a question whose answer is always
    # "does not fit". Folding `^` and `!` is what lets `int32 i = 3! ^ 2` be
    # range-checked rather than reported as a narrowing.
    if isinstance(expr, UnaryExpr) and expr.op == "!post":
        v = _fold_const(expr.expr)
        if isinstance(v, int) and 0 <= v <= 20:
            return math.factorial(v)
        return None
    if isinstance(expr, BinaryExpr) and expr.op == "^":
        a = _fold_const(expr.left)
        b = _fold_const(expr.right)
        if a is None or b is None:
            return None
        # Integer power only, and only in a range worth folding. A negative or
        # float exponent is the float64 `_ev_pow` path, whose result the caller
        # range-checks as a float; a huge exponent is a runtime PANIC
        # (`ev_ipow` traps on `__builtin_mul_overflow`), not a fold.
        if isinstance(a, int) and isinstance(b, int) and 0 <= b <= 64 and abs(a) <= (1 << 32):
            return a**b
        return None
    if isinstance(expr, BinaryExpr) and expr.op in ("+", "-", "*", "/", "~/", "%"):
        a = _fold_const(expr.left)
        b = _fold_const(expr.right)
        if a is None or b is None:
            return None
        try:
            if expr.op == "+":
                return a + b
            if expr.op == "-":
                return a - b
            if expr.op == "*":
                return a * b
            if expr.op == "/":
                if isinstance(a, int) and isinstance(b, int):
                    # Two integers divide as integers, truncating (I.F.ii(a.ii):
                    # `7 / 2` is 3); by zero is the runtime PANIC, not a fold.
                    if b == 0:
                        return None
                    q = abs(a) // abs(b)
                    return q if (a >= 0) == (b >= 0) else -q
                if b != 0:
                    return a / b  # true-div → float
                # ÷0 on the true-division `/` is IEEE ±inf / nan, NOT a fold
                # failure — returning it lets the float literal-range check
                # (E1027) reject `float64 x = 1.0/0.0` as a hand-authored
                # infinity (decision 4). Integer `~/` and `%` by zero stay None
                # (a runtime PANIC, not a compile-time fold).
                return math.copysign(math.inf, a) if a != 0 else math.nan
            if expr.op == "~/":
                if b == 0:
                    return None
                return math.floor(a / b)  # floor-div → int
            if expr.op == "%":
                return a % b if b != 0 else None
        except (ZeroDivisionError, ValueError):
            return None
    return None


def _value_upper_bound_bits(expr, expr_types: dict):
    """Does:    finds how many value bits an expression can provably occupy, from a
             constant mask, modulo or right shift.
    When:    _crossing_shape_of, filling CrossingShape.value_bits, so I.D.viii's
             "narrowing only where the compiler can prove it safe" clause admits the
             bit-exact idioms (`x BAND 0xFFFFFFFF`, `x % 256`, `x RSHIFT k`) without an
             explicit conversion.
    Expects: expr: an expression node. expr_types: the resolved expression table.
    Returns: the bit count: a non-negative constant BAND operand's bit length (either
             side), `(c - 1)`'s bit length for `% c` with c > 0, or the left operand's
             width minus k (at least 0) for `RSHIFT k`. None when not provable.
    Mutates: nothing.
    Fails:   returns None for any other expression.
    Errors:  never.
    """
    if not isinstance(expr, BinaryExpr):
        return None
    if expr.op == "BAND":
        for operand in (expr.right, expr.left):
            c = _fold_const(operand)
            if isinstance(c, int) and c >= 0:
                return c.bit_length()
    elif expr.op == "%":
        c = _fold_const(expr.right)
        if isinstance(c, int) and c > 0:
            return (c - 1).bit_length()
    elif expr.op == "RSHIFT":
        k = _fold_const(expr.right)
        st = resolved_of(expr_types, expr.left)
        sp = primitives.get(primitives.canonical(head_name(st) or "") or "") if st else None
        if isinstance(k, int) and k >= 0 and sp is not None and sp.bit_width:
            return max(0, sp.bit_width - k)
    return None


def _is_bit_literal(node) -> bool:
    """Does:    tests whether a node is a bare integer literal (any integer-literal
             spelling).
    When:    _crossing_shape_of, finding the literal side of a BAND / BOR / BXOR.
    Expects: node: an expression node.
    Returns: True for an INTEGER_LITERALS node; a unary minus is not peeled.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return isinstance(node, INTEGER_LITERALS)


# Decimal128 storage: int128 coefficient, int32 exponent (primitives.py I.D.i).
_INT128_MAX = (1 << 127) - 1
_INT128_MIN = -(1 << 127)
_INT32_MAX = (1 << 31) - 1
_INT32_MIN = -(1 << 31)


def _check_decimal_literal_range(init, source_file: str, line: int) -> None:
    """Does:    checks that a `decimal128` literal's EXACT (coeff, exp), value =
             coeff x 10^exp decomposed from the raw lexeme (never binary float), fits
             Decimal128's int128 coefficient and int32 exponent.
    When:    _check_numeric_coercion (a declaration) and diagnose_literal_fit (any
             literal landing in a decimal128 slot).
    Expects: init: the literal, optionally under a unary minus. source_file, line: the
             fallback location.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine, for a non-literal (a variable or compound
             RHS has no lexeme to decompose), or for a lexeme that does not decompose.
    Errors:  E1027 on a literal that does not fit; it is fatal, so the build fails.

    Uses the SAME `decompose_decimal_lexeme` as `evir.build_ir` builds the value with,
    so the check and the construction cannot drift.
    """
    if not ces._ces:
        return
    node = init
    if isinstance(node, UnaryExpr) and node.op == "-":
        node = node.expr
    if not isinstance(node, (*INTEGER_LITERALS, FloatLit)):
        return
    text = (getattr(node, "text", "") or "").strip().lstrip("+-")
    if not text:
        return
    decomposed = decompose_decimal_lexeme(text)
    if decomposed is None:
        return
    coeff, exp = decomposed
    if not (_INT128_MIN <= coeff <= _INT128_MAX) or not (_INT32_MIN <= exp <= _INT32_MAX):
        # `init` is the literal that does not fit.
        ces._ces.report_fatal(
            1027,
            file_of(init) or source_file or "",
            getattr(init, "line", 0) or line,
            getattr(init, "col", 0) or 0,
            at=init,
        )


def _literal_is_nonzero_float(expr) -> bool:
    """Does:    tests whether an expression is a bare float literal (or its unary minus)
             whose WRITTEN mantissa is non-zero, so a fold to exactly 0.0 means it
             UNDERFLOWED (`1e-400`, a typo), not that the author wrote zero.
    When:    _float_lands, refusing a literal that underflowed to zero.
    Expects: expr: an expression node.
    Returns: True when the text before any `e`/`E` has a non-zero digit; False for
             `0.0`, `0e5`, a non-float, and any compound expression (`1.0 - 1.0`
             legitimately yields zero).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    node = expr
    if isinstance(node, UnaryExpr) and node.op == "-":
        node = node.expr
    if not isinstance(node, FloatLit):
        return False
    mantissa = (getattr(node, "text", "") or "").split("e")[0].split("E")[0]
    return any(ch.isdigit() and ch != "0" for ch in mantissa)


def _check_foreign_arg_coercion(
    call, expr_types: dict, foreigns: dict, source_file: str, hier=None, opaque_names=frozenset()
) -> None:
    """Does:    checks each argument of a `FOREIGN::name(...)` call against the width and
             kind of its BIND parameter: the FFI arm of I.F/I.D.viii.
    When:    diagnose_arg_coercion, for every call whose receiver is `FOREIGN`.
    Expects: call: the MethodCallExpr. expr_types: the resolved expression table.
             foreigns: bound name -> this program's ForeignDecl. source_file: the file
             reported in. hier: the type hierarchy, or None. opaque_names: every
             FOREIGN_TYPE BIND handle name.
    Returns: nothing.
    Mutates: vouches CALL_ARGUMENTS_CONVERT on the call when every argument has its
             parameter and each was admitted.
    Fails:   does nothing with no CES engine or a name that binds nothing (a
             dependency's bind is found through call_resolutions). Skips arguments past
             the parameter list (arity is checked elsewhere) and those whose types do
             not resolve; a parameter typed by the bind's own type parameter (`LOAD T
             out`) is admitted, since C moves it through its address.
    Errors:  a refused conversion (E10096, or an octet's E2139/E2145/E2147/E2149) for an
             argument that narrows or lands in the wrong kind; it is fatal, so the build
             fails.

    `FOREIGN::ev_str_find32(src, start, hlen, needle, nlen)` binds a C signature whose
    parameter widths are written in the `.ev`. Passing an int64 there narrows AT THE ABI
    BOUNDARY, and nothing saw it: the emitter writes a bare C call and the C compiler takes
    the implicit conversion without a word. A narrowing into a C function that then
    INDEXES A BUFFER with it is an out-of-bounds access, and the `FOREIGN BIND`
    declaration is the only place the compiler can see the C side's expectation at all.

    TWO questions, and both must pass: `_conversion_is_implicit` (does it lose
    information, the width rule) and `slot_fits` (the kind question, with its
    carve-outs: a LITERAL adopts its slot, and a C-ABI type is widthless by I.D.x).
    `opaque` and every FOREIGN_TYPE handle are interchangeable at the boundary, as
    `foreign_bind_diagnostics._is_boundary_type` treats them.
    """
    if not ces._ces:
        return
    decl = foreigns.get(getattr(call, "method", ""))
    if decl is None:
        # A dependency's bind, called from its template code instantiated here.
        record = (
            (getattr(_program, "call_resolutions", None) or {}).get(call.nid)
            if _program is not None
            else None
        )
        if record is not None and type(record.decl).__name__ == "ForeignDecl":
            decl = record.decl
    if decl is None:
        return  # not a bound name — the unknown/unused arms own it
    params = list(getattr(decl, "params", None) or [])
    bind_tparams = set(getattr(decl, "type_params", None) or ())
    arguments = list(getattr(call, "args", None) or [])
    # Each argument this rule judged and ADMITTED; the call's proof needs them all.
    admitted = 0
    for i, arg in enumerate(arguments):
        if i >= len(params):
            break  # arity is checked elsewhere
        if getattr(getattr(params[i], "type", None), "name", None) in bind_tparams:
            admitted += 1  # a generic bind's `LOAD T out`: C moves an element through
            continue  # its address — no width to narrow
        dst = _declared(getattr(params[i], "type", None))
        if dst is None:
            continue
        src = resolved_of(expr_types, arg)
        if src is None:
            continue
        # TWO questions, and both must pass, because they are not the same
        # question. `_conversion_is_implicit` asks whether the conversion LOSES
        # information — the width rule. It answers True for `int32 ->
        # String`, because a cross-KIND landing is not a narrowing at all, and
        # so nothing caught an int32 handed to a `String` parameter or a text
        # return landing in an int64. `slot_fits` is that second question, the
        # same rule the destructure and pipe-slot checks ask, and it carries the
        # two carve-outs this position needs: a LITERAL adopts its slot
        # (`FOREIGN::open(path, O_RDONLY, 0)`), and a C-ABI type is widthless by
        # I.D.x so no width comparison against it is answerable
        # (`send(.fd, data, length, 0)` into a `C.size_t`).
        # `opaque` and every FOREIGN_TYPE BIND handle are interchangeable AT
        # THE BOUNDARY — `foreign_bind_diagnostics._is_boundary_type` already
        # treats them as one class (`name == "opaque" or name in opaque_names`),
        # which is why a field declared `opaque ctx` legally feeds an `SslCtx`
        # parameter. That is an erased handle meeting its named counterpart, not
        # a conversion, so the slot question does not apply to it.
        _gn = head_name(src)
        _wn = head_name(dst)
        _erased = {"opaque"} | (opaque_names or set())
        from compiler.analyze.support import SlotVerdict, slot_fits, slot_verdict

        if _conversion_is_implicit(src, dst, arg, expr_types) and (
            _gn in _erased or _wn in _erased or slot_fits(src, dst, hier, (), expr=arg)
        ):
            # Proven only when ADMITTED: both sides erased handles, or the
            # admission rule's own yes — never a landing it declined to judge.
            if (
                (_gn in _erased and _wn in _erased)
                or slot_verdict(src, dst, hier, (), expr=arg) is SlotVerdict.ADMITTED
                or _conversion_admitted(src, dst, arg, expr_types)
            ):
                admitted += 1
            continue
        from compiler.analyze.support import report_refused_conversion

        report_refused_conversion(
            src,
            dst,
            source_file or "",
            getattr(arg, "line", 0) or getattr(call, "line", 0) or 0,
            getattr(arg, "col", 0) or 0,
            at=arg,
        )
    # The positive branch: every argument has its parameter
    # and every one was admitted (a refused one is not counted).
    if len(arguments) == len(params) and admitted == len(arguments):
        from compiler.analyze.acceptance.obligations import CALL_ARGUMENTS_CONVERT
        from compiler.analyze.acceptance.proof import vouch

        vouch(_program, call, CALL_ARGUMENTS_CONVERT, "arg_coercion")


def diagnose_arg_coercion(program, index=None) -> None:
    """Does:    checks every method-call argument against its parameter's width and kind:
             the ARGUMENT arm of the width rule, as a program-level pass.
    When:    the analyzer pipeline's `arg_coercion` pass (pipeline_definition), after
             `octet_literal_adoption`; also tests/test_conversion_proofs.py.
    Expects: program: the analyzed Program. index: the shared node index, or None.
    Returns: nothing.
    Mutates: publishes `program` as the module's program under check; vouches
             CALL_ARGUMENTS_CONVERT on calls whose arguments all land.
    Fails:   does nothing with no CES engine, no symbol tables, or when typing never
             ran.
    Errors:  none of its own; the refused conversions (E10096 and the octet codes), E2147
             and E2136 that _check_foreign_arg_coercion and _check_arg_coercion report
             propagate.

    Program-level, not per-statement, for a specific reason: a walk that recurses into
    nested bodies, called from the statement walk, would report a call inside an IF once
    for the IF and again for the statement itself. It visits each MethodCallExpr on the
    shared node index once, and takes the caller's class from the call's declaration
    chain, so an argument typed by the caller's type parameter is
    resolved in the right class: a PROGRAM-WIDE map of parameter names would hand the
    int-keyed dictionary a byte, since `K` is `binary` in StringKeyedDictionary but an
    integer in IntKeyedDictionary.
    """
    if not ces._ces:
        return
    tables = getattr(program, "symbols", None)
    if tables is None or getattr(program, "expr_types", None) is None:
        return
    expr_types = ensure_expression_types_resolved(program, index)
    _set_program(program)
    from compiler.analyze.type_hierarchy import build_type_hierarchy
    from compiler.analyze.support import slot_fits  # noqa: F401

    _hier = build_type_hierarchy(tables)
    # Every FOREIGN_TYPE BIND handle name — erased at the boundary, same as
    # `opaque` itself.
    _opaque_names = frozenset(
        getattr(b, "name", "")
        for b in (getattr(program, "foreign_type_binds", None) or ())
        if getattr(b, "name", None)
    )
    src_file = getattr(program, "source_file", "") or ""
    # WHICH CLASS each call sits in. `_iter_method_calls` is program-level by
    # design (its docstring: a per-statement walk double-visits a call inside an
    # IF), so the enclosing declaration is not in hand at the loop — yet the
    # CALLER's type parameters are what decide an argument typed by one.
    #
    # A PROGRAM-WIDE map of parameter names would be wrong, not merely loose: `K`
    # is pinned to `binary` in StringKeyedDictionary and ProHashDictionary and
    # constrained to `int32, int64, …` in IntKeyedDictionary. Resolving `K`
    # globally would hand the int-keyed dictionary a byte. So the owner is
    # recorded per CALL NODE, in one extra walk, and scoping stays exact. The
    # owner comes from the call's declaration chain on the shared node index:
    # `_calls_by_owner` walked METHOD, INIT and CLEANUP bodies only, so a call
    # inside a CONVERSIONS operator had no owner, and an argument typed by the
    # host's type parameter could not be resolved. FOREIGN BIND signatures, by
    # bound name. A `FOREIGN::name(...)` call parses as
    # `MethodCallExpr(VarRef("FOREIGN"), name, args)`, so the ordinary
    # class-resolution path cannot reach it — `FOREIGN` is a sentinel, not a type.
    foreigns = {fd.name: fd for fd in (getattr(program, "foreigns", None) or [])}
    for entry in index_for(program, index, src_file).nodes_of_kind("MethodCallExpr"):
        call = entry.node
        where = getattr(call, "source_file", "") or entry.source_file or src_file
        obj = getattr(call, "obj", None)
        if type(obj).__name__ == "VarRef" and getattr(obj, "name", None) == "FOREIGN":
            _check_foreign_arg_coercion(call, expr_types, foreigns, where, _hier, _opaque_names)
            continue
        _check_arg_coercion(
            call,
            expr_types,
            tables,
            where,
            getattr(program, "callee_index", None),
            _hier,
            next(
                (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"),
                None,
            ),
        )


def adopt_octet_literal_arguments(program) -> None:
    """Does:    stamps `binary` on an integer literal passed to a `binary` parameter
             (`append(0x3F)`, `append(0)`), so every later pass reads the adopted type.
    When:    the analyzer pipeline's `octet_literal_adoption` PREPARE pass
             (pipeline_definition), before `arg_coercion`; also tests/harness.py.
    Expects: program: the analyzed Program.
    Returns: nothing.
    Mutates: program.expr_types (TypeRef `binary`) and the resolved expression table
             (`prim("binary")`), for the argument and the literal under any sign;
             publishes `program` as the module's program under check.
    Fails:   does nothing with no CES engine, no symbol tables, or when typing never
             ran. Skips FOREIGN calls (the FFI arm adopts nothing), unresolved calls,
             and a literal that cannot adopt (out of range, or a non-zero DECIMAL
             spelling), which is left for `arg_coercion` to refuse.
    Errors:  never; it only stamps.

    Same resolution as `diagnose_arg_coercion`: both go through `_argument_slots`, so
    the two cannot disagree about which slot an argument lands in. The stamp is its own
    pass, so a pass that runs before the check sees the same type as every pass after it
    (`binary`, never `int64`).
    """
    if not ces._ces:
        return
    tables = getattr(program, "symbols", None)
    written = getattr(program, "expr_types", None)
    if tables is None or written is None:
        return
    expr_types = ensure_expression_types_resolved(program, None)
    _set_program(program)
    from compiler.common.resolved_type import prim
    from compiler.analyze.type_hierarchy import build_type_hierarchy
    from compiler.analyze.support import Resolution, _iter_method_calls

    hier = build_type_hierarchy(tables)
    owner_of = _calls_by_owner(program)
    callee_index = getattr(program, "callee_index", None)
    for call in _iter_method_calls(program):
        obj = getattr(call, "obj", None)
        if type(obj).__name__ == "VarRef" and getattr(obj, "name", None) == "FOREIGN":
            continue  # the FFI arm adopts nothing
        why, slots = _argument_slots(
            call, expr_types, callee_index, hier, owner_of.get(getattr(call, "nid", None))
        )
        if why is not Resolution.RESOLVED:
            continue
        for arg, dst, _src in slots:
            verdict, literal = _octet_literal_verdict(arg, dst)
            if verdict == "adopt":
                for node in {literal.nid, arg.nid}:
                    written[node] = TypeRef("binary")
                    expr_types[node] = prim("binary")


def _resolve_pinned(t, owner):
    """Does:    replaces a type-parameter name pinned by the owner's qualifier to one
             primitive with that primitive (`K IS binary` makes a `K[]` a `binary[]`).
    When:    _argument_slots, on each argument's own type, before it is judged.
    Expects: t: a resolved type, or None. owner: the caller's class, or None.
    Returns: `t` with its head replaced by the pinned primitive; `t` unchanged when it
             or the owner is None, its head is not the owner's type parameter, or the
             qualifier pins nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None or owner is None:
        return t
    nm = head_name(t)
    if not nm or nm not in (getattr(owner, "type_params", None) or []):
        return t
    pin = qualifier_pins_param_to_primitive(getattr(owner, "qualifier", None), nm)
    if not pin:
        return t
    from compiler.common.resolved_type import prim

    return with_head(t, prim(pin))


def _calls_by_owner(program) -> dict:
    """Does:    maps every method call in the program to the class whose body holds it.
    When:    adopt_octet_literal_arguments, so the argument slots know what the CALLER's
             type parameters mean.
    Expects: program: the Program.
    Returns: `{call_node.nid: owning ClassDecl}` over METHOD, INIT and CLEANUP bodies; a
             call in a CONVERSIONS operator body is not visited.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    KEYED ON `nid`, NOT `id()`. Every AST node carries a stable monotonic
    `nid` (ast_nodes.py) precisely so tables like this one do not key on a CPython object
    address: `id()` is only unique among LIVE objects, so a node that is
    garbage-collected can have its address reused by a later one and silently hand back
    the wrong owner. `test_nid_grep_zero.py` enforces the rule corpus-wide, and it caught
    this table.
    """
    out: dict = {}

    def walk(node, owner, seen):
        # The cycle guard keys on `nid` too. It could defensibly use `id()` —
        # every node is live for the duration of one walk — but then the file
        # would need a WHITELIST entry, and an exception is a thing future
        # readers must re-litigate. `nid` is exact here and needs no exception.
        """Does:    walks one node and its dataclass children, recording each method call's
                 owner.
        When:    _calls_by_owner, on each statement of each body; recursively on children.
        Expects: node: an AST node. owner: the enclosing ClassDecl. seen: the nids already
                 visited in this class.
        Returns: nothing.
        Mutates: `out` in the enclosing call (nid -> owner); `seen`.
        Fails:   returns at once for a node with no nid or one already seen.
        Errors:  never.
        """
        _seen_k = getattr(node, "nid", None)
        if _seen_k is None or _seen_k in seen:
            return
        seen.add(_seen_k)
        if type(node).__name__ == "MethodCallExpr":
            _k = getattr(node, "nid", None)
            if _k is not None:
                out[_k] = owner
        for f in getattr(node, "__dataclass_fields__", {}):
            v = getattr(node, f, None)
            if isinstance(v, list):
                for x in v:
                    if hasattr(x, "__dataclass_fields__"):
                        walk(x, owner, seen)
            elif hasattr(v, "__dataclass_fields__"):
                walk(v, owner, seen)

    for c in getattr(program, "classes", None) or []:
        seen: set = set()
        bodies = [m.body or [] for m in (getattr(c, "methods", None) or [])]
        for ii in ([c.init] if getattr(c, "init", None) else []) + list(
            getattr(c, "extra_inits", None) or []
        ):
            bodies.append(ii.body or [])
        bodies.append(getattr(c, "cleanup", None) or [])
        for b in bodies:
            for st in b:
                walk(st, c, seen)
    return out


def _check_arg_coercion(
    call,
    expr_types: dict,
    tables,
    source_file: str,
    callee_index=None,
    callee_hier=None,
    caller_owner=None,
) -> None:
    """Does:    checks each argument of a method call against its parameter's width and
             kind: the ARGUMENT arm of I.F/I.D.viii.
    When:    diagnose_arg_coercion, for every non-FOREIGN call.
    Expects: call: the MethodCallExpr. expr_types: the resolved expression table.
             tables: the symbol tables. source_file: the file reported in.
             callee_index: the universal callee index, or None. callee_hier: the type
             hierarchy, or None. caller_owner: the class holding the call, or None.
    Returns: nothing.
    Mutates: vouches CALL_ARGUMENTS_CONVERT on the call when no argument is refused.
    Fails:   does nothing with no CES engine, or when the callee does not resolve
             (NOT_FOUND / WRONG_ARITY / UNDECIDABLE belong to other arms). A
             `SUPER->m(args)` call goes to _check_super_arg_coercion, a call on an array
             to the NativeArray / NativeNdArray method, and a NO_MATCH to
             _check_octet_no_match.
    Errors:  a refused conversion (E10096, or an octet's E2139/E2145/E2147/E2149) for an
             argument that narrows or lands in the wrong kind; E2147 / E2136 for an
             integer literal that cannot be an octet. Each is fatal, so the build fails.

    `matchesAt(int32 at, ...)` called with an `int64` narrows silently: the emitted C++
    narrows implicitly at the call, so the analyzer said nothing and clang said nothing
    either, until a template instantiation forced the issue and clang reported it against
    emitted code the developer never wrote.

    This is the position that DOMINATES a width migration. `.length` is int64, and the
    idiom is to pass it, as a start, a count, a limit, into a method whose parameter is
    still int32. The declaration and assignment arms cannot see any of those sites. BOTH
    questions are asked, as at the FFI and CREATE positions: `_conversion_is_implicit`
    owns WIDTH, and `slot_kind_fits` the KIND, which before was covered only by E2021 for
    a LOCAL class with one arity-matching overload. An array receiver is judged too, so
    `fs->append(d)` cannot narrow a float64 into a float32[] with no diagnostic.
    """
    if not ces._ces:
        return
    from compiler.analyze.support import Resolution

    slot_info: dict = {}
    why, slots = _argument_slots(
        call, expr_types, callee_index, callee_hier, caller_owner, slot_info
    )
    from compiler.analyze.support import home_of

    owner = _receiver_owner(call, expr_types, home_of(callee_index))
    if (
        owner is None
        and type(getattr(call, "obj", None)).__name__ == "VarRef"
        and call.obj.name == "__super__"
    ):
        # `SUPER->m(args)`: the parent's `m`, as call resolution recorded it. Its
        # parameters are the slots, judged as any resolved call's are.
        _check_super_arg_coercion(call, expr_types, source_file, callee_hier)
        return
    if owner is None:
        # A call on an array is a call of NativeArray[T]'s / NativeNdArray[T]'s own
        # method, checked like any other with its `T` bound to the element. The array
        # receiver was skipped outright, so `fs->append(d)` narrowed a float64 into a float32[] with
        # no diagnostic.
        array_slots = _array_method_slots(call, expr_types, callee_index)
        for arg, dst, src in array_slots or []:
            from compiler.analyze.support import slot_kind_fits

            if _conversion_is_implicit(src, dst, arg, expr_types) and slot_kind_fits(
                src, dst, callee_hier, frozenset()
            ):
                continue
            from compiler.analyze.support import report_refused_conversion

            report_refused_conversion(
                src,
                dst,
                source_file or "",
                getattr(arg, "line", 0) or getattr(call, "line", 0) or 0,
                getattr(arg, "col", 0) or 0,
                at=arg,
            )
            return
        if array_slots is not None:  # resolved: `.data->clear()` has nothing to convert
            _vouch_arguments(call, array_slots, expr_types, callee_hier, frozenset())
        return  # (a resolution needs an owner; none here)
    if why is Resolution.NO_MATCH:
        _check_octet_no_match(
            call, expr_types, callee_index, owner, getattr(call, "method", ""), source_file
        )
        return
    if why is not Resolution.RESOLVED:
        return
    from compiler.analyze.support import _TYPE_PARAMS_KEY

    _tparams = frozenset((callee_index or {}).get(owner, {}).get(_TYPE_PARAMS_KEY) or ())
    if isinstance(owner, str) and owner in _parameter_names(caller_owner):
        # A receiver typed by the caller's own type parameter: its slots were bound
        # from the caller's qualifier atom, so they name the caller's parameters.
        _tparams = _tparams | frozenset(_parameter_names(caller_owner))
    if isinstance(owner, str) and owner in _parameter_names(caller_owner):
        # A receiver typed by the caller's own type parameter: its slots were bound
        # from the caller's qualifier atom, so they name the caller's parameters.
        _tparams = _tparams | frozenset(_parameter_names(caller_owner))
    refused = False
    for arg, dst, src in slots:
        if _octet_literal_argument(arg, dst, source_file, call):
            continue
        # BOTH questions, as at the FFI and CREATE positions.
        # `_conversion_is_implicit` owns WIDTH and its carve-outs; it answers
        # True for `String -> int32` because a cross-KIND landing is not a
        # narrowing. `slot_kind_fits` is that second question. Without it the
        # kind axis at a method argument was covered only by E2021, which fires
        # for a LOCAL class with a single arity-matching overload — so a
        # wrong-KIND argument to any kernel or dependency method went unreported.
        from compiler.analyze.support import slot_kind_fits

        if _conversion_is_implicit(src, dst, arg, expr_types) and slot_kind_fits(
            src, dst, callee_hier, _tparams
        ):
            continue
        # `at=arg` — the remedy wraps the ARGUMENT (`f(i AS int32)`), so the
        # span must hold the expression the fix replaces, not the whole call.
        from compiler.analyze.support import report_refused_conversion

        report_refused_conversion(
            src,
            dst,
            source_file or "",
            getattr(arg, "line", 0) or getattr(call, "line", 0) or 0,
            getattr(arg, "col", 0) or 0,
            at=arg,
        )
        refused = True
    if not refused:
        _vouch_arguments(
            call,
            slots,
            expr_types,
            callee_hier,
            _tparams,
            source_file,
            variadic_at=slot_info.get("variadic_at"),
        )


def _vouch_arguments(
    call, slots, expr_types, hier, type_params, source_file="", variadic_at: "int | None" = None
) -> None:
    """Does:    vouches CALL_ARGUMENTS_CONVERT on a call when EVERY argument has a judged
             slot and each one lands (the positive branch).
    When:    _check_arg_coercion (a resolved call, or an array method) and
             _check_super_arg_coercion, after no argument was refused.
    Expects: call: the MethodCallExpr. slots: (argument, parameter type, argument type)
             triples. expr_types: the resolved expression table. hier: the type
             hierarchy. type_params: the type parameters in scope. source_file:
             unused. variadic_at: where a variadic tail starts, or None.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   does nothing when the slots do not cover every argument before the
             variadic tail, a side is not proven, or a landing is not admitted.
    Errors:  never.

    A slot lands when it is an octet literal the language adopts, or the width question
    allows it and the admission rule ADMITS it (`slot_verdict`; `slot_kind_fits` would
    also pass what it declines to judge). A resolved call with no arguments has nothing
    to convert. The arguments in a variadic tail are boxed by design, whatever they are,
    so the slots before it are all such a call owes.
    """
    from compiler.analyze.acceptance.obligations import CALL_ARGUMENTS_CONVERT
    from compiler.analyze.acceptance.proof import is_proven, vouch
    from compiler.analyze.support import SlotVerdict, slot_verdict

    arguments = list(getattr(call, "args", None) or [])
    judged = len(arguments) if variadic_at is None else variadic_at
    if len(slots) != judged or len(arguments) < judged:
        return
    for arg, dst, src in slots:
        if not (is_proven(src) and is_proven(dst)):
            return
        if _is_octet_literal_landing(arg, dst):
            continue
        if not (
            _conversion_is_implicit(src, dst, arg, expr_types)
            and (
                slot_verdict(src, dst, hier, type_params, expr=arg) is SlotVerdict.ADMITTED
                or _conversion_admitted(src, dst, arg, expr_types)
            )
        ):
            return
    vouch(_program, call, CALL_ARGUMENTS_CONVERT, "arg_coercion")


def _check_super_arg_coercion(call, expr_types, source_file, hier) -> None:
    """Does:    checks each argument of `SUPER->m(args)` against the recorded parent
             method's parameters, since the receiver names no owner.
    When:    _check_arg_coercion, for a call on `__super__`.
    Expects: call: the MethodCallExpr. expr_types: the resolved expression table.
             source_file: the file reported in. hier: the type hierarchy.
    Returns: nothing.
    Mutates: vouches CALL_ARGUMENTS_CONVERT through _vouch_arguments when every argument
             lands.
    Fails:   does nothing when no resolution was recorded, the counts differ, a
             parameter is variadic, or a parameter or argument type does not resolve (a
             dependency parent's type not in this module's table is not judged).
    Errors:  a refused conversion (E10096, or an octet's code) at the first argument
             that does not fit; it is fatal, so the build fails.
    """
    from compiler.analyze.support import report_refused_conversion, slot_kind_fits

    record = (getattr(_program, "call_resolutions", None) or {}).get(call.nid)
    decl = record.decl if record is not None else None
    params = list(getattr(decl, "params", None) or [])
    args = list(getattr(call, "args", None) or [])
    if (
        decl is None
        or len(params) != len(args)
        or any(getattr(p, "variadic", False) for p in params)
    ):
        return
    slots = [
        (a, _declared(getattr(p, "type", None)), resolved_of(expr_types, a))
        for a, p in zip(args, params)
    ]
    for arg, dst, src in slots:
        if dst is None or src is None:
            return
        if not (
            _conversion_is_implicit(src, dst, arg, expr_types)
            and slot_kind_fits(src, dst, hier, frozenset())
        ):
            report_refused_conversion(
                src,
                dst,
                source_file or "",
                getattr(arg, "line", 0) or getattr(call, "line", 0) or 0,
                getattr(arg, "col", 0) or 0,
                at=arg,
            )
            return
    _vouch_arguments(call, slots, expr_types, hier, frozenset())


def _array_method_slots(call, expr_types, callee_index) -> "list | None":
    """Does:    builds the argument slots for a call on an array's own method: the one
             NativeArray / NativeNdArray method of that name and arity, its type
             parameter bound to the receiver's element.
    When:    _check_arg_coercion, for a call whose receiver owns no declared type.
    Expects: call: the MethodCallExpr. expr_types: the resolved expression table.
             callee_index: the universal callee index, or None.
    Returns: a list of (argument, parameter type, argument type); an empty list when the
             method takes no arguments. A `REFERENCE NativeArray[T] other` parameter
             takes the receiver's own type. None when the receiver is not an array,
             there is no index, or the method is missing or overloaded at that arity (no
             guess at which one was meant).
    Mutates: nothing.
    Fails:   skips a parameter that mentions the type parameter any other way (left to
             the instance's own lowering) and stops at a variadic one.
    Errors:  never.
    """
    from compiler.analyze.support import _TYPE_PARAMS_KEY
    from compiler.common.type_reading import element_of

    rt = resolved_of(expr_types, getattr(call, "obj", None))
    if rt is None or callee_index is None:
        return None
    if is_ndarray(rt):
        head = "NativeNdArray"
    elif is_dynamic_array(rt) or is_fixed_array(rt):
        head = "NativeArray"
    else:
        return None
    elem = element_of(rt)
    entry = callee_index.get((head, "ENVZN")) or callee_index.get(head) or {}
    args = list(getattr(call, "args", None) or [])
    decls = [
        d
        for d in (entry.get(getattr(call, "method", ""), []) or [])
        if len(getattr(d, "params", None) or []) == len(args)
    ]
    if elem is None or len(decls) != 1:
        return None
    decl = decls[0]
    tps = set(entry.get(_TYPE_PARAMS_KEY) or ()) | set(getattr(decl, "type_params", None) or ())
    out = []
    for arg, param in zip(args, decl.params):
        if getattr(param, "variadic", False):
            break
        pt = getattr(param, "type", None)
        if pt is None:
            continue
        if pt.name in tps and not (
            pt.is_array or pt.fixed_dims or pt.params or getattr(pt, "is_ndarray", False)
        ):
            dst = elem
        elif (
            pt.name == head
            and len(pt.params or []) == 1
            and pt.params[0].name in tps
            and not pt.params[0].params
        ):
            # `REFERENCE NativeArray[T] other` (appendRange, equals, copyTo): an array
            # of the receiver's own element — the receiver's type is the slot.
            dst = rt.args[0] if rt.kind is TypeKind.REFERENCE and rt.args else rt
        elif pt.name in tps or any(getattr(a, "name", None) in tps for a in (pt.params or [])):
            continue
        else:
            dst = _declared(pt)
        src = resolved_of(expr_types, arg)
        if dst is not None and src is not None:
            out.append((arg, dst, src))
    return out


def _receiver_owner(call, expr_types, home: str):
    """Does:    finds the declared type that owns the method a call names.
    When:    _check_arg_coercion, choosing between the owner, SUPER and array paths.
    Expects: call: the MethodCallExpr. expr_types: the resolved expression table. home: the
             module being compiled (support.home_of).
    Returns: the callee-index key (a name or `(name, module)`, or `FOREIGN`); None for an
             unreadable or array receiver.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.analyze.support import receiver_type_key, ARRAY_RECEIVER

    owner = receiver_type_key(call, expr_types, home)
    return None if owner is ARRAY_RECEIVER else owner


def _type_parameter_interface(call, parameter: str, caller_owner, index, name):
    """Does:    resolves a call on a `parameter`-typed receiver through the interface
             that T's qualifier answers with, as the call record resolved it
             (call_resolutions._type_parameter_callee).
    When:    _argument_slots, when a receiver typed by the caller's class type parameter
             left the resolution UNDECIDABLE.
    Expects: call: the MethodCallExpr. parameter: the type-parameter name.
             caller_owner: the caller's class. index: the callee index. name: the
             method name.
    Returns: `(owner key, signature, resolution, atom type arguments)`; the type
             arguments are the qualifier atom's, or `[parameter]` when no atom names
             the interface (a primitives-only alternative, or a value interface's own
             parameter, as in `Equatable[V]`'s `equals(REFERENCE V other)`). None when
             the record has no declaration or owner, or neither the bare nor the
             module-qualified key resolves to the recorded declaration.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    from compiler.analyze.support import Resolution, call_arg_types, resolve_callee
    from compiler.analyze.template_qualifier_diagnostics import _constraint_for

    record = (getattr(_program, "call_resolutions", None) or {}).get(getattr(call, "nid", None))
    owner_id = getattr(record, "declaring_owner", None)
    if getattr(record, "decl", None) is None or owner_id is None:
        return None
    for key in (owner_id.name, (owner_id.name, owner_id.module)):
        sig, why = resolve_callee(
            index, key, name, call_arg_types(call, {}), list(getattr(call, "args", None) or [])
        )
        if (
            why is Resolution.RESOLVED
            and sig is not None
            and getattr(sig, "decl", None) is getattr(record, "decl", None)
        ):
            break
    else:
        return None
    constraint = _constraint_for(getattr(caller_owner, "qualifier", None), parameter)
    atom = next(
        (
            a
            for c in (getattr(constraint, "alternatives", None) or [])
            for a in (getattr(c, "atoms", None) or [])
            if getattr(a, "name", None) == owner_id.name
        ),
        None,
    )
    if atom is None:
        # No atom names the interface: a primitives-only alternative answered
        # through it, and a value interface's own parameter is the receiver's type
        # (`Equatable[V]`'s `equals(REFERENCE V other)`).
        return key, sig, why, [parameter]
    return key, sig, why, list(getattr(atom, "type_args", None) or [])


def _argument_slots(
    call, expr_types: dict, callee_index, callee_hier, caller_owner, info: "dict | None" = None
):
    """Does:    resolves a call and lists each argument that lands in a judgeable
             parameter, with the parameter's type as the receiver (or the call) binds it
             and the argument's own type.
    When:    adopt_octet_literal_arguments and _check_arg_coercion, so the prepare and
             the check agree on every slot; also tests/test_type_param_scope.py.
    Expects: call: the MethodCallExpr. expr_types: the resolved expression table.
             callee_index: the universal callee index, or None. callee_hier: the type
             hierarchy (unused here). caller_owner: the class holding the call, or None.
             info: a dict to receive `variadic_at`, or None.
    Returns: `(resolution, [(arg, dst, src), ...])`. The slot list is empty unless the
             resolution is RESOLVED; the resolution is None for an unreadable or array
             receiver or a missing index.
    Mutates: info["variadic_at"], the index where a variadic tail starts.
    Fails:   skips (does not list) an argument past the parameter list, an unresolved
             parameter, a method type parameter it cannot bind (E2133's), a slot named
             in a parent interface's unsubstituted parameters, and an argument whose
             type does not resolve.
    Errors:  never.

    M2: the universal resolver replaces `_lookup_method_decl`, which matched by NAME ONLY
    and returned the first declaration, which is why this arm used to `return` on any
    overloaded callee (`ByteOrderCodec.toBytes(pi, ...)` measured against the
    `toBytes(int32, ...)` overload). `resolve_callee` discriminates on argument types.
    NOT_FOUND / WRONG_ARITY are owned by their own arms (E6065 / E7018); NO_MATCH and
    UNDECIDABLE are exactly the cases where guessing a signature would manufacture an
    error.

    A parameter typed by the CLASS's type parameter is judged against the receiver's
    binding of it (otherwise every generic slot would accept every width, and
    `Array[uint8]->append(int32 v)` would compile clean); one typed by the METHOD's own type
    parameter against the call's explicit type arguments. A VARIADIC
    parameter is not a conversion target: `("$1")->format(v)` boxes whatever it is
    given. A slot inherited from a PARENT interface (`Equatable OF T`, bound one hop
    above the owner) cannot be judged until per-hop substitution exists; and
    an argument typed by a caller's pinned type parameter is that primitive, or the byte
    substrate of StringKeyedDictionary / ProHash reads as E2145 against correct code.
    """
    from compiler.analyze.support import (
        Resolution,
        home_of,
        receiver_type_key,
        call_arg_types,
        resolve_callee,
        ARRAY_RECEIVER,
    )

    slots: list = []
    name = getattr(call, "method", "")
    # M2: the universal resolver replaces `_lookup_method_decl`, which matched by
    # NAME ONLY and returned the first declaration. That weakness is why this arm
    # used to `return` on any overloaded callee — checking an argument against
    # the wrong signature reports a conversion the developer never wrote
    # (`ByteOrderCodec.toBytes(pi, …)` measured against the `toBytes(int32, …)`
    # overload read as a narrowing while the float64 overload sat six entries
    # below). `resolve_callee` discriminates on argument types, so it returns the
    # signature this call ACTUALLY resolves to and the skip is no longer needed.
    owner = receiver_type_key(call, expr_types, home_of(callee_index))
    if owner is None or owner is ARRAY_RECEIVER:
        return None, slots  # receiver unreadable / no declared surface
    index = callee_index
    if index is None:
        return None, slots  # side-table absent (non-pipeline caller)
    sig, why = resolve_callee(
        index,
        owner,
        name,
        call_arg_types(call, expr_types),
        list(getattr(call, "args", None) or []),
    )
    # Only a RESOLVED callee yields a verdict here. NOT_FOUND / WRONG_ARITY are
    # owned by their own arms (E6065 / E7018); NO_MATCH and UNDECIDABLE are
    # exactly the cases where guessing a signature would manufacture an error.
    atom_args = None
    if (
        why is Resolution.UNDECIDABLE
        and isinstance(owner, str)
        and owner in _parameter_names(caller_owner)
    ):
        # (Only a parameter the caller's class binds: a METHOD's own `make[T]` has
        # its qualifier on the method, and its T is not in the class's scope.)
        # A receiver typed by a type parameter (`.key->equals(other)`): the call
        # record names the interface T's qualifier answers with, and the qualifier
        # atom binds that interface's own parameters — `Equatable[K]` makes its `T`
        # a K. Without the binding no argument could be judged against the slot.
        bound = _type_parameter_interface(call, owner, caller_owner, index, name)
        if bound is not None:
            owner, sig, why, atom_args = bound
    if why is not Resolution.RESOLVED or sig is None:
        return why, slots
    from compiler.analyze.support import _TYPE_PARAMS_KEY

    _tparams = frozenset((index or {}).get(owner, {}).get(_TYPE_PARAMS_KEY) or ())
    params = list(getattr(sig, "params", None) or [])
    if not params:
        return why, slots
    # A parameter typed by the CLASS's type parameter (`append(T value)`)
    # is judged against the RECEIVER's binding of it: on an `Array[binary]`,
    # `T` is `binary`, and an `int32` argument is the same refusal it would be
    # against a parameter written `binary`. Left a bare `T`, every generic slot
    # would accept every width, and `Array[uint8]->append(int32 v)` would compile
    # clean.
    from compiler.analyze.support import _TYPE_PARAMS_ORDER_KEY

    ordered_tparams = list((index or {}).get(owner, {}).get(_TYPE_PARAMS_ORDER_KEY) or ())
    receiver_type = resolved_of(expr_types, getattr(call, "obj", None))
    receiver_args = list(head_args(receiver_type) or [])
    if atom_args is not None:
        caller_names = tuple(sorted(_parameter_names(caller_owner)))
        from compiler.common.ast_nodes import TypeRef as _AtomRef

        receiver_args = [
            _declared(_AtomRef(t) if isinstance(t, str) else t, caller_names) for t in atom_args
        ]
    method_tparams = [
        t if isinstance(t, str) else getattr(t, "name", "")
        for t in (getattr(sig.decl, "type_params", None) or ())
    ]
    # The callee's declared parameters resolve in the CALLEE'S scope; the call's
    # explicit type arguments in the caller's.
    callee_scope = tuple(sorted(set(_tparams) | set(method_tparams)))
    caller_scope = tuple(sorted(_parameter_names(caller_owner)))
    call_type_args = [_declared(t, caller_scope) for t in (getattr(call, "type_args", None) or [])]
    for i, arg in enumerate(getattr(call, "args", None) or []):
        if i >= len(params):
            break  # arity error — owned elsewhere
        p = params[i]
        # A VARIADIC param is not a conversion target. `("$1")->format(v)` boxes
        # whatever it is given into the `opaque[]` tail — that IS the designed
        # behaviour, so comparing the argument's type against `opaque` reports a
        # conversion the developer never wrote. (Caught by test_format_linter,
        # which passes an int32 to `format`.)
        if getattr(p, "variadic", False):
            if info is not None:
                info["variadic_at"] = i  # where the boxed tail starts (a proof reads it)
            break
        dst = _declared(getattr(p, "type", None), callee_scope)
        if dst is None:
            continue
        dst = _bind_receiver_type_param(dst, ordered_tparams, receiver_args)
        # A parameter typed by the METHOD's own type parameter (`pick[A](A v)`)
        # is judged against the CALL's binding of it: at `p->pick[int32](8)`, `A`
        # is `int32`. Unbound, the slot would arrive as a bare name and be refused
        # as a conversion (E10096) — except where some OTHER declaration happened to
        # use the same name for one of its own parameters, which the guard below
        # reads as "inherited" and skips.
        if head_name(dst) in method_tparams:
            dst = _bind_method_type_param(dst, method_tparams, call_type_args)
            if dst is None:
                continue  # unbound (a shape, or no type arguments — E2133's)
        # AN UNBOUND FOREIGN TYPE PARAMETER CANNOT BE JUDGED.
        #
        # `_bind_receiver_type_param` substitutes the OWNER's parameters from the
        # receiver's arguments. A slot inherited from a PARENT interface is named
        # in the PARENT's parameters, which this binding never sees:
        #
        #   INTERFACE Dictionary[K,V,H] EXTENDS … Equatable OF Dictionary[K,V,H]
        #   INTERFACE Equatable OF T { METHOD equals(T other) … }
        #
        # `T` is bound to `Dictionary[K,V,H]` by DICTIONARY's EXTENDS clause — one
        # hop above the owner — so `dst` arrives here as a bare `T` that is not in
        # the owner's own parameter set. Comparing a real argument against it
        # reported `Dictionary -> T` as a refused conversion (E10096) on correct
        # kernel code, the moment Dictionary stopped re-declaring `equals`.
        #
        # Skipping is the honest answer, not a workaround: an unsubstituted
        # parameter states no requirement, so there is nothing to refuse. The
        # complete fix is per-hop substitution up the EXTENDS chain — the same
        # mapping `oop_diagnostics._iface_contract` already carries for
        # conformance — and this guard is what that would subsume.
        _dn = head_name(dst)
        # A slot bound from the CALLER's own qualifier atom (`Equatable[V]` at a
        # call on a V receiver) names the caller's parameter, which its scope
        # judges — not an unbound parameter of some interface above the owner.
        _caller_bound = atom_args is not None and _dn in _parameter_names(caller_owner)
        if (
            _dn
            and _dn not in _tparams
            and not _caller_bound
            and _dn in _inherited_iface_tparam_names(owner, index)
        ):
            continue
        src = resolved_of(expr_types, arg)
        # An argument typed by one of the CALLER's type parameters, where that
        # parameter's qualifier pins it to a single concrete primitive, IS that
        # primitive — `K IS binary` means a `K[]` is a `binary[]`. Resolve before
        # judging, or the byte substrate in StringKeyedDictionary / ProHash reads
        # as "a number is not an octet" (E2145) against correct code.
        src = _resolve_pinned(src, caller_owner)
        if src is None:
            continue
        slots.append((arg, dst, src))
    return why, slots


def _octet_literal_verdict(arg, dst):
    """Does:    decides what an INTEGER LITERAL argument meeting an OCTET parameter
             amounts to.
    When:    adopt_octet_literal_arguments (to stamp an adoption), and through
             _is_octet_literal_landing and _octet_literal_argument (to vouch or refuse).
    Expects: arg: the argument. dst: the parameter's resolved type.
    Returns: `(verdict, literal)`: verdict "adopt" (the literal fits and takes
             `binary`), 2147 (outside 0x00..0xFF) or 2136 (a non-zero DECIMAL
             spelling); `literal` is the literal node under any unary sign. `(None,
             None)` when this is not that position: a non-octet or array parameter, a
             non-literal argument, or no CES engine.
    Mutates: nothing; pure.
    Fails:   never.
    Errors:  never.

    An argument is the one literal position the typer cannot see a slot for (the callee
    is resolved after typing), so `bytes->append(63)` reaches this as an int64 literal
    against a `binary` (or a `T` bound to one). The rules are the octet pass's, applied
    at the one position it cannot reach.
    """
    dprim = primitives.get(primitives.canonical(head_name(dst) or "") or "")
    if dprim is None or dprim.kind != "binary" or is_dynamic_array(dst):
        return None, None
    if ces._ces is None:
        return None, None
    node = arg
    negated = False
    if isinstance(node, UnaryExpr) and node.op in ("-", "+"):
        negated = node.op == "-"
        node = node.expr
    if not isinstance(node, INTEGER_LITERALS):
        return None, None
    value = -node.value if negated else node.value
    if not 0 <= value <= 0xFF:
        return 2147, node
    if isinstance(node, IntLit) and value != 0:  # written in DECIMAL
        return 2136, node
    return "adopt", node


def _is_octet_literal_landing(arg, dst) -> bool:
    """Does:    tests whether an octet parameter ADOPTS an integer literal argument, the
             positive half of _octet_literal_verdict.
    When:    _vouch_arguments, counting the argument as landed.
    Expects: arg: the argument. dst: the parameter's resolved type.
    Returns: True for an "adopt" verdict.
    Mutates: nothing.
    Fails:   never.
    Errors:  never; a refusal is _octet_literal_argument's to report.
    """
    verdict, _literal = _octet_literal_verdict(arg, dst)
    return verdict == "adopt"


def _octet_literal_argument(arg, dst, source_file: str, call) -> bool:
    """Does:    takes the position for an integer literal meeting an octet parameter:
             refuses it, or accepts the adoption the `octet_literal_adoption` prepare
             stamped.
    When:    _check_arg_coercion, on each slot before the width and kind checks.
    Expects: arg: the argument. dst: the parameter's resolved type. source_file: the
             file reported in. call: the call, for a fallback line.
    Returns: True when the literal took the position, so the checks that follow have
             nothing to say about it; False when this is not that position or no CES
             engine is active.
    Mutates: nothing.
    Fails:   never.
    Errors:  E2147 for a literal outside 0x00..0xFF, E2136 for a non-zero DECIMAL
             spelling; each is fatal, so the build fails.
    """
    verdict, _literal = _octet_literal_verdict(arg, dst)
    engine = ces._ces
    if verdict is None or engine is None:
        return False
    line = getattr(arg, "line", 0) or getattr(call, "line", 0) or 0
    col = getattr(arg, "col", 0) or 0
    if verdict == 2147:
        engine.report_fatal(2147, source_file or "", line, col, at=arg)
    elif verdict == 2136:
        engine.report_fatal(2136, source_file or "", line, col, at=arg)
    return True


def _inherited_iface_tparam_names(owner, index) -> frozenset:
    """Does:    collects the type-parameter names that the callee index records for every
             owner other than `owner`, meant as the names declared above it in its
             EXTENDS chain, which _bind_receiver_type_param cannot bind.
    When:    _argument_slots, declining to judge a slot stated in a vocabulary it has
             not substituted.
    Expects: owner: the callee-index key of the call's owner. index: the callee index,
             or None.
    Returns: the names as a frozenset; empty for no index.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Deliberately NAME-based and deliberately small: it exists only to recognise "this slot
    is stated in a vocabulary we have not substituted", so the conversion check declines
    to judge rather than refusing a correct call. It does not walk the EXTENDS chain: it
    unions every other owner's type parameters.
    """
    from compiler.analyze.support import _TYPE_PARAMS_KEY

    out: set = set()
    for _name, _ent in (index or {}).items():
        if _name == owner or not isinstance(_ent, dict):
            continue
        out |= set((_ent or {}).get(_TYPE_PARAMS_KEY) or ())
    return frozenset(out)


def _bind_method_type_param(dst, method_tparams: list, call_type_args: list):
    """Does:    binds a generic METHOD's type parameter in a slot to the call's explicit
             type argument: `A` at `pick[int32](8)` is `int32`, the mirror of
             _bind_receiver_type_param.
    When:    _argument_slots, for a parameter whose head is one of the method's type
             parameters; also tests/test_type_param_scope.py.
    Expects: dst: the slot type, its head in `method_tparams`. method_tparams: the
             method's type-parameter names, in order. call_type_args: the call's
             resolved type arguments, in order.
    Returns: the type argument at the parameter's position; None when the slot is a
             shape built on the parameter (`A[]`, `Pair[A]`), or the call's type-argument
             count is not the declaration's, which is E2133's to report.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  ValueError when `dst`'s head is not in method_tparams; the caller rules this
             out.

    The parameters bind positionally from the call's explicit type arguments; they are
    never inferred (I.K.ix(f)).
    """
    name = head_name(dst)
    if len(call_type_args) != len(method_tparams) or not is_bare(dst):
        return None
    return call_type_args[method_tparams.index(name)]


def _bind_receiver_type_param(dst, ordered_tparams: list, receiver_args: list):
    """Does:    binds a class type parameter in a slot to the receiver's type argument:
             `T` on an `Array[binary]` receiver is `binary`.
    When:    _argument_slots, on each parameter's declared type.
    Expects: dst: the slot type. ordered_tparams: the owner's type-parameter names, in
             order. receiver_args: the receiver's type arguments, in order.
    Returns: the bound type for a BARE parameter name when the argument counts match and
             the bound type has a head; otherwise `dst` unchanged, so `T[]`, `Pair[T]`
             and the rest keep their shape and stay out of scope.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Positional, which is how a class's type parameters bind.
    """
    name = head_name(dst)
    if name in ordered_tparams and len(receiver_args) == len(ordered_tparams) and is_bare(dst):
        bound = receiver_args[ordered_tparams.index(name)]
        return bound if head_name(bound) else dst
    return dst


def _check_octet_no_match(
    call, expr_types: dict, index, owner: str, name: str, source_file: str
) -> None:
    """Does:    names one shape of NO_MATCH (several overloads, none accepting these
             argument types) that otherwise stays silent: an integer or char argument
             where an overload wants an OCTET, or an octet where one wants a number.
    When:    _check_arg_coercion, when the callee resolution is NO_MATCH.
    Expects: call: the MethodCallExpr. expr_types: the resolved expression table. index:
             the callee index. owner: the receiver's callee-index key. name: the method
             name. source_file: the file reported in.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no same-arity overload exists. Skips an argument when a
             candidate's parameter type does not resolve, when the argument is not a
             scalar primitive or folds to a constant (a literal's fit is E2136 /
             E2147's), or when some overload admits it.
    Errors:  a refused conversion at the first such argument: E2145 (a number is not an
             octet) or E2139 (an octet is not a number); it is fatal, so the build fails.

    That is `DynamicByteBuffer.append(uint8 v)`, at fifteen kernel sites, and no width
    rule will ever explain it better than I.D.i's own sentence. In general NO_MATCH stays
    silent: check (c) of the call-site checker, pending the assignability rule. The code
    fires when ANY same-arity overload wants the other kind and none admits the argument,
    not only when every overload does.
    """
    args = list(getattr(call, "args", None) or [])
    bucket = (index or {}).get(owner) or {}
    candidates = [
        c for c in (bucket.get(name) or []) if len(getattr(c, "params", None) or []) == len(args)
    ]
    if not candidates:
        return
    from compiler.analyze.support import report_refused_conversion

    def _scalar_prim(t):
        """Does:    reads the primitive behind a scalar type.
        When:    _check_octet_no_match, classifying the argument and each overload's slot.
        Expects: t: a resolved type, or None.
        Returns: the Primitive for a non-array type that names one; None for None, an array,
                 or a non-primitive.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if t is None or is_dynamic_array(t) or is_fixed_array(t):
            return None
        return primitives.get(primitives.canonical(head_name(t) or "") or "")

    from compiler.analyze.support import _TYPE_PARAMS_KEY

    scope = set(bucket.get(_TYPE_PARAMS_KEY) or ())
    for candidate in candidates:
        scope |= _parameter_names(candidate)
    scope_names = tuple(sorted(scope))
    for i, arg in enumerate(args):
        wanted = [_declared(getattr(c.params[i], "type", None), scope_names) for c in candidates]
        if any(w is None for w in wanted):
            continue
        src = resolved_of(expr_types, arg)
        src_prim = _scalar_prim(src)
        if src_prim is None or _fold_const(arg) is not None:
            continue  # a literal adopts a slot; its fit is 2136/2147's
        src_name = primitives.canonical(head_name(src) or "") or head_name(src) or ""
        admitted = any(
            head_name(w) == head_name(src)
            or primitives.assignment_admits(
                src_name, primitives.canonical(head_name(w) or "") or ""
            )
            for w in wanted
        )
        if admitted:
            continue  # some overload takes it — not this position's fault
        octet_slots = [
            w for w in wanted if (p := _scalar_prim(w)) is not None and p.kind == "binary"
        ]
        number_slots = [
            w
            for w in wanted
            if (p := _scalar_prim(w)) is not None
            and p.kind in ("signed_int", "unsigned_int", "float", "char")
        ]
        if (
            src_prim.kind != "binary"
            and octet_slots
            and src_prim.kind in ("signed_int", "unsigned_int", "char")
        ):
            report_refused_conversion(
                src,
                octet_slots[0],
                source_file or "",
                getattr(arg, "line", 0) or getattr(call, "line", 0) or 0,
                getattr(arg, "col", 0) or 0,
                at=arg,
            )
            return
        if src_prim.kind == "binary" and number_slots:
            report_refused_conversion(
                src,
                number_slots[0],
                source_file or "",
                getattr(arg, "line", 0) or getattr(call, "line", 0) or 0,
                getattr(arg, "col", 0) or 0,
                at=arg,
            )
            return


def _check_return_coercion(
    stmt, expr_types: dict, ret_type, source_file: str, declaring_target: str | None = None
) -> None:
    """Does:    checks a RETURN's value against the declared return type by width and kind:
             the RETURN arm of I.F/I.D.viii.
    When:    _walk_stmt, at a single-value RETURN of a method whose return is not pipe, multi
             or REFERENCE, outside a lambda.
    Expects: stmt: the ReturnStmt. expr_types: the resolved expression-type table.
             ret_type: the declared return type, resolved, or None. source_file: the file
             reported against. declaring_target: inside a conversion operator, the type it
             declares it RETURNS; else None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no diagnostic engine is installed, when ret_type is None,
             when the RETURN has no value or its type is unresolved, or when the conversion
             is implicit (_conversion_is_implicit).
    Errors:  E2182 at the EMPTY of `RETURN (EMPTY)` into a class or interface slot; E10096
             (or the octet's E2139 / E2145 / E2147 / E2149) through
             report_refused_conversion, at the returned expression. Each fatal, so the build
             fails.

    E2017 already checks a RETURN against the declared return type, but by type NAME: it
    accepts any numeric where a numeric is declared, so `RETURNS int32` with an int64
    expression passes. Width is exactly what it does not look at.
    """
    if not ces._ces or ret_type is None:
        return
    expr = getattr(stmt, "expr", None) or getattr(stmt, "value", None)
    if expr is None:
        return
    if type(expr).__name__ in ("EmptyLit", "NoneLit") and getattr(ret_type, "kind", None) in (
        TypeKind.CLASS,
        TypeKind.INTERFACE,
    ):
        # RETURN names a value; an absent class result is a declared local holding
        # EMPTY, returned by that name.
        ces._ces.report_fatal(
            2182,
            source_file or "",
            getattr(expr, "line", 0) or getattr(stmt, "line", 0) or 0,
            getattr(expr, "col", 0) or 0,
            at=expr,
            detail=f"declare `{head_name(ret_type)} result := EMPTY` and `RETURN (result)`",
        )
        return
    src = resolved_of(expr_types, expr)
    if src is None:
        return
    if _conversion_is_implicit(src, ret_type, expr, expr_types, declaring_target):
        return
    from compiler.analyze.support import report_refused_conversion

    report_refused_conversion(
        src,
        ret_type,
        source_file or "",
        getattr(expr, "line", 0) or getattr(stmt, "line", 0) or 0,
        getattr(expr, "col", 0) or 0,
        at=expr,
    )


def _crossing_shape_of(expr, expr_types: dict) -> CrossingShape:
    """Does:    builds the `coercion.CrossingShape` the analyzer can see for one VALUE
             expression: the AST-side twin of what build_ir's coercion pass reads off an
             `IrExpr` later.
    When:    _conversion_is_implicit, _conversion_admitted, _check_numeric_coercion and
             _check_array_lit_elements, before asking `coercion.coercion_kind`.
    Expects: expr: the value expression. expr_types: the resolved expression-type table.
    Returns: a CrossingShape. For a BinaryExpr: the operator, how many operands are octets
             or chars and which side, the char width, the lone partner's kind, the
             mixed-sign facts for `+ - *` on one signed and one unsigned integer, and
             whether a BAND / BOR / BXOR masks an integer by a bit literal. For any
             expression: its folded constant, whether it is an integer literal (a leading
             minus peeled) or a bit-pattern literal, and its value's upper-bound bits.
    Mutates: nothing.
    Fails:   never; an operand whose type is not a primitive contributes nothing.
    Errors:  never.

    It reproduces, without changing, the syntactic tests `_octet_offset_into_octet`,
    `_literal_mask_into_integer` and `_narrowing_is_provably_safe` used to run directly
    against `expr`; `compiler/common/coercion.py` says what `coercion_kind` does with each
    field. The mask shape checks only that the literal IS a bit literal, not that it fits
    an octet: the typer's `_bitwise_type` already decided the expression reads as `binary`.
    """
    op = None
    octet_operands = 0
    octet_on_left = False
    char_operands = 0
    char_on_left = False
    char_width = None
    partner_kind = None
    masked_by_literal_fitting_octet = False
    mixed_sign_operands = False
    mixed_sign_max_width = None
    if isinstance(expr, BinaryExpr):
        op = expr.op
        left_t = resolved_of(expr_types, expr.left)
        right_t = resolved_of(expr_types, expr.right)
        left_prim = primitives.get(primitives.canonical(head_name(left_t) or "") or "")
        right_prim = primitives.get(primitives.canonical(head_name(right_t) or "") or "")
        left_is_octet = left_prim is not None and left_prim.kind == "binary"
        right_is_octet = right_prim is not None and right_prim.kind == "binary"
        octet_operands = int(left_is_octet) + int(right_is_octet)
        octet_on_left = left_is_octet
        if octet_operands == 1:
            partner_prim = right_prim if left_is_octet else left_prim
            partner_kind = partner_prim.kind if partner_prim is not None else None
        # I.D.i(b.ii)'s char offset — the same three facts on the char axis.
        left_is_char = left_prim is not None and left_prim.kind == "char"
        right_is_char = right_prim is not None and right_prim.kind == "char"
        char_operands = int(left_is_char) + int(right_is_char)
        char_on_left = left_is_char
        if char_operands >= 1:
            _cp = left_prim if left_is_char else right_prim
            char_width = _cp.bit_width if _cp is not None else None
        if char_operands == 1:
            partner_prim = right_prim if left_is_char else left_prim
            partner_kind = partner_prim.kind if partner_prim is not None else None
        # I.D.i(b.i)'s exempted mask shape — `<int> BAND/BOR/BXOR <bit
        # literal>` (either operand order) stays a number, never a crossing.
        # Mirrors the (now-retired) `_literal_mask_into_integer` exactly,
        # magnitude of the literal included: it does not check the literal
        # actually FITS an octet, only that it IS one syntactically — the
        # typer's `_bitwise_type` is what decided the expression reads as
        # `binary` in the first place, and this shape trusts that verdict.
        # MIXED-SIGN `+ - *`. Read off the
        # same two operand primitives the octet/char arms above already
        # resolved, so no extra walk: exactly one signed and one unsigned
        # INTEGER (an octet or a code point is neither — their crossings are
        # I.D.i(b.i)/(c.ii)'s question, settled and different).
        if op in ("+", "-", "*") and left_prim is not None and right_prim is not None:
            _ints = ("signed_int", "unsigned_int")
            if (
                left_prim.kind in _ints
                and right_prim.kind in _ints
                and left_prim.kind != right_prim.kind
                and left_prim.bit_width is not None
                and right_prim.bit_width is not None
            ):
                mixed_sign_operands = True
                mixed_sign_max_width = max(left_prim.bit_width, right_prim.bit_width)
        if op in ("BAND", "BOR", "BXOR"):
            left, right = expr.left, expr.right
            lit, other = (left, right) if _is_bit_literal(left) else (right, left)
            if _is_bit_literal(lit) and not _is_bit_literal(other):
                other_t = resolved_of(expr_types, other)
                other_prim = primitives.get(primitives.canonical(head_name(other_t) or "") or "")
                if other_prim is not None and other_prim.kind in ("signed_int", "unsigned_int"):
                    masked_by_literal_fitting_octet = True
    node = expr
    if isinstance(node, UnaryExpr) and node.op == "-":
        node = node.expr
    is_literal = isinstance(node, INTEGER_LITERALS)
    literal_is_bit_pattern = isinstance(node, BinaryLit)
    return CrossingShape(
        op=op,
        octet_operands=octet_operands,
        octet_on_left=octet_on_left,
        char_operands=char_operands,
        char_on_left=char_on_left,
        char_width=char_width,
        partner_kind=partner_kind,
        folded_const=_fold_const(expr),
        is_literal=is_literal,
        literal_is_bit_pattern=literal_is_bit_pattern,
        value_bits=_value_upper_bound_bits(expr, expr_types),
        masked_by_literal_fitting_octet=masked_by_literal_fitting_octet,
        mixed_sign_operands=mixed_sign_operands,
        mixed_sign_max_width=mixed_sign_max_width,
    )


def _conversion_is_implicit(
    src, dst, expr, expr_types: dict, declaring_target: str | None = None
) -> bool:
    """Does:    tests whether `src` -> `dst` needs NO explicit conversion: THE single answer
             for every position (declaration, assignment, argument and RETURN).
    When:    _check_assign_coercion, _check_return_coercion, _check_arg_coercion,
             _check_foreign_arg_coercion, _vouch_arguments, _first_unfit_argument and
             _all_arguments_admitted.
    Expects: src, dst: RESOLVED types. expr: the value
             expression, read for its crossing shape. expr_types: the resolved
             expression-type table. declaring_target: inside a conversion operator, the
             type it declares it RETURNS; else None.
    Returns: True when either side is an array or N-D array (not a scalar conversion
             question), when either name is not a primitive, or when `coercion_kind`
             names a clause that admits the crossing (DEFER_UPSTREAM included). False for
             an enum into a primitive slot (its integer is read with `.value`,
             I.K.viii(a)) and for a crossing no clause admits.
    Mutates: nothing.
    Fails:   never; an unresolvable name answers True, which proves nothing.
    Errors:  never.

    One function for the declaration, argument and return arms: three copies of a
    conversion rule is how the same question comes to have three answers, and the widths
    only matter because they must agree everywhere. It holds only the array/N-D and
    name-resolution early-exits (genuinely AST-shaped questions this
    function alone can see) plus a `CrossingShape` build; `compiler.common.coercion.
    coercion_kind` is THE rule, shared with build_ir's coercion pass, and names WHICH
    clause admitted the crossing instead of collapsing that to a bool. DEFAULT-DENY
    (I.F / I.D.viii): identical, or admitted by some clause of `coercion_kind`; everything
    else is a conversion the developer must state.
    """
    for t in (dst, src):
        if is_dynamic_array(t) or is_fixed_array(t) or is_ndarray(t):
            return True  # arrays / N-D are not a scalar conversion question
    from compiler.common.resolved_type import TypeKind

    if (
        getattr(src, "kind", None) is TypeKind.ENUM
        and primitives.get(primitives.canonical(head_name(dst) or "") or "") is not None
    ):
        # An enum into a primitive slot is never implicit: its integer is read
        # with `.value` (I.K.viii(a)).
        return False
    dname = primitives.canonical(head_name(dst) or "")
    sname = primitives.canonical(head_name(src) or "")
    if not dname or not sname:
        return True
    shape = _crossing_shape_of(expr, expr_types)
    return (
        coercion.coercion_kind(sname, dname, shape, declaring_target=declaring_target) is not None
    )


def _conversion_admitted(
    src, dst, expr, expr_types: dict, declaring_target: str | None = None
) -> bool:
    """Does:    tests the positive half of `_conversion_is_implicit`: two scalar primitives,
             and a clause of `coercion_kind` that names how the crossing is admitted.
    When:    _check_assign_coercion, _check_foreign_arg_coercion and _vouch_arguments,
             deciding whether to vouch a conversion claim.
    Expects: src, dst: resolved types. expr: the value expression. expr_types: the
             resolved expression-type table. declaring_target: inside a conversion
             operator, the type it declares it RETURNS; else None.
    Returns: True only when both sides are primitives and `coercion_kind` admits the
             crossing with a kind other than DEFER_UPSTREAM. False for an array or N-D
             array on either side, a name that is no primitive, and a refused crossing.
    Mutates: nothing.
    Fails:   never; what `_conversion_is_implicit` waves through as "not this rule's
             question" answers False here, since it proves nothing.
    Errors:  never.
    """
    for t in (dst, src):
        if is_dynamic_array(t) or is_fixed_array(t) or is_ndarray(t):
            return False
    dname = primitives.canonical(head_name(dst) or "")
    sname = primitives.canonical(head_name(src) or "")
    if not dname or not sname or primitives.get(dname) is None or primitives.get(sname) is None:
        return False
    k = coercion.coercion_kind(
        sname, dname, _crossing_shape_of(expr, expr_types), declaring_target=declaring_target
    )
    return k is not None and k is not CoerceKind.DEFER_UPSTREAM


# ── W10097 — provable arithmetic overflow ────────────────────────────────────
# The compile-time half of the overflow-PANIC contract (I.F.ii(a.iii)). The
# runtime check is sound but late: `int8 a = 100  int8 c = a + a` PANICs, and it
# PANICs on a value the compiler could have computed. This reports it instead.
#
# THE ENTIRE DESIGN IS THE REFINEMENT TEST. Comparing an interval against the
# target's range naively warns on EVERYTHING: any `int32 + int32` spans
# [-2^32, 2^32-2], which exceeds int32, so every addition in the repo would fire.
# The signal is not "could this exceed the type" — it is "did the analyzer LEARN
# something that makes it exceed the type". So the interval is computed twice,
# with and without an environment of known-constant locals, and a report needs
# the two to DIFFER. An unknown parameter refines nothing and stays silent; a
# local holding a literal refines everything and speaks.
#
# Fail-quiet by construction: `int_range` widens anything it does not understand
# to TOP, which makes the refined and unrefined intervals equal, which suppresses
# the report. An over-warning costs an annotation; silence costs the status quo.


def _stmt_children(stmt):
    """Does:    yields every statement nested under `stmt`, found STRUCTURALLY by walking its
             dataclass fields.
    When:    _constant_locals.walk, finding every assignment in a body for W10097.
    Expects: stmt: an AST node.
    Returns: a generator of nested nodes: each dataclass whose type name ends in `Stmt` or
             that has a `params` attribute (a lambda), reached through lists, tuples and
             non-statement dataclasses (IfClause, MatchArm, expressions). It does not
             descend into a yielded node.
    Mutates: nothing.
    Fails:   yields nothing when `stmt` is not a dataclass.
    Errors:  never.

    An allowlist of attribute names was wrong here and the kernel proved it on the first
    run: `IfStmt` holds its THEN body in `if_clause.body` and its ELIF bodies in
    `elif_clauses[].body`, neither of which an allowlist of ("body", "then_body", ...)
    reaches. A reassignment inside an `IF` was therefore invisible, the variable stayed
    "constant", and W10097 fired on five sites that were fine. Walking the dataclass
    fields cannot miss a carrier the way a hand-written list can.
    """
    import dataclasses as _dc

    if not _dc.is_dataclass(stmt):
        return

    def _from(v):
        """Does:    yields the statements inside one field value.
        When:    _stmt_children, for each field of the statement, and recursively for itself.
        Expects: v: a field value: a list or tuple, a dataclass, or anything else.
        Returns: a generator: each item of a list or tuple, walked; a dataclass that is a
                 statement (type name ending `Stmt`) or has `params`, as itself; any other
                 dataclass, walked field by field. Nothing for any other value.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if isinstance(v, (list, tuple)):
            for x in v:
                yield from _from(x)
        elif _dc.is_dataclass(v):
            # A statement is yielded; a CLAUSE (IfClause, MatchArm, …) is not a
            # statement itself, so descend into it for the statements it holds.
            if type(v).__name__.endswith("Stmt") or hasattr(v, "params"):
                yield v
            else:
                for f in _dc.fields(v):
                    yield from _from(getattr(v, f.name, None))

    for f in _dc.fields(stmt):
        yield from _from(getattr(stmt, f.name, None))


def _constant_locals(owner) -> dict:
    """Does:    maps each local given a compile-time integer constant and never written again
             in the body to that constant: W10097's environment.
    When:    _check_arith_overflow, once it knows the statement is arithmetic into an
             integer slot.
    Expects: owner: the method or INIT whose `body` is walked.
    Returns: a dict, name -> int: each VarDecl whose initializer folds to an int (a char
             literal read as its code point), minus every name that is an assignment
             target, an `extra_names` entry or a `first_name` anywhere in the body. Empty
             when there is none.
    Mutates: nothing.
    Fails:   never; an initializer that does not fold is not recorded.
    Errors:  never.

    Single-assignment only, and conservatively so: a name that appears as ANY assignment
    target anywhere in the body is dropped, with no flow-sensitivity, so a value that is
    true only on some paths cannot leak in. That is the whole environment: no fields, no
    parameters, no call results.

    NOT memoised. `MethodDecl` carries no `nid`, and keying a cache on `id()` is exactly
    what `test_nid_grep_zero` forbids: node identity is `nid` or it is nothing. Recomputing
    is affordable because the only caller reaches this AFTER establishing that the
    statement is arithmetic into an integer slot, which is a small minority of statements.
    """
    consts: dict = {}
    written: set = set()

    def walk(stmts):
        """Does:    records the constant declarations and the written names of a list of
                 statements and of every statement nested under them.
        When:    _constant_locals, on the owner's body, and recursively for itself through
                 _stmt_children.
        Expects: stmts: a list of statements, or None.
        Returns: nothing.
        Mutates: the enclosing call's `consts` (name -> folded int, a later declaration of the
                 same name overwriting an earlier) and `written` (every assigned name).
        Fails:   never.
        Errors:  never.
        """
        for st in stmts or ():
            if isinstance(st, VarDecl) and getattr(st, "init", None) is not None:
                v = (
                    int_range.const_int(st.init)
                    if isinstance(st.init, CharLit)
                    else _fold_const(st.init)
                )
                if isinstance(v, int) and not isinstance(v, bool):
                    consts[st.name] = v
            nm = getattr(st, "name", None)
            if isinstance(st, AssignStmt) and nm:
                written.add(nm)
            for extra in getattr(st, "extra_names", None) or ():
                written.add(extra)
            if getattr(st, "first_name", None):
                written.add(st.first_name)
            walk(list(_stmt_children(st)))

    walk(getattr(owner, "body", None) or [])
    return {n: v for n, v in consts.items() if n not in written}


def _check_arith_overflow(expr, target_type, owner, expr_types, source_file) -> None:
    """Does:    warns when an arithmetic right-hand side provably leaves its slot's range,
             given what the body's constant locals pin down.
    When:    _walk_stmt, at a VarDecl with an initializer and at an AssignStmt (the slot
             type read from the assignment-target table).
    Expects: expr: the right-hand side. target_type: the slot's declared type (read by
             `.name`), or None. owner: the enclosing method or INIT, or None. expr_types:
             the resolved expression-type table. source_file: the file reported against.
    Returns: nothing.
    Mutates: nothing.
    Fails:   silent when no diagnostic engine is installed or any argument is None, when
             the expression is not a `+ - * ^` BinaryExpr, when the slot is not an
             integer, octet or char (8/16/32-bit) primitive, when the body has no
             constant locals, when the interval prover raises, when the constants refine
             nothing, and when the refined interval is not wholly outside the slot.
    Errors:  W10097, a warning, at the expression.

    The compile-time half of the overflow-PANIC contract (I.F.ii(a.iii)). A char slot's
    range is its CODE-UNIT range (0xFF, 0xFFFF, 0x10FFFF), not its storage width: without
    that arm the walk that warns on `binary d = top + one` said nothing about
    `char over = nearMax + one`. PROVABLE means every value the expression can take leaves
    the slot. A PARTIAL excursion does not fire: on a char offset it would warn "provable
    overflow" on `char back = digit - seven` with `digit` unknown.
    """
    if ces._ces is None or owner is None or expr is None or target_type is None:
        return
    if not isinstance(expr, BinaryExpr) or expr.op not in ("+", "-", "*", "^"):
        return
    tp = primitives.get(
        primitives.canonical(getattr(target_type, "name", "") or "")
        or (getattr(target_type, "name", "") or "")
    )
    if tp is None or tp.kind not in ("signed_int", "unsigned_int", "binary", "char"):
        return
    if tp.kind == "char":
        # A code point's range is its CODE-UNIT range, not its storage width:
        # a char32 is 32 bits wide and stops at U+10FFFF. `primitives.int_range`
        # answers the width question, which for a char is the wrong one — so the
        # ceilings are named here, the same three I.D.i(b.ii) names.
        # (Without this arm the same walk that warns on `binary d = top + one`
        # would say nothing about `char over = nearMax + one`.)
        if tp.bit_width not in (8, 16, 32):
            return
        lo, hi = 0, {8: 0xFF, 16: 0xFFFF, 32: 0x10FFFF}[tp.bit_width]
    else:
        rlo, rhi = primitives.int_range(tp)
        if rlo is None or rhi is None:
            return
        lo, hi = rlo, rhi
    consts = _constant_locals(owner)
    if not consts:
        return
    env = {n: int_range.Range(v, v) for n, v in consts.items()}
    try:
        refined = int_range.range_of(expr, expr_types, env)
        base = int_range.range_of(expr, expr_types, {})
    except Exception:  # noqa: BLE001 — a prover never fails a build
        return
    # Nothing was learned -> the interval is just "both operands, full width",
    # which exceeds the target for every same-width operation. Silence.
    if refined.lo == base.lo and refined.hi == base.hi:
        return
    # PROVABLE means every value the expression can take leaves the slot — the
    # refined interval lies wholly outside it. A PARTIAL excursion
    # (`refined.lo < lo or refined.hi > hi`) does not fire: for an integer slot
    # E2007 masks it on the same line (a same-width partner is TOP, so the refined
    # interval is the base one and the guard above already silences it), but on a
    # char offset — no narrowing error to hide behind — it would warn "provable
    # overflow" on `char back = digit - seven` with `digit` unknown. The code's
    # own name is the rule.
    if refined.hi < lo or refined.lo > hi:
        ces._ces.report_warning(
            10097,
            source_file or "",
            getattr(expr, "line", 0) or 0,
            getattr(expr, "col", 0) or 0,
            at=expr,
        )


def _check_assign_coercion(
    stmt,
    expr_types: dict,
    assign_targets: dict,
    source_file: str,
    declaring_target: str | None = None,
    scope=(),
) -> None:
    """Does:    checks the value of an assignment against its target's declared type: the
             ASSIGNMENT arm of I.F/I.D.viii.
    When:    _walk_stmt, at every AssignStmt, SelfAssignStmt, IndexedAssignStmt and
             MultiAssignStmt.
    Expects: stmt: the assignment. expr_types: the resolved expression-type table.
             assign_targets: the target's declared TypeRef, keyed by the right-hand side's
             nid. source_file: the file reported against. declaring_target: inside a
             conversion operator, the type it declares it RETURNS; else None. scope: the
             type-parameter names bound at the statement.
    Returns: nothing.
    Mutates: vouches ASSIGNMENT_TYPES_COMPATIBLE on `stmt` when the rule admits the
             crossing and the claim is owed.
    Fails:   does nothing when no diagnostic engine is installed, the statement has no
             `expr`, the target type is not recorded, or the value's type is unresolved;
             an implicit conversion passes.
    Errors:  through report_refused_conversion, all fatal, so the build fails, at the
             right-hand side: E10096 (or an octet's E2139 / E2145 / E2147 / E2149) for a
             primitive assigned into a `String` slot or the reverse, and for a crossing
             `_conversion_is_implicit` refuses. E1027 / E2147 for an integer literal out
             of the slot's range, and E1027 for one no float can store.

    `_check_numeric_coercion` is called from the `VarDecl` branch and had no assignment
    counterpart, so `int32 x = big` was E2007 while `x = big` truncated in silence: the
    emitted C++ narrows implicitly, so clang says nothing either. This closes that half.
    The rule is DEFAULT-DENY through `_conversion_is_implicit`, and the refusal is
    fatal. The I.D.viii `prove safety` carve-out is shared with the declaration arm so a
    mask/shift-bounded narrowing stays silent in both positions. The literal-range rules
    match the declaration's: `x = <too big>` is E1027 on the literal, as
    `int64 x = <too big>` is, not the generic E10096. The String arm refuses a char
    assigned into a String partner; String-to-String and class-to-class stay the
    ancestor check's question.
    """
    if not ces._ces:
        return
    rhs = getattr(stmt, "expr", None)
    if rhs is None:
        return
    nid = getattr(rhs, "nid", None)
    dst = _declared(assign_targets.get(nid) if nid is not None else None, scope)
    if dst is None:
        return
    src = resolved_of(expr_types, rhs)
    if src is None:
        return
    # `String q := c` — a PRIMITIVE assigned into a `String` slot (or the
    # reverse). `_conversion_is_implicit` returns True the moment either side
    # fails `primitives.canonical`, so the String half of every arm is
    # unjudged; the declaration arm has E2002, the return arm E2017 and the
    # argument arm E2021, and this is the assignment arm's. Only the
    # PRIMITIVE-vs-String mismatch is refused here: String-to-String and
    # class-to-class stay the ancestor check's question.
    if not (is_dynamic_array(src) or is_dynamic_array(dst)):
        _sn = head_name(src) or ""
        _dn = head_name(dst) or ""
        _sp = primitives.get(primitives.canonical(_sn) or "")
        _dp = primitives.get(primitives.canonical(_dn) or "")
        if (_sp is not None and _dn == "String") or (_dp is not None and _sn == "String"):
            from compiler.analyze.support import report_refused_conversion

            report_refused_conversion(
                src,
                dst,
                source_file or "",
                getattr(rhs, "line", 0) or getattr(stmt, "line", 0) or 0,
                getattr(rhs, "col", 0) or 0,
                at=rhs,
            )
            return
    # The declaration arm's literal-range rules, so an assignment answers exactly
    # as a declaration does: `x = <too big>` is E1027 on the literal, as
    # `int64 x = <too big>` is (not the generic E10096 conversion), and `n = <big>` for
    # float storage matches `number n = <big>`.
    if not (is_dynamic_array(dst) or is_dynamic_array(src)):
        _dprim = primitives.get(primitives.canonical(head_name(dst) or "") or "")
        _check_int_literal_fits_int(rhs, _dprim, source_file, getattr(stmt, "line", 0) or 0)
        _check_int_literal_fits_float(rhs, _dprim, source_file, getattr(stmt, "line", 0) or 0)
    if _conversion_is_implicit(src, dst, rhs, expr_types, declaring_target):
        if _conversion_admitted(src, dst, rhs, expr_types, declaring_target):
            _vouch_claim(stmt, "ASSIGNMENT_TYPES_COMPATIBLE")
        return
    # `at=rhs`, not the statement: the remedy wraps the RIGHT-HAND SIDE
    # (`n = big AS int32`), so the span must hold the expression the fix
    # replaces. The span test is "does this site hold the span of the offending
    # construct" — the assignment's own extent would include the target, which
    # is not what changes.
    from compiler.analyze.support import report_refused_conversion

    report_refused_conversion(
        src,
        dst,
        source_file or "",
        getattr(rhs, "line", 0) or getattr(stmt, "line", 0) or 0,
        getattr(rhs, "col", 0) or 0,
        at=rhs,
    )


def _check_numeric_coercion(
    stmt, expr_types: dict, source_file: str, declaring_target: str | None = None
) -> None:
    """Does:    type-checks a declaration's initializer against its declared primitive type,
             by value for a constant and by the conversion rule otherwise.
    When:    _walk_stmt, at every VarDecl.
    Expects: stmt: the VarDecl. expr_types: the resolved expression-type table.
             source_file: the file reported against. declaring_target: inside a
             conversion operator, the type it declares it RETURNS; else None.
    Returns: nothing.
    Mutates: vouches ASSIGNMENT_TYPES_COMPATIBLE on `stmt` when an integer or float
             constant fits, or when `coercion_kind` admits the crossing, and the claim is
             owed.
    Fails:   does nothing when no diagnostic engine is installed, for an array or a
             declaration without initializer, for a declared type that is no primitive,
             and for a source that is unresolved or no primitive (a type parameter or a
             class: out of scope for V1).
    Errors:  all fatal, so the build fails: E2147 for an integer constant outside an
             octet; E1027 for one outside an integer type, for a float constant that is
             not finite in its type, overflows float32 or underflows a non-zero literal to
             zero, for a decimal128 literal out of range, and for an integer literal no
             float can store; E2007 for a narrowing or sign-mix between two widening-
             lattice types; through report_refused_conversion, E10096 (or the octet's
             E2139 / E2145 / E2147 / E2149) for a typed octet into a slot that is not an
             integer, float or octet, a char / boolean / octet into a number, complex or
             decimal slot, an enum into a primitive (I.K.viii(a)), and any other crossing
             the rule refuses. A char
             literal in a char slot is E2151's question instead (reported, then the walk
             goes on).

    A float constant bound for an integer or octet slot is not range-checked but judged
    as a crossing (`int32 x = 1.0 / 2.0` must not be range-checked and truncated in
    silence). Inside a conversion operator, a crossing INTO the type it declares it
    RETURNS is the operator's whole job. Every primitive kind is judged:
    the destination-kind whitelist is gone, and `complex` needed its `widens_to`
    clause. The non-constant arm is DEFAULT-DENY, the same predicate the assignment
    arm uses ("let and assign should follow the same rules"), but
    DEFER_UPSTREAM is excluded on purpose: this arm refuses a c_abi-typed source,
    where `_conversion_is_implicit` defers it. A cross-width char conversion is the
    explicit door, never implicit, so no warning fires here.
    """
    if not ces._ces:
        return
    declared = stmt.type
    init = getattr(stmt, "init", None)
    if declared is None or init is None or getattr(declared, "is_array", False):
        return
    dname = primitives.canonical(getattr(declared, "name", "") or "")
    if dname is None:
        return
    dprim = primitives.get(dname)
    if dprim is None:
        return
    line = getattr(stmt, "line", 0) or 0
    # An OCTET initialising any other primitive — `decimal128 d = b`, `number
    # n = b`, `opaque o = b` — is I.D.i's refusal before it is anyone's width
    # question, and the kind filter below would return on those targets before
    # the source was ever looked at (so `decimal128 d = b` would reach clang).
    # Only the TARGET KINDS the arm below never judges: it returns on `decimal`
    # after the literal range check and on every kind outside its list
    # (`number`, `complex`, `opaque`, `char`, ...). Integer and float targets
    # take the ordinary path, where the mask and offset admissions get their
    # say before anything is refused (`uint64 b = t BAND 0xFF` is a number).
    # A LITERAL adopts its slot (`char lf = 0x0A`, the kernel idiom) and the
    # fit rules own it; only a typed octet VALUE is the refusal here.
    # With ONE exception, stated here rather than routed through
    # `coercion_kind` because this branch never called it: inside a conversion
    # operator, a crossing INTO the type the operator declares it RETURNS is
    # the operator's whole job. `OPERATOR INTO (FROM binary v) RETURNS char8
    # { char8 result = v }` — three of them in `PrimitiveConversions.ev` — is
    # exactly the sentence this refusal exists to write, and the operator IS
    # where the developer says an octet is now being read as a character.
    if (
        dprim.kind not in ("signed_int", "unsigned_int", "float", "binary")
        and declaring_target != dname
        and _fold_const(init) is None
    ):
        init_type = resolved_of(expr_types, init)
        init_prim = primitives.get(primitives.canonical(head_name(init_type) or "") or "")
        if init_prim is not None and init_prim.kind == "binary" and not is_dynamic_array(init_type):
            from compiler.analyze.support import report_refused_conversion

            report_refused_conversion(
                init_type,
                _declared(declared),
                source_file or "",
                getattr(init, "line", 0) or line,
                getattr(init, "col", 0) or 0,
                at=init,
            )
            return
    # A char LITERAL in a char slot is E2151's question, not a crossing: the
    # literal adopts its slot, and when the slot's CODE UNIT cannot carry the
    # code point (`char8 c = 'ç'`) the literal keeps char32 and E2151 says so
    # with the sentence about code units. Without this guard the char/char
    # refusal fires first and fatally, and the reader gets a width message for
    # a code-unit problem.
    if dprim.kind == "char" and isinstance(init, CharLit):
        _check_char_literal_fits(declared, init, source_file, line)
        return
    # An integer CONSTANT into a char slot asks the shared rule, as every other
    # position does: only a bit pattern inside the char's code-unit range lands
    # (I.D.i(b.ii)); report_refused_conversion names why any other does not.
    if dprim.kind == "char" and declaring_target != dname and _fold_const(init) is not None:
        _ct = resolved_of(expr_types, init)
        _cn = primitives.canonical(head_name(_ct) or "") or ""
        if _cn and coercion.coercion_kind(_cn, dname, _crossing_shape_of(init, expr_types)) is None:
            from compiler.analyze.support import report_refused_conversion

            report_refused_conversion(
                _ct,
                _declared(declared),
                source_file or "",
                getattr(init, "line", 0) or line,
                getattr(init, "col", 0) or 0,
                at=init,
            )
        return

    # A CHAR / BOOLEAN / OCTET source into a VALUE-CLASS-BACKED slot (`number`,
    # `complex`, `decimal128`) has no door either, and the kind filter below
    # returns on all three target kinds before the source is ever looked at —
    # so without this, `number x = c`, `decimal128 x = c` and `complex x = c`
    # reach clang. The ASSIGNMENT arm refuses them too
    # (`_conversion_is_implicit` -> `coercion_kind` has no such edge). Widening
    # a NUMBER into a `number` stays implicit (I.D.i(g)) — this refuses the
    # three kinds that carry no numeric meaning at all, not the numeric
    # lattice.
    if (
        dprim.kind in ("number", "complex", "decimal")
        and declaring_target != dname
        and _fold_const(init) is None
    ):
        _it = resolved_of(expr_types, init)
        _ip = primitives.get(primitives.canonical(head_name(_it) or "") or "")
        if (
            _ip is not None
            and _ip.kind in ("char", "boolean", "binary")
            and not is_dynamic_array(_it)
        ):
            from compiler.analyze.support import report_refused_conversion

            report_refused_conversion(
                _it,
                _declared(declared),
                source_file or "",
                getattr(init, "line", 0) or line,
                getattr(init, "col", 0) or 0,
                at=init,
            )
            return
    # `char` is judged: a code point slot is checked like any other, so a plain
    # integer landing in one is a crossing with no door (E10096) and the OFFSET
    # spelling `'0' + d` is what states the intent. A char LITERAL still adopts its
    # slot — the folded-constant branch below has no `char` arm and returns.
    #
    # `number` and `complex` are NOT judged here: widening *into* either is
    # implicit and total, and `int8…int64 / uint8…uint32 / float* / number` ->
    # `complex` is a registered total `INTO`. So `complex a = n` MUST admit;
    # judging it here would refuse a documented total widen (`complex ubc = ubig`
    # in `smokes/complexSmoke`: a complex part is a plain `number` of ANY kind).
    #
    # An open defect sits on the other arm: ASSIGNMENT (`b = n`) refuses the same
    # documented widen, because `coercion.coercion_kind` carries no WIDEN edge into
    # a value class for a NON-constant source — only `CONST_FITS` for a folded one.
    # Closing it means adding that edge so both arms admit, which stamps an
    # `IrCoerce` on a path that has none: a design decision, not a cleanup.
    # `decimal` IS judged: otherwise `decimal128 d = f32` reaches clang as `no
    # viable conversion from 'double' to 'Decimal128'`, at a declaration, an array
    # element read and every array shape.
    #
    # `opaque` is deliberately NOT judged. It is the type-erasure primitive —
    # everything crosses into it by design, so a default-deny at this slot would
    # be a rule nobody has ruled on.
    # NO DESTINATION-KIND WHITELIST. Every primitive kind is judged here, and
    # the list that used to sit at this line is gone rather than completed --
    # `if kind not in (<all eleven>): return` never returns, so completing it
    # and deleting it are the same change, and the deleted form cannot rot into
    # a partial list again. The partial list was not a filter, it was a hole:
    # the five kinds it omitted (`number`, `complex`, `boolean`, `opaque`,
    # `c_abi`) passed a DECLARATION by omission while an ASSIGNMENT one line
    # later judged them, so `decimal128 d ... number n = d` admitted here and
    # was then REFUSED BY CLANG -- a phase-contract violation the matrix scored
    # BROKEN, and which no diagnostic could have reported because the arm
    # returned before it ever looked at the source. Judging every kind closes
    # all three of those crossings (dec->number, dec->complex, complex->number)
    # and costs one real edge: `complex` needed its `widens_to` clause, because
    # its lowering existed in `cxx_emit` while the analyzer did not know the
    # edge was legal. See `primitives.widens_to`.

    # decimal128 is checked EXACTLY from the lexeme (coeff, exp) — the binary
    # `_fold_const` below would be lossy, so it routes here and FALLS THROUGH
    # (it used to `return`). A folded constant still stops at the constant branch
    # below — `decimal128 rate = 0.05` is a literal adopting its slot and the
    # lexeme check above is the whole of its rule — so what the fall-through
    # reaches is precisely the NON-constant case this arm never judged.
    if dprim.kind == "decimal":
        _check_decimal_literal_range(init, source_file, line)

    # An integer literal headed for float storage (float32/float64, or the
    # float64 arm of number/complex) must be finite there — asked before the
    # fold, whose float arm would otherwise meet a literal float() cannot hold.
    _check_int_literal_fits_float(init, dprim, source_file, line)

    # 1) Compile-time constant — check by value. A FLOAT constant bound for an
    #    integer or octet slot is not a value to range-check but a float crossing
    #    into an integer, which is the conversion rule's below (`int32 x =
    #    1.0 / 2.0` must not be range-checked and truncated in silence).
    val = _fold_const(init)
    if isinstance(val, float) and dprim.kind in ("signed_int", "unsigned_int", "binary"):
        val = None
    if val is not None:
        if dprim.kind == "binary":
            lo, hi = _int_type_range(dprim)
            if lo is not None and (val < lo or val > hi):
                # An octet's own sentence for its own range — `binary b =
                # 0x1FF` is "fits no octet", not the generic E1027.
                ces._ces.report_fatal(
                    2147,
                    file_of(init) or source_file or "",
                    getattr(init, "line", 0) or line,
                    getattr(init, "col", 0) or 0,
                    at=init,
                )
        elif dprim.kind in ("signed_int", "unsigned_int"):
            lo, hi = _int_type_range(dprim)
            if lo is not None and (val < lo or val > hi):
                # `init` is the literal that does not fit — the subject, and
                # the only part of a long expression the reader must change.
                ces._ces.report_fatal(
                    1027,
                    file_of(init) or source_file or "",
                    getattr(init, "line", 0) or line,
                    getattr(init, "col", 0) or 0,
                    at=init,
                )
        elif dprim.kind == "float":
            # A float literal must land on a FINITE value of its type. E1027 fires
            # when the folded constant is non-finite — `1e400`, `1.0/0.0` (the
            # NaN/Infinity-is-never-developer-assignable rule) — or exceeds
            # float32's finite range (`float32 x = 1e50`), or is a NON-ZERO literal
            # that UNDERFLOWS to exactly zero (`1e-400` — a typo that loses the
            # written value). A subnormal (`1e-320`) is a real value and allowed;
            # a compound expression that legitimately yields 0.0 (`1.0 - 1.0`) is
            # not flagged. (decimal128's exact range check is separate — it needs
            # the lexeme, not this binary fold.)
            if not _float_lands(float(val), dprim, init):
                # `init` is the literal that does not fit — the subject, and
                # the only part of a long expression the reader must change.
                ces._ces.report_fatal(
                    1027,
                    file_of(init) or source_file or "",
                    getattr(init, "line", 0) or line,
                    getattr(init, "col", 0) or 0,
                    at=init,
                )
        if dprim.kind in ("signed_int", "unsigned_int", "float"):
            # Every refusal above is fatal: the constant fits the number slot.
            _vouch_claim(stmt, "ASSIGNMENT_TYPES_COMPATIBLE")
        return

    # 2) Non-constant value — DEFAULT-DENY, the same predicate the assignment arm
    #    uses ("let and assign should follow the same rules").
    #
    #    It does not bail on a source outside the widening lattice: that would let a
    #    declaration pass silently on nine of the twelve primitive kinds while an
    #    assignment one line later reported them.
    st = resolved_of(expr_types, init)
    from compiler.common.resolved_type import TypeKind

    if getattr(st, "kind", None) is TypeKind.ENUM:
        # An enum into a primitive slot: never implicit — `.value` reads its
        # integer (I.K.viii(a)), the same refusal every other arm makes.
        from compiler.analyze.support import report_refused_conversion

        report_refused_conversion(
            st,
            _declared(declared),
            source_file or "",
            getattr(init, "line", 0) or getattr(stmt, "line", 0) or 0,
            getattr(init, "col", 0) or 0,
            at=init,
        )
        return
    sname = primitives.canonical(head_name(st) or "") if st is not None else None
    if sname is None:
        return
    if primitives.get(sname) is None:
        return  # type-param / class source — out of scope for V1
    # RETIRED — a CHAR source into a CHAR slot no longer returns here and leaves
    # the crossing to the W10095 WARNING, which exempted `char16 -> char32`
    # outright. A cross-width char conversion is the DOOR, not a warning: widening
    # `char8 -> char16 -> char32` is `INTO`, narrowing is the fallible `AS`, and
    # neither is ever implicit. `coercion_kind` already refused every char/char
    # pair (`admission_kind` has no such edge), so the ASSIGNMENT and declaration
    # arms both report E10096 on all nine pairs. One code per rule: E10096 is it,
    # and the W10095 fire sites go with this return (catalog entry retired below).
    # _sp = primitives.get(sname)
    # if dprim.kind == "char" and _sp is not None and _sp.kind == "char":
    #     return
    # THE single rule (`compiler/common/coercion.py`), shared with the
    # assignment/argument/return arm's `_conversion_is_implicit`: identity,
    # widen, reinterpret, the I.D.viii 'prove safety' narrowing carve-out
    # (same-width sign reinterpret, or mask/shift/modulo bounded to the
    # target width), and the octet-offset/literal-mask admissions all fold
    # into one `coercion_kind` call. DEFER_UPSTREAM is excluded on purpose:
    # this arm has always REFUSED a c_abi-typed source (`assignment_admits`
    # has no edge for one), where `_conversion_is_implicit` DEFERS it — two
    # different verdicts this refactor must not collapse into one. CONST_FITS
    # cannot arrive here: the compile-time-constant branch above already
    # returned on the same `_fold_const(init)`.
    shape = _crossing_shape_of(init, expr_types)
    k = coercion.coercion_kind(sname, dname, shape, declaring_target=declaring_target)
    if k is not None and k is not CoerceKind.DEFER_UPSTREAM:
        _vouch_claim(stmt, "ASSIGNMENT_TYPES_COMPATIBLE")  # the rule admitted it
        return
    # SEVERITY follows what each case already was, so the shared predicate does
    # not silently turn a whole new category fatal. A narrowing or sign-mix among
    # lattice types is E2007, as it has always been at a declaration. Anything the
    # OLD check would have waved through is reported as W10096 — the same warning,
    # ratchet and migration path the assignment arm uses. The two converge fully
    # when W10096 is promoted.
    if sname in _NUM_WIDEN and dname in _NUM_WIDEN:
        # `at=init` — the INITIALIZER is what the remedy replaces
        # (`int32 n = big AS int32`), exactly as the E10096 arm below does. Without
        # it the site would report at column 0 with no caret, making a narrowing in
        # a long declaration a hunt rather than a pointer.
        ces._ces.report_fatal(
            2007,
            source_file or "",
            getattr(init, "line", 0) or line,
            getattr(init, "col", 0) or 0,
            at=init,
        )
    from compiler.analyze.support import report_refused_conversion

    report_refused_conversion(
        st,
        _declared(declared),
        source_file or "",
        getattr(init, "line", 0) or line,
        getattr(init, "col", 0) or 0,
        at=init,
    )


def _check_int_literal_fits_int(init, dprim, source_file: str, line: int) -> None:
    """Does:    checks that an integer literal assigned into an integer or octet slot fits its
             range: the declaration fold arm's integer-range rule, for the ASSIGNMENT arm.
    When:    _check_assign_coercion, before the conversion question.
    Expects: init: the right-hand side. dprim: the target's primitive entry, or None.
             source_file: the file reported against. line: the statement's line, used
             when the literal carries none.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no diagnostic engine is installed, when dprim is None or
             not a signed, unsigned or octet kind, when `init` is no integer literal (a
             leading minus honoured), and when the value fits.
    Errors:  E2147 (an octet's own sentence) or E1027, fatal, so the build fails, at the
             literal: the same two codes `_check_numeric_coercion` fires for a
             declaration, so `x = <too big>` and `int64 x = <too big>` agree.
    """
    if not ces._ces or dprim is None or dprim.kind not in ("signed_int", "unsigned_int", "binary"):
        return
    value = _int_literal_value(init)
    if value is None:
        return
    lo, hi = _int_type_range(dprim)
    if lo is None or lo <= value <= hi:
        return
    ces._ces.report_fatal(
        2147 if dprim.kind == "binary" else 1027,
        file_of(init) or source_file or "",
        getattr(init, "line", 0) or line,
        getattr(init, "col", 0) or 0,
        at=init,
    )


def _int_literal_lands_in_float(init, dprim) -> bool:
    """Does:    tests whether an integer literal stored as a float lands on a finite value.
    When:    _check_int_literal_fits_float; diagnose_literal_fit, for a float declaration's
             own initializer.
    Expects: init: the expression. dprim: the slot's primitive entry.
    Returns: True when `init` is not an integer literal, or when its magnitude is finite as
             a float64 and, for a float32 slot, rounds to a finite float32
             (`_rounds_to_finite_float32`). False when it overflows float64 or that
             float32 rounding.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    value = _int_literal_value(init)
    if value is None:
        return True
    try:
        fv = abs(float(value))
    except OverflowError:
        return False
    if math.isinf(fv):
        return False
    return not (
        dprim.kind == "float" and dprim.bit_width == 32 and not _rounds_to_finite_float32(fv)
    )


def _check_int_literal_fits_float(init, dprim, source_file: str, line: int) -> None:
    """Does:    checks that an INTEGER literal whose destination stores it as a float lands on
             a finite value.
    When:    _check_numeric_coercion and _check_assign_coercion, so `number n = <big>` and
             `n = <big>` answer alike; diagnose_literal_fit, for a literal anywhere else.
    Expects: init: the expression. dprim: the slot's primitive entry, or None.
             source_file: the file reported against. line: used when the literal carries
             no line.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no diagnostic engine is installed, when dprim is None or
             not a float, number or complex kind, and when the value lands
             (`_int_literal_lands_in_float`; anything that is not an integer literal
             lands).
    Errors:  E1027, fatal, so the build fails, at the literal.

    A `number`/`complex` slot stores a literal too large for any integer arm as a float64
    (`literal_types._value_class_arm`: `number` must take `18446744073709551616` exactly
    as it takes `1.8446744073709552e19`). The one value that cannot land is one past the
    type's finite range: it would be infinity, and NaN/Infinity are never developer-
    assignable through a literal. Both arms ask: otherwise `float64 x = <2^128>` would reach
    clang as an integer literal it could not represent, and `10^400` would be admitted in
    all three kinds.
    """
    if not ces._ces or dprim is None or dprim.kind not in ("float", "number", "complex"):
        return
    if not _int_literal_lands_in_float(init, dprim):
        # `init` is the literal that does not fit — the token the reader changes.
        ces._ces.report_fatal(
            1027,
            file_of(init) or source_file or "",
            getattr(init, "line", 0) or line,
            getattr(init, "col", 0) or 0,
            at=init,
        )


def _float_lands(fv: float, dprim, init) -> bool:
    """Does:    tests whether a float value lands on a FINITE value of the float type `dprim`.
    When:    _check_numeric_coercion, for a folded float constant; diagnose_literal_fit,
             for a float literal.
    Expects: fv: the value. dprim: a float primitive entry (float64's for a number or
             complex slot). init: the expression the value came from.
    Returns: False when `fv` is infinite or NaN, when the slot is float32 and `fv` does not
             round to a finite float32, or when `fv` is zero but `init` is a bare literal
             whose written mantissa is non-zero (an underflow); True otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return not (
        math.isinf(fv)
        or math.isnan(fv)
        or (dprim.bit_width == 32 and not _rounds_to_finite_float32(fv))
        or (fv == 0.0 and _literal_is_nonzero_float(init))
    )


def _rounds_to_finite_float32(fv: float) -> bool:
    """Does:    tests whether `fv` rounds (to nearest) onto a finite float32.
    When:    _int_literal_lands_in_float and _float_lands, for a float32 slot.
    Expects: fv: a float.
    Returns: False when packing it as a float32 overflows; True otherwise, including for
             infinity and NaN, which pack as themselves (the callers test those first).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A value up to half an ULP above float32's largest finite value rounds DOWN onto it:
    `3.4028235e38`, the shortest spelling that round-trips FLT_MAX, is a float32 literal,
    not an overflow.
    """
    import struct

    try:
        struct.pack("<f", fv)
    except OverflowError:
        return False
    return True


def diagnose_literal_fit(program, index) -> None:
    """Does:    checks every float literal, and every integer literal a float slot stores,
             against the type it adopts: it must land on a finite value (I.C literal-fit).
    When:    the analyze pipeline's `literal_fit` pass (pipeline_definition), after
             expression typing and the verdict ledger.
    Expects: program: the program under check. index: the node index (`nodes_of_kind`
             over FloatLit and IntLit, each entry with its node, parent, field name and
             source file).
    Returns: nothing.
    Mutates: vouches LITERAL_FITS_SLOT on each literal that lands, where the ledger owes
             it.
    Fails:   does nothing when no diagnostic engine is installed; skips a literal whose
             adopted type is no primitive (a REFERENCE slot is read as its referent), a
             float literal in a slot that is not float, number, complex or decimal, and an
             integer literal in any other non-float slot (primitive_proofs judges an
             integer slot's range). A declaration's own float literal initializer, or own
             integer literal initializer in a float slot, that does not land is skipped
             unvouched: the declaration refuses it (`_check_numeric_coercion`), so it
             reaches the build once.
    Errors:  E1027, fatal, so the build fails, at a float literal that does not land, at
             an integer literal no float can store, and at a decimal128 literal out of
             range (judged exactly, from its lexeme).

    Every position is judged, not only a declaration's own initializer: otherwise
    `half(1e400)` and `c = 1e400` reach clang as `inf.0`, `RETURN (1e50)` from a float32
    method becomes infinity, and `x > 1e-400` compares against an underflowed zero.
    """
    if not ces._ces:
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import proven_type, vouch

    ledger = getattr(program, "verdict_ledger", None)
    entries = [*index.nodes_of_kind("FloatLit"), *index.nodes_of_kind("IntLit")]
    for entry in entries:
        literal = entry.node
        adopted = proven_type(program, literal)
        if adopted is not None and adopted.kind is TypeKind.REFERENCE and adopted.args:
            adopted = adopted.args[0]  # a literal into a REFERENCE slot is its referent
        name = adopted.decl.name if adopted is not None and adopted.decl is not None else None
        dprim = primitives.get(primitives.canonical(name or "") or "") if name else None
        if dprim is None:
            continue
        src, line = entry.source_file or "", getattr(literal, "line", 0) or 0
        # A declaration's own initializer is the declaration's to refuse
        # (`_check_numeric_coercion`, the same `_float_lands`): judged here only to
        # vouch, so its refusal reaches the build once.
        own_initializer = type(entry.parent).__name__ == "VarDecl" and entry.field_name == "init"
        if dprim.kind == "decimal":
            _check_decimal_literal_range(literal, src, line)
        elif isinstance(literal, FloatLit):
            if dprim.kind not in ("float", "number", "complex"):
                continue
            if not _float_lands(
                literal.value,
                dprim if dprim.kind == "float" else primitives.get("float64"),
                literal,
            ):
                if own_initializer:
                    continue
                ces._ces.report_fatal(
                    1027, file_of(literal) or src, line, getattr(literal, "col", 0) or 0, at=literal
                )
        elif dprim.kind in ("float", "number", "complex"):
            if own_initializer and dprim.kind == "float":
                if not _int_literal_lands_in_float(literal, dprim):
                    continue
            else:
                _check_int_literal_fits_float(literal, dprim, src, line)
        else:
            continue  # an integer slot: primitive_proofs judges the range
        if (
            ledger is not None
            and ledger.has_entry(literal)
            and ledger.entry_of(literal).owes("LITERAL_FITS_SLOT")
        ):
            vouch(program, literal, owed.LITERAL_FITS_SLOT, "literal_fit")


def _check_int_literal_range(stmt: VarDecl, source_file: str) -> None:
    """Does:    checks that an integer literal declared into an integer or octet local fits
             that type's range.
    When:    no caller in the compiler or tests: `_check_numeric_coercion` subsumed this
             bare-literal check (the _walk_stmt comment says so).
    Expects: stmt: the VarDecl. source_file: the file reported against.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no diagnostic engine is installed, for an array or a
             declaration without type or initializer, for a type that is not a signed,
             unsigned or octet primitive, for an initializer that is no integer literal (a
             leading minus honoured), and when the value fits.
    Errors:  E2147 at the literal for an octet (the octet's own sentence), else
             E1027 at the statement's line; fatal, so the build fails.

    The literal value is statically known and the declared width is at the declaration,
    so an out-of-range literal is decidable here; without the check it flows verbatim into
    the emitted C++ and only clang rejects it (opaque 'integer literal is too large').
    """
    if not ces._ces:
        return
    declared = stmt.type
    init = stmt.init
    if declared is None or init is None:
        return
    if getattr(declared, "is_array", False):
        return
    name = getattr(declared, "name", None)
    if not name:
        return
    canon = primitives.canonical(name)
    if canon is None:
        return
    prim = primitives.get(canon)
    if prim is None or prim.kind not in ("signed_int", "unsigned_int", "binary"):
        return
    value = _int_literal_value(init)
    if value is None:
        return
    lo, hi = _int_type_range(prim)
    if lo is None:
        return
    if value < lo or value > hi:
        if prim.kind == "binary":
            # the octet's own sentence for its own range
            ces._ces.report_fatal(
                2147,
                source_file or "",
                getattr(init, "line", 0) or getattr(stmt, "line", 0) or 0,
                getattr(init, "col", 0) or 0,
                at=init,
            )
        else:
            ces._ces.report_fatal(1027, source_file or "", getattr(stmt, "line", 0) or 0, 0)


def _check_operator_validity(
    e: BinaryExpr, expr_types: dict, op: str, source_file: str = ""
) -> None:
    """Does:    refuses an arithmetic operator other than `+` on a `String` operand.
    When:    _check_binary, for `-`, `*`, `/`, `~/` and `%`.
    Expects: e: the BinaryExpr. expr_types: the resolved expression-type table. op: its
             operator, named in the message. source_file: the file reported against.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when neither operand type is known, when neither is `String`,
             or when either reads `?`.
    Errors:  E2019, fatal, so the build fails; without a diagnostic engine, ValueError
             carrying the E2019 message.

    Narrow scope: only a `String` operand fires. `+` on String is concatenation (legal);
    class-typed operands route through E2060.
    """
    lt = resolved_of(expr_types, e.left)
    rt = resolved_of(expr_types, e.right)
    if lt is None and rt is None:
        return
    lname = head_name(lt) if lt else None
    rname = head_name(rt) if rt else None
    if "String" not in (lname, rname):
        return
    if "?" in (lname, rname):
        return
    side = "left" if lname == "String" else "right"
    if ces._ces:
        ces._ces.report_fatal(2019, source_file, getattr(e, "line", 0) or 0, 0)
    raise ValueError(
        f"[E2019] Operator `{op}` not valid for `String` operand "
        f"({side} side). Only `+` is defined on String (concatenation)."
    )


def _check_array_lit_uniformity(expr: ArrayLit, expr_types: dict, source_file: str = "") -> None:
    """Does:    checks that the elements of an array literal share one type KIND.
    When:    _walk_expr, at every ArrayLit.
    Expects: expr: the ArrayLit. expr_types: the resolved expression-type table.
             source_file: the file reported against when the literal carries none.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for fewer than two elements; skips elements whose type is
             unknown or `?`; passes an all-primitive mix (widening normalizes it)
             and elements that are all one name.
    Errors:  E2022, fatal, so the build fails, at the literal: when elements name more than
             one class (`{a, b}` with `a` a `Foo` and `b` a `Bar`, a clear mistake), or mix
             kinds (primitive, String, class; `{1, "two", 3}`). Without a diagnostic
             engine, ValueError carrying the E2022 message.
    """
    if not expr.elements or len(expr.elements) < 2:
        return

    def _kind(name: "str | None") -> str:
        """Does:    classifies a type name as `string`, `primitive` or `class`.
        When:    _check_array_lit_uniformity, for each element with a known type.
        Expects: name: a type name, or None.
        Returns: "string" for `String`; "primitive" for an active primitive; "class" for
                 anything else.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if name == "String":
            return "string"
        if primitives.is_active(name):
            return "primitive"
        return "class"

    seen_kinds: set[str] = set()
    seen_class_names: set[str] = set()
    first_name = None
    for elem in expr.elements:
        t = resolved_of(expr_types, elem)
        if t is None:
            continue
        _nm = head_name(t)
        # `x in (None, "?")` does NOT narrow an Optional for mypy — the
        # explicit `is None` does, and `name` is a real `str` afterwards.
        if _nm is None:
            continue
        name = str(_nm)
        if name == "?":
            continue
        if first_name is None:
            first_name = name
        k = _kind(name)
        seen_kinds.add(k)
        if k == "class":
            seen_class_names.add(name)
    # Pure primitive cohort: defer to widening.
    if seen_kinds <= {"primitive"}:
        return
    # Multiple class element types: clear mistake.
    if len(seen_class_names) > 1:
        if ces._ces:
            # `expr` is the array literal whose elements disagree.
            ces._ces.report_fatal(
                2022,
                file_of(expr) or source_file,
                getattr(expr, "line", 0) or 0,
                getattr(expr, "col", 0) or 0,
                at=expr,
            )
        raise ValueError(
            f"[E2022] Collection element type mismatch — elements span "
            f"{sorted(seen_class_names)}; all elements must be the same type."
        )
    # Cross-kind mix (primitive ↔ String, primitive ↔ class, String ↔ class).
    if len(seen_kinds) > 1:
        if ces._ces:
            # `expr` is the array literal whose elements disagree.
            ces._ces.report_fatal(
                2022,
                file_of(expr) or source_file,
                getattr(expr, "line", 0) or 0,
                getattr(expr, "col", 0) or 0,
                at=expr,
            )
        raise ValueError(
            f"[E2022] Collection element type mismatch — elements span "
            f"kinds {sorted(seen_kinds)}; all elements must be the same type."
        )


def _check_array_lit_elements(
    expr: ArrayLit, expr_types: dict, source_file: str = "", declaring_target: "str | None" = None
) -> None:
    """Does:    checks each ELEMENT of an array literal against the slot's ELEMENT type, with
             the SAME admission a scalar `P x = m` takes.
    When:    _walk_expr, at every ArrayLit.
    Expects: expr: the ArrayLit. expr_types: the resolved expression-type table.
             source_file: the file reported against when an element carries none.
             declaring_target: inside a conversion operator, the type it declares it
             RETURNS; else None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no diagnostic engine is installed or the literal's slot is
             not a resolved dynamic array; skips a literal element (it adopts the slot,
             and the by-value fit rules E1027/E2147/E2022 own it), a folded constant, an
             element of unknown type, an array-shaped element, an element of the slot's
             own type, an element when both sides are non-primitives, and every element
             inside a conversion operator declared to RETURN the element type.
    Errors:  E2002 (reported, then the walk goes on) when exactly one side is a
             primitive (a String or class element in a primitive slot, or the reverse).
             Through report_refused_conversion, fatal, so the build fails: E10096 for a
             refused numeric crossing, E2139 / E2145 / E2147 / E2149 at the octet
             boundary.

    The analyzer types the elements against the slot's element type
    (`expr_typing._type_array_lit`'s `element_ctx`), but neither the declaration nor the
    assignment arm runs the conversion check PER ELEMENT, so without this `char16[] xs =
    [c32]` and `number[] ns = [c]` reach clang, which refuses them (`-Wc++11-narrowing`, "no
    matching constructor"). `octet_diagnostics`' own `ArrayLit` arm covers the octet shape
    (`binary[] bs = [n]`, E2145); this is the same door for every other element kind. An
    element name is kept as written when `primitives.canonical` has no answer, since
    canonicalising first would silently skip the primitive-vs-String half that clang then
    refuses (`char8[] xs = [p]`, `String[] xs = [m]`).
    """
    if not ces._ces:
        return
    slot = resolved_of(expr_types, expr)
    if slot is None or not is_dynamic_array(slot):
        return
    eraw = str(head_name(slot) or "")
    if not eraw or eraw == "?":
        return
    ename = primitives.canonical(eraw) or eraw
    eprim = primitives.get(ename)
    for element in getattr(expr, "elements", None) or []:
        if isinstance(element, (StringLit, *INTEGER_LITERALS, FloatLit, CharLit, BoolLit)):
            continue
        if _fold_const(element) is not None:
            continue
        et = resolved_of(expr_types, element)
        if et is None:
            continue
        if (
            is_dynamic_array(et)
            or (array_dims(et) if is_fixed_array(et) else None)
            or is_ndarray(et)
        ):
            continue
        sraw = str(head_name(et) or "")
        if not sraw or sraw == "?":
            continue
        # `primitives.canonical` answers None for `String` and for every class
        # name, so canonicalising FIRST silently skipped the whole
        # primitive-vs-String half of this check — which is exactly the pair
        # clang then refused (`char8[] xs = [p]`, `String[] xs = [m]`).
        sname = primitives.canonical(sraw) or sraw
        if sname == ename:
            continue
        sprim = primitives.get(sname)
        if sprim is None or eprim is None:
            # One side is not a primitive — a String or a class element in a
            # primitive slot (or the reverse). That is the declaration arm's
            # own sentence (E2002), not a width question.
            if (sprim is None) != (eprim is None):
                ces._ces.report_error(
                    2002,
                    file_of(element) or source_file or "",
                    getattr(element, "line", 0) or 0,
                    getattr(element, "col", 0) or 0,
                    stop_compilation=False,
                    at=element,
                )
            continue
        if declaring_target == ename:
            continue
        shape = _crossing_shape_of(element, expr_types)
        if (
            coercion.coercion_kind(sname, ename, shape, declaring_target=declaring_target)
            is not None
        ):
            continue
        from compiler.analyze.support import report_refused_conversion

        report_refused_conversion(
            et,
            slot,
            file_of(element) or source_file or "",
            getattr(element, "line", 0) or 0,
            getattr(element, "col", 0) or 0,
            at=element,
        )


def _check_comparison_operands(e: BinaryExpr, expr_types: dict, source_file: str = "") -> None:
    """Does:    checks that the two operands of a comparison are of compatible type kinds.
    When:    _check_binary, for `==`, `!=`, `<`, `<=`, `>` and `>=`, after the decimal-clean
             check.
    Expects: e: the BinaryExpr. expr_types: the resolved expression-type table.
             source_file: the file reported against.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when either operand's type is unknown or `?`, when both name the
             same type, or when both are the same kind (primitive with primitive is Part
             F's widening; class with class is C2's inheritance question).
    Errors:  E2025, fatal, so the build fails, for a primitive / String / class mix;
             without a diagnostic engine, ValueError carrying the E2025 message.

    Narrow scope, as E2017: only the obvious-mismatch tiers fire.
    """
    lt = resolved_of(expr_types, e.left)
    rt = resolved_of(expr_types, e.right)
    if lt is None or rt is None:
        return
    lname = head_name(lt)
    rname = head_name(rt)
    if lname in (None, "?") or rname in (None, "?"):
        return
    if lname == rname:
        return

    def _kind(name: "str | None") -> str:
        """Does:    classifies a type name as `string`, `primitive` or `class`.
        When:    _check_comparison_operands, for each operand.
        Expects: name: a type name, or None.
        Returns: "string" for `String`; "primitive" for an active primitive; "class" for
                 anything else.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if name == "String":
            return "string"
        if primitives.is_active(name):
            return "primitive"
        return "class"

    lk = _kind(lname)
    rk = _kind(rname)
    if lk == rk:
        # primitive↔primitive deferred to widening; class↔class to inheritance.
        return
    if ces._ces:
        ces._ces.report_fatal(2025, source_file, getattr(e, "line", 0) or 0, 0)
    raise ValueError(
        f"[E2025] Comparison `{e.op}` between incompatible types "
        f"`{_format_type(lt)}` and `{_format_type(rt)}`."
    )


# Stdio print builtins with a fixed arity of 1. `formatPrint*` are variadic
# (`opaque... args`) and deliberately excluded — their placeholder/arg agreement
# is the format-linter's job (E8005/E8011/E8017), not an arg-count check.
_PRINT_BUILTIN_ARITY = {
    "print": 1,
    "printline": 1,
    "printErr": 1,
    "printlineErr": 1,
    "printBytes": 1,
    "printBytesErr": 1,
}


def _check_print_builtin_arity(
    expr: MethodCallExpr, expr_types: dict, source_file: str = ""
) -> None:
    """Does:    checks the argument count of a Stdio print builtin (`print`, `printline`,
             `printErr`, `printlineErr`, `printBytes`, `printBytesErr`: one each).
    When:    _walk_expr, at every MethodCallExpr.
    Expects: expr: the MethodCallExpr. expr_types: the resolved expression-type table.
             source_file: the file reported against.
    Returns: nothing.
    Mutates: vouches PRINT_ARITY on `expr` when the method is no print builtin, when the
             receiver is a proven type other than Stdio, and when the count is right.
    Fails:   does nothing when no diagnostic engine is installed; a non-Stdio receiver
             whose type is not proven is left unvouched.
    Errors:  E2062, fatal, so the build fails, for the wrong count, e.g.
             `printline("hello", 5)`.

    Gated on the receiver being the `Stdio` singleton (the bare-call auto-route
    `printline(...)` -> `MethodCallExpr(VarRef("Stdio"), ...)`, or explicit
    `Stdio->printline(...)`), so a user class with its own print method is unaffected.
    The variadic `formatPrint*` are excluded: their placeholder/argument agreement is the
    format linter's job (E8005/E8011/E8017).
    """
    if not ces._ces:
        return
    from compiler.analyze.acceptance.proof import is_proven

    want = _PRINT_BUILTIN_ARITY.get(str(getattr(expr, "method", "") or ""))
    if want is None:
        _vouch(expr, "PRINT_ARITY")  # not a print builtin: nothing to count
        return
    obj = getattr(expr, "obj", None)
    recv_t = resolved_of(expr_types, obj)
    recv_name = head_name(recv_t) if recv_t is not None else None
    is_stdio = recv_name == "Stdio" or (isinstance(obj, VarRef) and obj.name == "Stdio")
    if not is_stdio:
        # Another class's own print method — proven only when the receiver's type
        # is known, never because it could not be read.
        if is_proven(recv_t):
            _vouch(expr, "PRINT_ARITY")
        return
    n = len(getattr(expr, "args", None) or [])
    if n != want:
        ces._ces.report_fatal(2062, source_file, getattr(expr, "line", 0) or 0, 0)
        return
    _vouch(expr, "PRINT_ARITY")


def _check_string_method_on_non_string(
    expr: MethodCallExpr, expr_types: dict, source_file: str = ""
) -> None:
    """Does:    refuses a String-specific method (substring, toUpper, toLower, trim, split,
             ...) called on a non-String primitive receiver.
    When:    _walk_expr, at every MethodCallExpr, first, so this case gets its more
             specific message before the method-on-primitive check.
    Expects: expr: the MethodCallExpr. expr_types: the resolved expression-type table.
             source_file: the file reported against.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a method outside the curated `_STRING_SPECIFIC_METHODS`, a
             SELF receiver, an unknown, `?` or `String` receiver type, a receiver that is
             no active primitive (a class flows to C4's E7019), and an array-shaped or
             storage-form receiver.
    Errors:  E8008, fatal, so the build fails; without a diagnostic engine, ValueError
             carrying the E8008 message.

    The method list holds only methods that are uniquely String's surface, not shared with
    Array, Dictionary or kernel classes.
    """
    if expr.method not in _STRING_SPECIFIC_METHODS:
        return
    obj = expr.obj
    if isinstance(obj, SelfRef):
        return
    t = resolved_of(expr_types, obj)
    if t is None:
        return
    name = head_name(t)
    if name in (None, "?", "String"):
        return
    if not primitives.is_active(name):
        return
    if (
        is_dynamic_array(t)
        or (array_dims(t) if is_fixed_array(t) else None)
        or is_sso_array(t)
        or _written_is_storage(obj)
    ):
        return
    if ces._ces:
        ces._ces.report_fatal(8008, source_file, getattr(expr, "line", 0) or 0, 0)
    raise ValueError(
        f"[E8008] String method `{expr.method}` called on a non-String value of type `{name}`."
    )


def _check_non_object_field(expr: FieldAccess, expr_types: dict, source_file: str = "") -> None:
    """Does:    refuses a field access (`obj.field`) on a primitive SCALAR value: numbers,
             booleans and chars carry no fields.
    When:    _walk_expr, at every FieldAccess.
    Expects: expr: the FieldAccess. expr_types: the resolved expression-type table.
             source_file: the file reported against.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a SELF receiver, an unknown or `?` type, a value-class-backed
             primitive (`number`/`complex`, whose backing class carries the kernel's
             fields), an array-like shape (open `T[]`, fixed `T[N]`, SSO `T[N+]`, storage
             form, N-D) and a receiver that is no active primitive (an enum case
             passes here).
    Errors:  E2024, fatal, so the build fails; without a diagnostic engine, ValueError
             carrying the E2024 message.
    """
    obj = expr.obj
    if isinstance(obj, SelfRef):
        return
    t = resolved_of(expr_types, obj)
    if t is None:
        return
    name = head_name(t)
    if name in (None, "?"):
        return
    # number/complex are value-class-backed: their backing class carries fields
    # (the tag/storage), accessed by the kernel's own methods. Exempt them from
    # the scalar-primitive field guard (sibling of the E2023 method exemption).
    if primitives.is_value_class_backed(name):
        return
    # Skip every array-like shape — they carry structured access.
    if (
        is_dynamic_array(t)
        or (array_dims(t) if is_fixed_array(t) else None)
        or is_sso_array(t)
        or _written_is_storage(obj)
        or is_ndarray(t)
    ):  # ND arrays carry .rank/.count
        return
    if not primitives.is_active(name):
        return
    if ces._ces:
        ces._ces.report_fatal(2024, source_file, getattr(expr, "line", 0) or 0, 0)
    raise ValueError(
        f"[E2024] Cannot access field `.{expr.field}` on a primitive value of type `{name}`."
    )


def _check_method_on_primitive(
    expr: MethodCallExpr, expr_types: dict, source_file: str = ""
) -> None:
    """Does:    refuses a method call on a primitive receiver.
    When:    _walk_expr, at every MethodCallExpr, after the String-method and print-arity
             checks.
    Expects: expr: the MethodCallExpr. expr_types: the resolved expression-type table.
             source_file: the file reported against when the call carries none.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a SELF receiver, an unknown or `?` type, `String` (a value
             type with a real method surface), `opaque` (the Part-G primitive that DOES
             expose `loaded`/`clone` and the `wrap`/`unwrap` dispatch), a value-class-backed
             primitive (`number`/`complex` carry kind(), equals(), arithmetic, isClose),
             an array-like shape, and a receiver that is neither an active primitive nor
             an UNSAFE handle.
    Errors:  E2023, fatal, so the build fails, at the call.

    Per I.D.i.a the primitives carry no methods: number, width and text conversions go through
    the `Convert` singleton, arithmetic and comparison through operators. The UNSAFE
    handle primitives (HANDLE / MUTEX / CONDVAR) are not in the primitive table but carry
    no methods either: a handle is stored, tested, cleared and handed to C, never
    dereferenced from Envzn (I.D). Before that arm the call reached emit as
    `native.length()`, which clang rejects. The sibling of the E2024 field-on-primitive
    guard.
    """
    obj = getattr(expr, "obj", None)
    if isinstance(obj, SelfRef):
        return
    t = resolved_of(expr_types, obj)
    if t is None:
        return
    name = head_name(t)
    if name in (None, "?", "String", "opaque"):
        return
    # number/complex are value-class-backed primitives: unlike bare scalars they
    # DO carry methods (kind(), equals(), arithmetic, isClose) — the sanctioned
    # design exception. A method call on one is legal (routes to the backing class).
    if primitives.is_value_class_backed(name):
        return
    if (
        is_dynamic_array(t)
        or (array_dims(t) if is_fixed_array(t) else None)
        or is_sso_array(t)
        or _written_is_storage(obj)
        or is_ndarray(t)
    ):  # ND arrays carry container methods
        return
    # The UNSAFE handle primitives (HANDLE / MUTEX / CONDVAR) are not in the
    # primitive table, so `is_active` misses them, and they carry no methods
    # either: a handle is stored, tested, cleared and handed to C, never
    # dereferenced from Envzn (I.D). Before this the call reached
    # emit as `native.length()`, which clang rejects.
    if not (primitives.is_active(name) or name in primitives.UNSAFE_PRIMITIVE_TYPES):
        return
    if ces._ces:
        # `expr` is the `.field` access on a primitive value.
        ces._ces.report_fatal(
            2023,
            file_of(expr) or source_file,
            getattr(expr, "line", 0) or 0,
            getattr(expr, "col", 0) or 0,
            at=expr,
        )


def _check_index_receiver(expr: IndexExpr, expr_types: dict, source_file: str = "") -> None:
    """Does:    refuses a subscript `obj[i]` on a scalar primitive.
    When:    _walk_expr, at every IndexExpr.
    Expects: expr: the IndexExpr. expr_types: the resolved expression-type table.
             source_file: the file reported against.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an unknown or `?` receiver type, an array-like shape (open,
             fixed, SSO, storage form), and a receiver that is no active primitive
             (String, Dictionary and classes carry structured indexing).
    Errors:  E2056, fatal, so the build fails.
    """
    t = resolved_of(expr_types, expr.obj)
    if t is None:
        return
    name = head_name(t)
    if name in (None, "?"):
        return
    if (
        is_dynamic_array(t)
        or (array_dims(t) if is_fixed_array(t) else None)
        or is_sso_array(t)
        or _written_is_storage(expr.obj)
    ):
        return
    if not primitives.is_active(name):
        return
    if ces._ces:
        ces._ces.report_fatal(2056, source_file, getattr(expr, "line", 0) or 0, 0)


# Built-in indexed SEQUENCE types (position-indexed, 0-based) — a negative literal
# subscript is statically out of range. A user class's `operator[]` is NOT here:
# its parameter is a KEY of arbitrary signed value (a dict key of -1 is valid).
_NEG_INDEX_SEQUENCE_NAMES = frozenset(
    {
        "Array",
        "String",
        "StringView",
        "ByteBuffer",
        "ByteBufferView",
        "DynamicString",
        "DynamicByteBuffer",
    }
)


def _check_negative_index(expr: IndexExpr, expr_types: dict, source_file: str = "") -> None:
    """Does:    refuses a statically negative literal subscript (`arr[-1]`) on a GENUINE
             indexed sequence.
    When:    _walk_expr, at every IndexExpr; tests/test_templates_m2_sites.py.
    Expects: expr: the IndexExpr. expr_types: the resolved expression-type table.
             source_file: the file reported against.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no diagnostic engine is installed, when the index is not a
             unary minus on an integer literal, when the receiver type is unknown, and
             for any receiver that is not a sequence: a class's user `operator[]` takes a
             KEY, and a signed dict key of -1 is valid.
    Errors:  E5018, fatal, so the build fails, on a raw, fixed, SSO or storage-form array
             or on `Array`, `String`, `StringView`, `ByteBuffer`, `ByteBufferView`,
             `DynamicString` or `DynamicByteBuffer` (an instance by its template, M2).

    Moved here from the parser, which had no receiver type and so false-positived on dict
    subscripts.
    """
    if not ces._ces:
        return
    idx = getattr(expr, "index", None)
    if not (
        isinstance(idx, UnaryExpr)
        and idx.op == "-"
        and isinstance(getattr(idx, "expr", None), INTEGER_LITERALS)
    ):
        return
    t = resolved_of(expr_types, expr.obj)
    if t is None:
        return
    is_sequence = (
        is_dynamic_array(t)
        or (array_dims(t) if is_fixed_array(t) else None)
        or is_sso_array(t)
        or _written_is_storage(expr.obj)
        or template_uses.head(t) in _NEG_INDEX_SEQUENCE_NAMES
    )  # M2
    if is_sequence:
        ces._ces.report_fatal(
            5018, source_file, getattr(expr, "line", 0) or getattr(expr.obj, "line", 0) or 0, 0
        )


def _resolve_super_init(
    stmt: SuperInitStmt, cls, expr_types, classes_by_name, src: str = "", hier=None
) -> None:
    """Does:    records the parent INIT that `SUPER(args)` resolves to, as
             `resolved_init_params`: the same overload decision a CREATE records.
    When:    _walk_stmt, at every SuperInitStmt, so build_ir stamps `IrSuperInit.target`.
    Expects: stmt: the SuperInitStmt. cls: the enclosing class, or None. expr_types: the
             resolved expression-type table. classes_by_name: the class table (all
             classes, dependencies included). src: the file reported against. hier: the
             type hierarchy, or None.
    Returns: nothing.
    Mutates: stmt.resolved_init_params: the chosen INIT's parameter types, or () for a
             parent without INIT reached by `SUPER()`; vouches SUPER_INIT_RESOLVED in
             those two cases, where owed.
    Fails:   records nothing when cls is None, the class has no parent, the parent's
             declaration is not found, or the resolver reports an outcome it cannot
             decide; the target then stays unstated and no reader may guess it.
    Errors:  E6098, through _report_super_mismatch (an error, so the build fails; the walk
             goes on): a parent without INIT given arguments, a lone INIT whose argument
             does not fit (at that argument), no INIT that takes the arguments, or more
             than one.

    The candidates are the IMMEDIATE parent's OWN INITs and nothing above it: `SUPER`
    names the parent, never a grandparent. The callee index merges the
    EXTENDS chain into each class's INIT bucket, so asking it here made a correct
    `SUPER(message)` AMBIGUOUS wherever parent and grandparent both take a String
    (OutOfMemoryError -> ResourceExhaustedError -> Error). The parent is looked up as
    written first (a template instance's own name, whose INITs are substituted), a
    qualified parent in its own module, then by its bare name. A
    lone INIT resolves on arity alone, so its arguments are checked separately (check (c):
    SUPER lowers to a call of the parent's INIT helper, where `SUPER(TRUE)` against
    INIT(int64) would widen silently). Without E6098, C++ would choose the base constructor
    in the initializer list, so that call would build and the bool would widen.
    """
    if cls is None:
        return
    parent = class_parent_ref(cls)
    if parent is None:
        return
    # The parent as written first: in a template INSTANCE it is the instance's
    # own name (`ENVZN:Array[ENVZN:DataValueFrame]`), whose INITs are already
    # substituted. Then the qualified template without its arguments
    # (`ENVZN::Array<T>` -> `ENVZN::Array`, the key a dependency's class is
    # indexed under), so a module-qualified base is never answered by a local
    # class of the same bare name. Then the bare name (`Array<T>` -> `Array`).
    written = render_edge(parent)
    bare = parent.name
    table = classes_by_name or {}
    # A qualified parent is its module's class; the joined
    # spelling is no table key. An unqualified one tries its written form first —
    # an instance's whole name — then its bare name.
    if getattr(parent, "namespace", None) and hasattr(table, "declared_by"):
        pdecl = table.declared_by(bare, parent.namespace) or table.get(bare)
    else:
        pdecl = table.get(written) or table.get(bare)
    if pdecl is None:
        return
    from compiler.analyze.support import Resolution, _all_inits, call_arg_types
    from compiler.common.overload_resolution import resolve_overload_strict

    cands = _all_inits(pdecl)
    args = list(getattr(stmt, "args", None) or [])
    if not cands:
        # A parent with no INIT is default-constructed: only `SUPER()` reaches it.
        if not args:
            stmt.resolved_init_params = ()
            _vouch_claim(stmt, "SUPER_INIT_RESOLVED")  # the parent's default INIT
        else:
            _report_super_mismatch(
                stmt, cls, pdecl, cands, "declares no INIT, so only `SUPER()` reaches it", src
            )
        return
    parent_scope = tuple(sorted(_parameter_names(pdecl)))
    decl, why = resolve_overload_strict(
        cands,
        call_arg_types(stmt, expr_types or {}),
        args,
        frozenset(getattr(pdecl, "type_params", None) or ()),
        resolve=lambda type_ref: _declared(type_ref, parent_scope),
    )
    if why is Resolution.RESOLVED and decl is not None:
        # A lone INIT resolves on arity alone; whether the arguments FIT it is
        # check (c), as for a CREATE (SUPER lowers to a call of the parent's
        # INIT helper, where `SUPER(TRUE)` against INIT(int64) would widen
        # silently).
        unfit = _first_unfit_argument(
            args,
            list(getattr(decl, "params", None) or ()),
            expr_types,
            hier,
            frozenset(getattr(pdecl, "type_params", None) or ()),
        )
        if unfit is not None:
            i, arg, src_t, dst = unfit
            _report_super_mismatch(
                stmt,
                cls,
                pdecl,
                cands,
                "has no INIT that takes "
                f"these arguments: argument #{i + 1} is `{head_name(src_t)}`, "
                f"and the INIT it matches takes `{head_name(dst)}`",
                src,
                at=arg,
            )
            return
        stmt.resolved_init_params = tuple(
            getattr(p, "type", None) for p in (getattr(decl, "params", None) or ())
        )
        _vouch_claim(stmt, "SUPER_INIT_RESOLVED")  # exactly one INIT, and it fits
    elif why in (Resolution.WRONG_ARITY, Resolution.NO_MATCH):
        # E6098 — until now C++ chose the base constructor in the initializer
        # list, so `SUPER(TRUE)` against INIT(int64) built, the bool widened.
        _report_super_mismatch(
            stmt, cls, pdecl, cands, "has no INIT that takes these arguments", src
        )
    elif why is Resolution.AMBIGUOUS:
        _report_super_mismatch(
            stmt, cls, pdecl, cands, "has more than one INIT that takes these arguments", src
        )


def _report_super_mismatch(stmt, cls, pdecl, cands, why_text: str, src: str, at=None) -> None:
    """Does:    reports a SUPER call no parent INIT takes, naming the parent's own INITs so the
             developer sees what SUPER can reach.
    When:    _resolve_super_init, on each refusal.
    Expects: stmt: the SuperInitStmt. cls: the enclosing class. pdecl: the parent class
             declaration. cands: the parent's INITs. why_text: the clause completing
             "which ...". src: the file reported against when no node carries one. at:
             the node to point at (an argument), or None for the statement.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no diagnostic engine is installed.
    Errors:  E6098, an error, so the build fails, with the INIT list as its detail (spans
             protocol); the RecoverableError it raises below the cap is caught here, so the
             walk goes on.
    """
    if not ces._ces:
        return
    from compiler.common.ces import RecoverableError

    def _sig(ii):
        """Does:    renders one INIT's signature for the E6098 detail, `INIT(type name, ...)`.
        When:    _report_super_mismatch, for each candidate.
        Expects: ii: an INIT declaration.
        Returns: the text; `?` for a parameter whose type has no name.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (
            "INIT("
            + ", ".join(
                f"{getattr(getattr(p, 'type', None), 'name', '?')} {getattr(p, 'name', '')}".strip()
                for p in (getattr(ii, "params", None) or ())
            )
            + ")"
        )

    sigs = ", ".join(_sig(ii) for ii in cands) or "none"
    parent = getattr(pdecl, "name", "the parent")
    detail = (
        f"`SUPER` in `{getattr(cls, 'name', '?')}` calls an INIT of its immediate "
        f"parent `{parent}`, which {why_text}. Its INITs: {sigs}."
    )
    try:
        node = at if at is not None else stmt
        ces._ces.report_error(
            6098,
            file_of(node) or file_of(stmt) or src,
            getattr(node, "line", 0) or getattr(stmt, "line", 0) or 0,
            getattr(node, "col", 0) or 0,
            detail=detail,
            at=node,
        )
    except RecoverableError:
        pass


def _first_unfit_argument(args, params, expr_types, hier, type_params):
    """Does:    finds the first argument that may not land in its parameter of a RESOLVED
             signature: the argument-fit half of a call (check (c)), shared by CREATE and
             SUPER.
    When:    _resolve_super_init and _check_create_args, once a signature is chosen: a lone
             candidate resolves on arity alone, so whether its arguments fit is asked here.
    Expects: args: the argument expressions. params: the signature's parameters.
             expr_types: the resolved expression-type table, or None. hier: the type
             hierarchy, or None. type_params: the type-parameter names bound by the
             callee's class.
    Returns: (index, argument, its type, the parameter's type) for the first argument
             that fails, else None.
    Mutates: nothing.
    Fails:   stops at the first variadic parameter and at arguments past the parameter
             list; skips an argument whose type or parameter type is unresolved (an
             unbound type parameter is not a type).
    Errors:  never.

    BOTH questions are asked, as at the FFI boundary: `_conversion_is_implicit` owns width
    (and the literal and provably-safe carve-outs the language already grants, so `CREATE
    Widget(7)` stays legal against an int32 parameter), and `slot_kind_fits` owns whether
    the value may land in that slot at all; the second is what sees `String -> int32`,
    which is no narrowing and so invisible to the first.
    """
    from compiler.analyze.support import slot_kind_fits

    for i, a in enumerate(args):
        if i >= len(params):
            break
        p = params[i]
        if getattr(p, "variadic", False):
            break
        dst = _declared(getattr(p, "type", None), tuple(sorted(type_params)))
        src_t = resolved_of(expr_types or {}, a)
        if dst is None or src_t is None:
            continue
        if _conversion_is_implicit(src_t, dst, a, expr_types or {}) and slot_kind_fits(
            src_t, dst, hier, type_params
        ):
            continue
        return i, a, src_t, dst
    return None


def _first_refused_argument(args, params, expr_types, hier, type_params):
    """Does:    finds the first argument the admission rule definitely REFUSES in its
             parameter.
    When:    _check_create_args, when several same-arity INITs exist and none matched,
             asking each candidate whether it refuses an argument.
    Expects: args: the argument expressions. params: one candidate's parameters.
             expr_types: the resolved expression-type table, or None. hier: the type
             hierarchy, or None. type_params: the type-parameter names bound by the
             callee's class.
    Returns: (index, argument) for the first refused argument, else None. A scalar into
             an array-like parameter is refused.
    Mutates: nothing.
    Fails:   None at the first variadic parameter; an argument whose type or parameter
             type is not proven is skipped, so an argument the rule declines to judge
             never blames a candidate.
    Errors:  never.

    Stricter than `_first_unfit_argument`, whose width question lets a literal adopt an
    array parameter's ELEMENT type (`5` into `REFERENCE char32[]`): only proven types and
    a REFUSED verdict count. The admission rule reads an array by its element's name, so a
    literal was admitted into `REFERENCE char32[]` as though it were a `char32`:
    `CREATE String(5)` fitted no INIT and reached clang.
    """
    from compiler.analyze.acceptance.proof import is_proven
    from compiler.analyze.support import SlotVerdict, slot_verdict

    for i, (a, p) in enumerate(zip(args, params)):
        if getattr(p, "variadic", False):
            return None
        dst = _declared(getattr(p, "type", None), tuple(sorted(type_params)))
        src_t = resolved_of(expr_types or {}, a)
        if not (is_proven(src_t) and is_proven(dst)):
            continue
        if is_array_like(dst) and not is_array_like(src_t):
            # A scalar never lands in an array slot. The admission rule reads an
            # array by its element's name, so a LITERAL, which adopts any slot of
            # its kind, was admitted into `REFERENCE char32[]` as though it were a
            # `char32`: `CREATE String(5)` fitted no INIT and reached clang.
            return i, a
        if slot_verdict(src_t, dst, hier, type_params, expr=a) is SlotVerdict.REFUSED:
            return i, a
    return None


def _all_arguments_admitted(args, params, expr_types, hier, type_params) -> bool:
    """Does:    tests whether every argument is proven to land in its parameter:
             `_first_unfit_argument`'s positive branch, strictly.
    When:    _check_create_args, deciding whether to vouch CREATE_ARGS_CONVERT.
    Expects: args: the argument expressions. params: the chosen signature's parameters.
             expr_types: the resolved expression-type table, or None. hier: the type
             hierarchy, or None. type_params: the type-parameter names bound by the
             callee's class.
    Returns: True when the counts match, no parameter is variadic, every argument and
             parameter type is proven, and each argument passes the width question
             (`_conversion_is_implicit`) and is ADMITTED by `slot_verdict`; else False.
    Mutates: nothing.
    Fails:   False for anything the fit check would skip (an untyped argument, a
             parameter typed by an unbound type parameter, a variadic tail): it is not
             judged, so it proves nothing.
    Errors:  never.
    """
    from compiler.analyze.acceptance.proof import is_proven
    from compiler.analyze.support import SlotVerdict, slot_verdict

    if len(args) != len(params):
        return False
    for a, p in zip(args, params):
        if getattr(p, "variadic", False):
            return False
        dst = _declared(getattr(p, "type", None), tuple(sorted(type_params)))
        src_t = resolved_of(expr_types or {}, a)
        if not (is_proven(src_t) and is_proven(dst)):
            return False
        if not (
            _conversion_is_implicit(src_t, dst, a, expr_types or {})
            and slot_verdict(src_t, dst, hier, type_params, expr=a) is SlotVerdict.ADMITTED
        ):
            return False
    return True


def _vouch_create_init(
    expr: CreateExpr, cname, why, callee_index, Resolution, signature=None
) -> None:
    """Does:    vouches the positive branches of a CREATE's INIT resolution.
    When:    _check_create_args, after resolving a CreateExpr, with or without a
             diagnostic engine.
    Expects: expr: the CreateExpr. cname: the callee-index key of its class. why: the
             resolver's Resolution. callee_index: the program's callee index. Resolution:
             the Resolution enum. signature: the resolved signature, or None.
    Returns: nothing.
    Mutates: vouches CREATE_INIT_RESOLVED when the resolver chose exactly one INIT, or the
             class declares none and the CREATE passes nothing (the implicit default
             construction this check never judges). For a STRUCT, which is built from its
             field list and which the resolver answers RESOLVED for any count, only when
             nothing is passed or the count is the field count, and CREATE_ARGS_CONVERT
             too when nothing is passed. CREATE_ARGS_CONVERT for the implicit default
             construction, where owed.
    Fails:   vouches nothing on any other outcome.
    Errors:  never.
    """
    from compiler.analyze.acceptance.obligations import CREATE_INIT_RESOLVED
    from compiler.analyze.acceptance.proof import vouch

    declares_init = bool((callee_index.get(cname, {}) or {}).get("INIT"))
    if why is Resolution.RESOLVED and getattr(signature, "origin", "") == "struct-aggregate":
        if not expr.args or len(expr.args) == len(getattr(signature, "params", None) or ()):
            vouch(_program, expr, CREATE_INIT_RESOLVED, "expr_diagnostics")
        if not expr.args:
            # A STRUCT built with nothing passed (every field at its default): no
            # argument has a field to convert into.
            from compiler.analyze.acceptance.obligations import CREATE_ARGS_CONVERT

            vouch(_program, expr, CREATE_ARGS_CONVERT, "expr_diagnostics")
        return
    if why is Resolution.RESOLVED or (not declares_init and not expr.args):
        vouch(_program, expr, CREATE_INIT_RESOLVED, "expr_diagnostics")
    ledger = getattr(_program, "verdict_ledger", None)
    if (
        not declares_init
        and not expr.args
        and ledger is not None
        and ledger.has_entry(expr)
        and ledger.entry_of(expr).owes("CREATE_ARGS_CONVERT")
    ):
        # The implicit default construction passes nothing, so no argument has a
        # parameter to convert into.
        from compiler.analyze.acceptance.obligations import CREATE_ARGS_CONVERT

        vouch(_program, expr, CREATE_ARGS_CONVERT, "expr_diagnostics")


def _check_create_args(
    expr: CreateExpr | PanicStmt,
    local_classes: dict,
    expr_types: dict | None = None,
    src: str = "",
    callee_index=None,
    hier=None,
) -> None:
    """Does:    resolves a CREATE's (or a `PANIC Cls(args)`'s) INIT and checks its arguments:
             the count must match an INIT and each argument must fit its parameter.
    When:    _walk_expr, at every CreateExpr; _walk_stmt, at every PanicStmt (a PANIC
             builds its error with an INIT, as a CREATE does).
    Expects: expr: the CreateExpr or PanicStmt. local_classes: the module's own classes
             by name; unused since M4. expr_types: the resolved expression-type table, or
             None. src: the file reported against when the node carries none.
             callee_index: the program's callee index, or None. hier: the type
             hierarchy, or None.
    Returns: nothing.
    Mutates: expr.resolved_init_params on a genuine RESOLVED to a declared INIT (build_ir
             lowers it onto `IrCreate.init_params`; coerce_pass, normalize_arg_ops and the
             emitter read it instead of ranking the same-arity INITs again; fallback
             census). Vouches CREATE_INIT_RESOLVED and CREATE_ARGS_CONVERT on a
             handle format argument (no INIT), through _vouch_create_init, and when every
             argument is admitted.
    Fails:   does nothing when callee_index is None or the class name is unset (a
             shortcut CREATE the parser never filled); records but reports nothing
             without a diagnostic engine. Silent on no INIT at all (implicit default
             construction), a variadic INIT (open arity), and several same-arity INITs
             that do not all refuse an argument.
    Errors:  all fatal, so the build fails. E2057 when the count matches no INIT
             (WRONG_ARITY), or a STRUCT is given a count other than its field count
             (`Pair(1, 2, 3)` would reach clang as "excess elements in struct
             initializer"). E2074 at the argument that does not fit the one INIT
             resolved or the one same-arity INIT, at an argument whose type is a parent of
             the type a same-arity INIT takes at that position (an implicit downcast),
             and when every same-arity INIT refuses an argument (at it when all blame the
             same one, else at the CREATE).

    `CREATE Foo(args)` resolves to an INIT declaration and is a call site like any other, so
    it asks the same resolver every other call site asks — for any class, not only those in
    `local_classes`, and for a QUALIFIED head (`dep::Type`) too. A format argument's literal
    is resolved by its own default kind. A constructor's argument mismatch has its own code
    because a constructor is where a class's invariants are established; unchecked,
    `CREATE Widget(s)` against `INIT(int32 n)` would reach clang as `no matching
    constructor`. The rule is `slot_fits`
    plus width, not `_conversion_is_implicit` alone, which says True for `String -> int32`.
    NO_MATCH with one same-arity INIT is still checkable: `CREATE
    DataValue(.items)` against six INITs, and `CREATE String(units)` with a `char8[]` fits
    neither `INIT(REFERENCE char32[])` nor `INIT(REFERENCE String)`. An unbound type
    parameter is not a type: `CREATE Box[int32](42)` against `INIT(T value)` is UNDECIDABLE
    until monomorphization binds it.
    """
    # The overload DECISION is recorded with or without a diagnostic engine; only
    # the reporting below needs one (a harness built without it used to leave
    # every CREATE undecided).
    if callee_index is None:
        return
    if getattr(expr, "format_object", False):
        # A handle format argument: IrFormatObject, no INIT (format_calls) — so no
        # INIT is owed a resolution. The positive branch.
        if isinstance(expr, CreateExpr):
            from compiler.analyze.acceptance.obligations import (
                CREATE_ARGS_CONVERT,
                CREATE_INIT_RESOLVED,
            )
            from compiler.analyze.acceptance.proof import vouch

            vouch(_program, expr, CREATE_INIT_RESOLVED, "expr_diagnostics")
            # Its arguments land in no INIT parameter: they are the format's own,
            # judged by the format claims.
            vouch(_program, expr, CREATE_ARGS_CONVERT, "expr_diagnostics")
        return
    from compiler.analyze.support import (
        Resolution,
        call_arg_types,
        resolve_callee,
    )

    # The target as the callee index keys it — `(name, module)` when qualified,
    # else the bare name; a PanicStmt (the other node
    # this check serves) stores its qualifier apart the same way.
    if not expr.class_name:
        return
    cname = (expr.class_name, expr.class_namespace) if expr.class_namespace else expr.class_name
    arg_exprs = list(getattr(expr, "args", None) or [])
    if getattr(expr, "format_arg", False):
        # A format argument's literal is its own default kind — int64, float64,
        # a bit pattern's binary — not the narrowest INIT it fits (design item
        # 12): resolved by its type alone, the literal matches that INIT exactly.
        from compiler.common.overload_resolution import is_literal_argument

        arg_exprs = [None if is_literal_argument(a) else a for a in arg_exprs]
    _sig, why = resolve_callee(
        callee_index, cname, "INIT", call_arg_types(expr, expr_types or {}), arg_exprs
    )
    # The overload decision, recorded where it is made. build_ir lowers it onto
    # `IrCreate.init_params`; coerce_pass, normalize_arg_ops and the emitter read it
    # instead of each ranking the same-arity INITs again (fallback census).
    # Only a genuine RESOLVED — the NO_MATCH rescue below exists to EXPLAIN an
    # error, not to choose a constructor.
    if (
        isinstance(expr, (CreateExpr, PanicStmt))
        and why is Resolution.RESOLVED
        and _sig is not None
        and getattr(_sig, "origin", "") == "init"
        and _sig.decl is not None
    ):
        # A PANIC builds its error with an INIT exactly as a CREATE does, so it keeps
        # the same decision (translate request panic_init_symbol).
        expr.resolved_init_params = tuple(
            getattr(p, "type", None) for p in (getattr(_sig.decl, "params", None) or ())
        )
    if isinstance(expr, CreateExpr):
        _vouch_create_init(expr, cname, why, callee_index, Resolution, _sig)
    if not ces._ces:
        return
    # a STRUCT is built from its field list, and the resolver answers
    # RESOLVED for any argument count — so `Pair(1, 2, 3)` against two fields
    # reached clang as "excess elements in struct initializer". The count is the
    # field count, or none at all (a zero-initialized STRUCT), or it matches no INIT.
    _given = len(getattr(expr, "args", None) or [])
    if (
        why is Resolution.RESOLVED
        and getattr(_sig, "origin", "") == "struct-aggregate"
        and _given
        and _given != len(getattr(_sig, "params", None) or ())
    ):
        ces._ces.report_fatal(
            2057,
            getattr(expr, "source_file", "") or src or "",
            getattr(expr, "line", 0) or 0,
            getattr(expr, "col", 0) or 0,
            at=expr,
        )
        return
    # A CONSTRUCTOR is a call site, and its arguments are checked like any
    # other — but reported under their OWN code. A constructor is not just
    # another method: it is the one place a class's invariants are established,
    # so an argument landing in the wrong INIT parameter is worth naming as such
    # rather than folding into the general conversion diagnostic. Unchecked,
    # `CREATE Widget(s)` against `INIT(int32 n)` would reach clang as `no matching
    # constructor`.
    #
    # The rule is `slot_fits` — exact type, else an inherited or implemented
    # supertype, else a widening the analyzer already admits — the same predicate
    # the destructure, pipe-slot and lambda checks ask. NOT
    # `_conversion_is_implicit`, which answers only whether a conversion loses
    # information and so says True for `String -> int32`: a cross-KIND landing is
    # not a narrowing, which is exactly why it saw nothing here.
    # NO_MATCH WITH ONE SAME-ARITY INIT IS STILL CHECKABLE.
    #
    # The gate below is `RESOLVED`, so when overload resolution FAILS the check
    # that exists to explain the failure never runs. That is backwards for the
    # case it was built for: `CREATE Sink(a)` fired E2074 because `Sink` declares
    # ONE init and resolution succeeded on arity, while `CREATE DataValue(.items)`
    # — six inits, one per kind, none accepting `Array[DataValue]` — resolved to
    # NO_MATCH and was waved through to clang as "no matching constructor".
    #
    # When exactly ONE candidate has the right ARITY there is no ambiguity about
    # which INIT was meant, so resolution's failure IS the diagnosis and the
    # per-parameter comparison below can name the offending argument. Several
    # same-arity candidates stay silent — picking one to blame would be a guess.
    if why is not Resolution.RESOLVED and _sig is None and callee_index is not None:
        _cands = [
            d
            for d in ((callee_index.get(cname, {}) or {}).get("INIT", []))
            if (len(getattr(d, "params", None) or []) == len(getattr(expr, "args", None) or []))
        ]
        if len(_cands) == 1:
            _sig, why = _cands[0], Resolution.RESOLVED
        elif _cands:
            # SEVERAL same-arity INITs and none matched. Naming one to blame
            # would be a guess — EXCEPT for a DOWNCAST, which is illegal against
            # every candidate at once and so needs no choice between them:
            #
            #   INTERNAL Array[DataValue] items          (DataValueFrame)
            #   CREATE DataValue(.items)                 -> INIT(OrderedArray[DataValue])
            #
            # `Array` is the PARENT of `OrderedArray`, so the store narrows. Six
            # inits, one per kind, none accepting an `Array` — resolution said
            # NO_MATCH, the RESOLVED-gated check below never ran, and clang
            # reported "no matching constructor" from inside a template.
            _h = getattr(hier, "class_is_or_extends", None)
            _ats = call_arg_types(expr, expr_types or {})
            if _h is not None:
                for _i, _at in enumerate(_ats):
                    _an = head_name(_at)
                    if not _an:
                        continue
                    _pns = {
                        getattr(
                            getattr((getattr(d, "params", None) or [None])[_i], "type", None),
                            "name",
                            None,
                        )
                        for d in _cands
                        if _i < len(getattr(d, "params", None) or [])
                    }
                    _narrowing = [pn for pn in _pns if pn and pn != _an and _h(pn, _an)]
                    if _narrowing:
                        _arg = (getattr(expr, "args", None) or [None] * (_i + 1))[_i]
                        ces._ces.report_fatal(
                            2074,
                            file_of(_arg) or getattr(expr, "source_file", "") or src or "",
                            getattr(_arg, "line", 0) or getattr(expr, "line", 0) or 0,
                            getattr(_arg, "col", 0) or 0,
                            detail=(
                                f"argument #{_i + 1} is `{_an}`; "
                                f"`{expr.qualified_class_name}`'s INIT takes `{_narrowing[0]}`, which is "
                                f"NARROWER — an implicit downcast"
                            ),
                            at=_arg or expr,
                        )
                        return
            # EVERY same-arity INIT refuses an argument — no choice is needed to
            # say the CREATE is wrong. `CREATE String(units)` with a `char8[]`
            # meets `INIT(REFERENCE char32[])` and `INIT(REFERENCE String)` and fits
            # neither, and reached clang as "no matching function for call to
            # `_ev_init`". When all candidates blame the SAME argument
            # the caret goes there; otherwise it covers the whole CREATE.
            from compiler.analyze.support import _TYPE_PARAMS_KEY as _TPK

            _tpc = frozenset((callee_index or {}).get(cname, {}).get(_TPK) or ())
            _unfits = [
                _first_refused_argument(
                    getattr(expr, "args", None) or [],
                    list(getattr(d, "params", None) or ()),
                    expr_types,
                    hier,
                    _tpc,
                )
                for d in _cands
            ]
            if all(u is not None for u in _unfits):
                _idx = {u[0] for u in _unfits}
                _blame = _unfits[0][1] if len(_idx) == 1 else expr
                ces._ces.report_fatal(
                    2074,
                    getattr(expr, "source_file", "") or src or "",
                    getattr(_blame, "line", 0) or getattr(expr, "line", 0) or 0,
                    getattr(_blame, "col", 0) or 0,
                    detail=(
                        f"no INIT of `{expr.qualified_class_name}` with "
                        f"{len(_cands[0].params or [])} parameter(s) accepts "
                        f"these arguments"
                    ),
                    at=_blame,
                )
                return
    if why is Resolution.RESOLVED and _sig is not None:
        from compiler.analyze.support import _TYPE_PARAMS_KEY

        _ps = list(getattr(_sig, "params", None) or ())
        # An unbound TYPE PARAMETER is not a type. `CREATE Box[int32](42)`
        # resolves to `INIT(T value)`, and comparing the literal against the
        # SPELLING `T` can never match — every correct generic construction in
        # the tree would be rejected. Same rule as everywhere else: templates are
        # UNDECIDABLE until monomorphization binds them.
        _tp = frozenset((callee_index or {}).get(cname, {}).get(_TYPE_PARAMS_KEY) or ())
        _unfit = _first_unfit_argument(
            getattr(expr, "args", None) or [], _ps, expr_types, hier, _tp
        )
        if _unfit is not None:
            _a = _unfit[1]
            # `at=_a` — the remedy wraps the ARGUMENT, so the span holds the
            # expression the fix replaces, not the whole CREATE.
            ces._ces.report_fatal(
                2074,
                getattr(expr, "source_file", "") or src or "",
                getattr(_a, "line", 0) or getattr(expr, "line", 0) or 0,
                getattr(_a, "col", 0) or 0,
                at=_a,
            )
            return
        if isinstance(expr, CreateExpr) and _all_arguments_admitted(
            getattr(expr, "args", None) or [], _ps, expr_types, hier, _tp
        ):
            from compiler.analyze.acceptance.obligations import CREATE_ARGS_CONVERT
            from compiler.analyze.acceptance.proof import vouch

            vouch(_program, expr, CREATE_ARGS_CONVERT, "expr_diagnostics")
    if why is not Resolution.WRONG_ARITY:
        return
    inits = list((callee_index.get(cname, {}) or {}).get("INIT", []) or [])
    for ii in inits:
        if any(getattr(p, "variadic", False) for p in (getattr(ii, "params", []) or [])):
            return  # open arity — the resolver should not have said
    if not inits:
        return
    ces._ces.report_fatal(
        2057,
        getattr(expr, "source_file", "") or src or "",
        getattr(expr, "line", 0) or 0,
        getattr(expr, "col", 0) or 0,
        at=expr,
    )


def _check_method_call_args(
    expr: MethodCallExpr, expr_types: dict, local_classes: dict, callee_index=None
) -> None:
    """Does:    refuses a method call whose argument count matches no method of that name on
             the receiver's type.
    When:    _walk_expr, at every MethodCallExpr.
    Expects: expr: the MethodCallExpr. expr_types: the resolved expression-type table.
             local_classes: the module's own classes by name; unused since M3.
             callee_index: the program's callee index, or None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no diagnostic engine is installed, callee_index is None,
             the call has no method name, the receiver has no type key or is an array,
             the resolver answers anything but WRONG_ARITY, or a candidate is variadic
             (open arity).
    Errors:  E7018, fatal, so the build fails, at the call, with situation `too_few`,
             `too_many` or `count_mismatch` (a count in an overload gap).

    M3 of the merge back into the main flow. This used to read `local_classes` directly
    and fire only when the receiver typed to a LOCAL class with the method declared
    DIRECTLY on it; inherited, interface, kernel and cross-module callees were skipped as
    uncertain. The universal resolver walks the EXTENDS chain and indexes dependencies,
    PRIMITIVE blocks and FOREIGN binds, so `WRONG_ARITY` is now a decided answer:
    candidates of that name EXIST and NONE takes this many arguments. It still never fires
    on uncertainty; what changed is how much is now certain.
    """
    if not ces._ces or callee_index is None:
        return
    from compiler.analyze.support import (
        Resolution,
        home_of,
        receiver_type_key,
        call_arg_types,
        resolve_callee,
        ARRAY_RECEIVER,
    )

    name = getattr(expr, "method", None)
    if not name:
        return
    owner = receiver_type_key(expr, expr_types, home_of(callee_index))
    if owner is None or owner is ARRAY_RECEIVER:
        return
    _sig, why = resolve_callee(
        callee_index,
        owner,
        name,
        call_arg_types(expr, expr_types),
        list(getattr(expr, "args", None) or []),
    )
    if why is not Resolution.WRONG_ARITY:
        return
    # Re-derive the situation word from the candidate arities for the message.
    cands = [d for d in (callee_index.get(owner, {}) or {}).get(name, []) or []]
    arities = []
    for m in cands:
        params = getattr(m, "params", []) or []
        if any(getattr(p, "variadic", False) for p in params):
            return  # open arity — the resolver should not have said
        arities.append(len(params))
    if not arities:
        return
    n = len(getattr(expr, "args", None) or [])
    if n < min(arities):
        situation = "too_few"
    elif n > max(arities):
        situation = "too_many"
    else:
        situation = "count_mismatch"  # arity falls in an overload gap
    ces._ces.report_fatal(
        7018,
        getattr(expr, "source_file", "") or "",
        getattr(expr, "line", 0) or 0,
        getattr(expr, "col", 0) or 0,
        at=expr,
        situation=situation,
    )
    return


def _check_method_arg_kinds(expr: MethodCallExpr, expr_types: dict, local_classes: dict) -> None:
    """Does:    refuses an argument whose type KIND (String, primitive, class) differs from
             its parameter's, when exactly one overload has the call's arity.
    When:    _walk_expr, at every MethodCallExpr, after the collection-append check.
    Expects: expr: the MethodCallExpr. expr_types: the resolved expression-type table.
             local_classes: the module's own classes by name.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no diagnostic engine is installed, the receiver's type is
             unknown, `?` or an array, the receiver is not a local class, the class
             declares no method of that name, or not exactly one overload has the arity.
             Skips a parameter typed by a class or method type parameter (3C.0), an
             array or unresolved parameter, an unknown or array argument, and a same-name
             pair; stops at a variadic parameter.
    Errors:  E2021, fatal, so the build fails, at the first mismatching argument.

    Split out of `_check_method_call_args` by M3, which moved the ARITY half onto the
    universal resolver; behaviour is unchanged. CONSERVATIVE, mirroring E2017/E2025, so
    primitive-to-primitive widening and class-to-class dispatch never fire (the E6009
    false-positive lesson: the kernel is all generics). It is a candidate for retirement:
    check (c) in `_check_arg_coercion` subsumes it with a strictly stronger rule, and
    retiring it means migrating its TWO battery cases, which is M6's job.
    """
    if not ces._ces:
        return
    recv = getattr(expr, "obj", None)
    if recv is None:
        return
    rt = resolved_of(expr_types, recv)
    if rt is None:
        return
    rname = head_name(rt)
    if rname in (None, "?") or is_dynamic_array(rt):
        return
    cls = local_classes.get(rname)
    if cls is None:
        return
    mname = getattr(expr, "method", None)
    if not mname:
        return
    matches = [m for m in (getattr(cls, "methods", []) or []) if getattr(m, "name", None) == mname]
    if not matches:
        return
    n = len(getattr(expr, "args", None) or [])
    # E2021 — arity matches but an argument's type-KIND mismatches the param's.
    # CONSERVATIVE, mirroring E2017/E2025: fire ONLY on an "obviously wrong"
    # cross-kind mismatch (string / primitive / class), so primitive↔primitive
    # widening and class↔class inheritance/interface dispatch never fire. Extra
    # guards (the kernel is all generics — see the E6009 false-positive lesson):
    # a single matching overload only; skip generic (`type_params`), array, and
    # unresolved param/arg types. Without this an arg-type mismatch slips to a
    # raw clang reject (E9028).
    arity_matches = [m for m in matches if len(getattr(m, "params", []) or []) == n]
    if len(arity_matches) != 1:
        return  # overload ambiguity — the arg types disambiguate; skip
    chosen = arity_matches[0]
    # 3C.0: a param typed by the METHOD's own type parameter is just as
    # unjudgeable as one typed by the CLASS's — union both, or a generic method's
    # `T` param reads as a concrete class name and every call fires E2021.
    tparams = set(getattr(cls, "type_params", []) or []) | set(
        getattr(chosen, "type_params", []) or []
    )

    def _arg_kind(nm: "str | None") -> str:
        """Does:    classifies a type name as `string`, `primitive` or `class`.
        When:    _check_method_arg_kinds, for each argument and parameter.
        Expects: nm: a type name, or None.
        Returns: "string" for `String`; "primitive" for an active primitive; "class" for
                 anything else.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if nm == "String":
            return "string"
        if primitives.is_active(nm):
            return "primitive"
        return "class"

    for i, (arg, param) in enumerate(zip(getattr(expr, "args", []) or [], chosen.params)):
        # A VARIADIC param is not a kind to compare against, for the same reason
        # as in `_check_arg_coercion`: `("$1")->format(s)` boxes whatever it is
        # given into the `opaque[]` tail. Without this skip, `String.format`
        # called with exactly ONE String argument fired E2021 ("`String`,
        # expected `opaque`") — but only inside the kernel, the one module where
        # String is a local class, and never with two or more arguments, which
        # miss the single-arity match above.
        if getattr(param, "variadic", False):
            break
        pt = getattr(param, "type", None)
        pname = getattr(pt, "name", None) if pt is not None else None
        if pname in (None, "?") or pname in tparams or getattr(pt, "is_array", False):
            continue  # generic / array / unresolved param — can't judge kind
        at = resolved_of(expr_types, arg)
        aname = head_name(at) if at is not None else None
        if aname in (None, "?") or is_dynamic_array(at):
            continue
        if aname == pname:
            continue
        if _arg_kind(aname) != _arg_kind(pname):
            # `arg` IS the argument the detail names.
            ces._ces.report_fatal(
                2021,
                file_of(arg) or getattr(cls, "source_file", "") or "",
                getattr(arg, "line", 0) or getattr(expr, "line", 0) or 0,
                getattr(arg, "col", 0) or 0,
                at=arg,
                detail=f"argument {i + 1} of `{mname}` is `{aname}`, expected `{pname}`",
            )
            return


_ALWAYS_EQUAL_KINDS = frozenset(
    {
        "signed_int",
        "unsigned_int",
        "float",
        "char",
        "binary",
        "boolean",
        "number",
        "complex",
        "decimal",
    }
)  # the value classes define ==


def _check_array_equals_equatable(
    expr: "MethodCallExpr", expr_types: dict, classes_by_name: dict, source_file: str = ""
) -> None:
    """Does:    checks that `T[]->equals(other)` has an element type that can compare.
    When:    _walk_expr, at every MethodCallExpr.
    Expects: expr: the MethodCallExpr. expr_types: the resolved expression-type table.
             classes_by_name: the class table (all classes). source_file: the file
             reported against.
    Returns: nothing.
    Mutates: vouches ARRAY_EQUALS_EQUATABLE, where owed, for an element that is a number,
             code point, octet, boolean or value-class primitive (read from the primitive
             table) and for a class that IMPLEMENTS `Equatable` or `Comparable` (an
             instance edge by its template, M2).
    Fails:   does nothing when no diagnostic engine is installed, the method is not
             `equals`, or the receiver is no resolved dynamic array; any other non-class
             element (unresolved, a dependency type) is left alone.
    Errors:  E5026, fatal, so the build fails: for an element in the kernel's GROUP
             Incomparable (opaque, the UNSAFE handles; read from the staged kernel, so
             empty while the kernel itself builds), and for a class element that
             implements neither interface.

    Class and value-class elements compare element-wise through `->equals()`, so without
    Equatable the emitted call has no method (a clang reject); the Incomparable refusal
    keeps the comparison from reaching NativeArray.equals' UNREACHABLE! arm.
    `Comparable` counts because the kernel declares `INTERFACE Comparable[T] EXTENDS
    Equatable[T]`.
    """
    if not ces._ces or getattr(expr, "method", None) != "equals":
        return
    recv = getattr(expr, "obj", None)
    if recv is None:
        return
    rt = resolved_of(expr_types, recv)
    if rt is None or not is_dynamic_array(rt):
        return
    ename = head_name(rt)
    cls = classes_by_name.get(ename) if ename else None
    if cls is None:
        # A primitive element compares with `==` unless it is in the kernel's
        # GROUP Incomparable (opaque, the UNSAFE.* handles): those have no
        # equality at all, so the comparison is refused here rather than reaching
        # NativeArray.equals' UNREACHABLE! arm. The group is read from the staged
        # kernel; while the kernel itself builds it is not yet staged, and the
        # kernel compares no such array. Any other non-class element (an
        # unresolved or dependency type) has no Equatable requirement to enforce.
        from compiler.common.kernel_inventory import active_group

        if ename and ename in active_group("Incomparable"):
            ces._ces.report_fatal(
                5026,
                source_file,
                getattr(expr, "line", 0) or 0,
                0,
                detail=f"`{ename}` is Incomparable: it has no equality",
            )
        # The positive branch: a number, a code point, an
        # octet or a boolean always has `==` — read from the primitive table, not
        # from the scanned group, which is empty while the kernel itself builds.
        element = primitives.get(primitives.canonical(ename or "") or "")
        if element is not None and element.kind in _ALWAYS_EQUAL_KINDS:
            _vouch_claim(expr, "ARRAY_EQUALS_EQUATABLE")
        return
    impl = {
        template_uses.head(i) for i in class_interface_refs(cls)
    }  # M2: an instance edge by its template
    if "Equatable" in impl or "Comparable" in impl:
        _vouch_claim(expr, "ARRAY_EQUALS_EQUATABLE")
        return
    ces._ces.report_fatal(5026, source_file, getattr(expr, "line", 0) or 0, 0)


def _check_collection_append_type(
    expr: "MethodCallExpr",
    expr_types: dict,
    tparams: set,
    source_file: str = "",
    classes_by_name: "dict | None" = None,
) -> None:
    """Does:    refuses `Array[T]->append(arg)` whose argument's type KIND (String,
             primitive, class) differs from the element type T.
    When:    _walk_expr, at every MethodCallExpr, before the general argument-kind check:
             an `Array[int32]` instance is a local class, so E2021 would answer first.
    Expects: expr: the MethodCallExpr. expr_types: the resolved expression-type table.
             tparams: the enclosing class's type-parameter names. source_file: the file
             reported against. classes_by_name: the class table, used when the program
             has no symbol tables.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no diagnostic engine is installed, the method is not a
             one-argument `append`, the receiver is not an `Array` (an instance by its
             template, M2/M3), its type arguments cannot be read, the element is
             unknown, a type parameter or an array, or the argument is unknown, an array
             or the element's own name.
    Errors:  E5015, fatal, so the build fails, naming both types.

    Conservative and kind-based, mirroring E2021, so primitive-to-primitive widening and
    class inheritance never trip it (the E6009 lesson: the kernel is all generics).
    Without it a wrong-type append slips to a clang reject.
    """
    if not ces._ces or getattr(expr, "method", None) != "append":
        return
    args = getattr(expr, "args", None) or []
    recv = getattr(expr, "obj", None)
    if len(args) != 1 or recv is None:
        return
    rt = resolved_of(expr_types, recv)
    if rt is None or template_uses.head(rt) != "Array":  # M2
        return
    # M3: an instance (`ENVZN:Array[int32]`, run 2) answers from its declaration's
    # `template_args`, which the module's class table holds.
    # The run's tables (they carry the universe the instance's arguments resolve in).
    params = template_uses.type_args(
        rt, getattr(_program, "symbols", None) or _SimpleNamespace(classes=classes_by_name or {})
    )
    if not params:
        return
    ename = head_name(params[0])
    if ename in (None, "?") or ename in tparams or is_dynamic_array(params[0]):
        return
    at = resolved_of(expr_types, args[0])
    aname = head_name(at) if at is not None else None
    if aname in (None, "?") or is_dynamic_array(at) or aname == ename:
        return

    def _k(nm: "str | None") -> str:
        """Does:    classifies a type name as `string`, `primitive` or `class`.
        When:    _check_collection_append_type, for the argument and the element type.
        Expects: nm: a type name, or None.
        Returns: "string" for `String`; "primitive" for an active primitive; "class" for
                 anything else.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if nm == "String":
            return "string"
        if primitives.is_active(nm):
            return "primitive"
        return "class"

    if _k(aname) != _k(ename):
        ces._ces.report_fatal(
            5015,
            source_file,
            getattr(expr, "line", 0) or 0,
            0,
            detail=f"append argument is `{aname}`, element type is `{ename}`",
        )


def _check_generic_method_arg_type(
    expr: "MethodCallExpr", expr_types: dict, classes_by_name: dict, source_file: str = ""
) -> None:
    """Does:    refuses an argument to an INSTANTIATED generic's method (`Set[int32, ...]`,
             `Dictionary[String, ...]`) whose type KIND differs from the concrete type
             argument its type-parameter parameter is bound to.
    When:    _walk_expr, at every MethodCallExpr, after _check_method_arg_kinds.
    Expects: expr: the MethodCallExpr. expr_types: the resolved expression-type table.
             classes_by_name: the class table, kernel and dependency classes included.
             source_file: the file reported against when the argument carries none.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no diagnostic engine is installed, the receiver is
             unknown, an array or carries no type arguments, its class is not in the
             table, the class's type parameters do not pair one-to-one with the
             arguments, or not exactly one method of that name has the call's arity.
             Skips a parameter not typed by a type parameter, a type argument that is
             unresolved, still generic or an array, an array parameter, and an argument
             that is unknown, an array or the concrete name.
    Errors:  E2021, fatal, so the build fails, at the first mismatching argument, naming
             the type parameter.

    `Set[int32, ...]->add("string")` slipped past the analyzer and emitted C++ that clang
    rejects (E9028). The general E2021 path bails on kernel/dependency classes and skips
    type-parameter parameters ("can't judge kind"); this generalizes the `Array.append`
    precedent: map the class's `type_params` to the receiver's type arguments, substitute,
    and apply the SAME conservative cross-kind test, so primitive-to-primitive widening
    and class-to-class dispatch never fire. It never fires on uncertainty (the E6009
    false-positive lesson).
    """
    if not ces._ces:
        return
    recv = getattr(expr, "obj", None)
    if recv is None:
        return
    rt = resolved_of(expr_types, recv)
    if rt is None or is_dynamic_array(rt):
        return
    rname = head_name(rt)
    type_args: tuple = head_args(rt)
    if rname in (None, "?") or not type_args:
        return  # not an instantiated generic receiver
    cls = classes_by_name.get(rname)
    if cls is None:
        return
    tparams = list(getattr(cls, "type_params", []) or [])
    if not tparams or len(tparams) != len(type_args):
        return  # can't map params → args cleanly
    subst = dict(zip(tparams, type_args))  # {"V": <int32>, "H": …}, resolved
    mname = getattr(expr, "method", None)
    if not mname:
        return
    args = getattr(expr, "args", None) or []
    matches = [m for m in (getattr(cls, "methods", []) or []) if getattr(m, "name", None) == mname]
    arity_matches = [m for m in matches if len(getattr(m, "params", []) or []) == len(args)]
    if len(arity_matches) != 1:
        return  # overload ambiguity / not declared here — the arg types
        # disambiguate; skip rather than risk a false positive
    chosen = arity_matches[0]

    def _k(nm: "str | None") -> str:
        """Does:    classifies a type name as `string`, `primitive` or `class`.
        When:    _check_generic_method_arg_type, for each argument and its concrete type.
        Expects: nm: a type name, or None.
        Returns: "string" for `String`; "primitive" for an active primitive; "class" for
                 anything else.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if nm == "String":
            return "string"
        if primitives.is_active(nm):
            return "primitive"
        return "class"

    for i, (arg, param) in enumerate(zip(args, chosen.params)):
        pt = getattr(param, "type", None)
        pname = getattr(pt, "name", None) if pt is not None else None
        if pname not in subst:
            continue  # only TYPE-PARAMETER params are the gap E2021 misses
        concrete = subst[pname]  # the receiver's resolved type argument
        cname = head_name(concrete)
        if (
            cname in (None, "?")
            or cname in tparams
            or is_dynamic_array(concrete)
            or getattr(pt, "is_array", False)
        ):
            continue  # unresolved / still-generic / array — can't judge kind
        at = resolved_of(expr_types, arg)
        aname = head_name(at) if at is not None else None
        if aname in (None, "?") or is_dynamic_array(at) or aname == cname:
            continue
        if _k(aname) != _k(cname):
            # `arg` IS the argument the detail names — anchoring on the whole
            # call would leave "argument 2" for the reader to count out.
            ces._ces.report_fatal(
                2021,
                file_of(arg) or source_file,
                getattr(arg, "line", 0) or getattr(expr, "line", 0) or 0,
                getattr(arg, "col", 0) or 0,
                at=arg,
                detail=f"argument {i + 1} of `{mname}` is `{aname}`, "
                f"expected `{cname}` (type parameter `{pname}`)",
            )
            return


def _check_return_type(
    stmt: ReturnStmt, method: MethodDecl, expr_types: dict, source_file: str = ""
) -> None:
    """Does:    refuses a RETURN whose value's type KIND (String, primitive, class) is not
             the KIND of the method's declared return type.
    When:    _walk_stmt, at a ReturnStmt in a method (not in a lambda).
    Expects: stmt: the ReturnStmt. method: the enclosing MethodDecl. expr_types: the
             resolved expression-type table. source_file: the file reported against.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a bare RETURN, a multi-return, pipe-XOR or REFERENCE return
             (dedicated detectors own those), a declared type that is absent, `?` or
             `void`, an unknown or `?` value type, the same name on both sides, a STATUS
             returned where something else is declared, and the same kind on both sides
             (primitive with primitive is widening's; class with class is inheritance's).
    Errors:  E2017, fatal, so the build fails, with situation `<actual>_for_<declared>`; a
             String returned from a STATUS method adds the detail that a failure
             is returned as `RETURN (FAILURE($!))`. Without a diagnostic engine,
             ValueError carrying the E2017 message.

    V1 narrow scope: it fires only on "obviously wrong" mismatches.
    """
    if stmt.expr is None:
        return
    if (
        getattr(method, "extra_returns", None)
        or getattr(method, "return_is_pipe", False)
        or getattr(method, "returns_is_reference", False)
        or getattr(method, "returns_is_mutable_reference", False)
    ):
        return
    declared = method.return_type
    if declared is None:
        return
    declared_name = getattr(declared, "name", None)
    if declared_name in (None, "?", "void"):
        return
    actual = resolved_of(expr_types, stmt.expr)
    if actual is None:
        return
    actual_name = head_name(actual)
    if actual_name in (None, "?"):
        return
    if actual_name == declared_name:
        return

    # Categorize each side as "primitive" / "String" / "class-or-other".
    def _kind(name: "str | None") -> str:
        """Does:    classifies a type name as `status`, `string`, `primitive` or `class`.
        When:    _check_return_type, for the declared and the returned type.
        Expects: name: a type name, or None.
        Returns: "status" for `STATUS`; "string" for `String`; "primitive" for an active
                 primitive; "class" for anything else.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if name == "STATUS":
            return "status"
        if name == "String":
            return "string"
        if primitives.is_active(name):
            return "primitive"
        return "class"

    d_kind = _kind(declared_name)
    a_kind = _kind(actual_name)
    # A STATUS RETURNED where something else is declared keeps its old pass:
    # this widening is the other direction, a STATUS method returning
    # a value — `RETURN ($!)` handing back the failure's message String.
    if a_kind == "status" and d_kind != "status":
        return
    # Skip primitive↔primitive (widening handles it) and
    # class↔class (inheritance / interface dispatch handles it).
    if d_kind == a_kind:
        return
    if ces._ces:
        ces._ces.report_fatal(
            2017,
            source_file,
            getattr(stmt, "line", 0) or 0,
            0,
            situation=f"{a_kind}_for_{d_kind}",
            **(
                {
                    "detail": "a failure is returned as itself: "
                    "`RETURN (FAILURE($!))`, where `$!` "
                    "is only its message"
                }
                if (a_kind, d_kind) == ("string", "status")
                else {}
            ),
        )
    raise ValueError(
        f"[E2017] RETURN expression type `{_format_type(actual)}` does "
        f"not match method `{method.name}` declared return type "
        f"`{_format_type(declared)}`."
    )


_VOID_RETURN_NAMES = frozenset({None, "", "void", "Void", "VOID"})


def _declared_return_slots(method: MethodDecl) -> int:
    """Does:    counts the value slots a method's declared return produces.
    When:    _check_return_shape.
    Expects: method: the MethodDecl.
    Returns: 0 for a void method (no return type, or one named "", `void`, `Void` or
             `VOID`); otherwise 1 plus the number of `extra_returns`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    rt = getattr(method, "return_type", None)
    rname = getattr(rt, "name", None) if rt is not None else None
    if rt is None or rname in _VOID_RETURN_NAMES:
        return 0
    return 1 + len(getattr(method, "extra_returns", []) or [])


def _check_task_return(stmt, source_file: str = "") -> None:
    """Does:    refuses a RETURN that carries a value out of a PARALLEL body.
    When:    _walk_stmt, at a ReturnStmt or MultiReturnStmt whose nearest body is a task's.
    Expects: stmt: the RETURN. source_file: the file reported against.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no diagnostic engine is installed, and for a bare RETURN,
             which ends the task.
    Errors:  E2077, fatal, at the RETURN, with the `task` situation.

    I.L.ii(d), design §4.8 (gh #746): a task body is a VOID body. The value of `RETURN (v)`
    there goes nowhere (the task's lowering is a void lambda) and the enclosing method does
    not return; `RETURN (FAILURE)` is no exception, because a task fails only by PANIC.
    """
    if not ces._ces:
        return
    if isinstance(stmt, ReturnStmt) and stmt.expr is None:
        return
    ces._ces.report_fatal(
        2077,
        source_file,
        getattr(stmt, "line", 0) or 0,
        getattr(stmt, "col", 0) or 0,
        at=stmt,
        detail="a RETURN in a PARALLEL body ends the task, not the method, and carries "
        "no value; end the task with a bare RETURN, or PANIC to fail it",
        situation="task",
    )


def _check_return_shape(stmt, method: MethodDecl, source_file: str = "") -> None:
    """Does:    checks that a RETURN's value count agrees with the method's declared return
             arity.
    When:    _walk_stmt, at a ReturnStmt or MultiReturnStmt in a method (not in a lambda).
    Expects: stmt: the ReturnStmt or MultiReturnStmt. method: the enclosing MethodDecl.
             source_file: the file reported against.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no diagnostic engine is installed, for a pipe-XOR or
             REFERENCE-returning method (their RETURN shapes have dedicated detectors),
             and for any other statement.
    Errors:  all fatal, so the build fails, at the RETURN with the method named: E2052
             for a bare `RETURN` in a value-returning method; E2077 for a value returned
             by a VOID method (its own code, not E2053's: a VOID method has no RETURNS
             clause to disagree with); E2053 for a value count other than the declared slot count.

    A single value where the declared arity is not 1 is refused too (E7006, the older
    return-count code, is retired in favour of E2052/E2053). SPANS PROTOCOL: the RETURN is
    the subject of every code and carries a full span.
    """
    if not ces._ces:
        return
    if (
        getattr(method, "return_is_pipe", False)
        or getattr(method, "returns_is_reference", False)
        or getattr(method, "returns_is_mutable_reference", False)
    ):
        return
    slots = _declared_return_slots(method)
    line = getattr(stmt, "line", 0) or 0
    # SPANS PROTOCOL: the RETURN statement IS the subject of both codes,
    # and it carries a full span. All three sites below reported `line, 0` with
    # no node, so the developer got a line number and no caret — in a method
    # that may hold several RETURNs, which is exactly the case these codes fire
    # on. `mname` names the method for the per-site detail.
    col = getattr(stmt, "col", 0) or 0
    mname = getattr(method, "name", "?")
    if isinstance(stmt, ReturnStmt):
        # Bare RETURN in a value-returning method → E2052.
        if stmt.expr is None:
            if slots >= 1:
                ces._ces.report_fatal(
                    2052,
                    source_file,
                    line,
                    col,
                    at=stmt,
                    detail=f"`{mname}` declares {slots} return "
                    f"{'value' if slots == 1 else 'values'}",
                )
            return
        # A single value returned where the declared arity is not exactly 1
        # — a multi-slot comma return needs N values (`RETURN (1)` for a
        # `RETURNS (int32 a, String b)`), and a void method returns none.
        # (E7006, the older catalogued return-count code, is retired in favour of E2052/E2053).
        if slots == 0:
            # E2077 — a VOID method returning a value. Its own code:
            # not an arity disagreement, because there is no
            # RETURNS clause to disagree with.
            ces._ces.report_fatal(
                2077, source_file, line, col, at=stmt, detail=f"`{mname}` is declared RETURNS VOID"
            )
        elif slots != 1:
            ces._ces.report_fatal(
                2053,
                source_file,
                line,
                col,
                at=stmt,
                detail=f"`{mname}` declares {slots} return values, 1 given",
            )
        return
    if isinstance(stmt, MultiReturnStmt):
        n = len(stmt.exprs or [])
        # A void method that returns values, or a value-count != declared slots.
        if slots == 0:
            ces._ces.report_fatal(
                2077,
                source_file,
                line,
                col,
                at=stmt,
                detail=f"`{mname}` is declared RETURNS VOID, {n} values given",
            )
        elif n != slots:
            ces._ces.report_fatal(
                2053,
                source_file,
                line,
                col,
                at=stmt,
                detail=f"`{mname}` declares {slots} return values, {n} given",
            )
        return


def _check_setop_operands(
    e: BinaryExpr, expr_types: dict, cloneable: set, class_names: set, source_file: str = ""
) -> None:
    """Does:    checks a set-algebra operator's operands (L-15.2): both Set-typed, element
             types agreeing, and a class element Cloneable.
    When:    _check_binary, for `|+|`, `|&|` and `|-|`; tests/test_templates_m2_sites.py.
    Expects: e: the BinaryExpr. expr_types: the resolved expression-type table.
             cloneable: the names of the classes that implement Cloneable. class_names:
             every class name. source_file: the file reported against.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when either operand's type is unknown or `?` (it never fires on
             uncertainty); skips the element checks when either element type is absent,
             and the element mismatch when either reads `?`.
    Errors:  all fatal, so the build fails: E2034 for an operand that is not a Set (an
             instance by its template, M2/M3), E2035 for mismatched element types, E2036
             for a class element that does not implement Cloneable. Without a diagnostic
             engine, ValueError carrying the message.
    """
    op = e.op
    lt = resolved_of(expr_types, e.left)
    rt = resolved_of(expr_types, e.right)
    if lt is None or rt is None:
        return
    # M2/M3: a Set instance is a Set, and its element is its origin's argument.
    lname = template_uses.head(lt)
    rname = template_uses.head(rt)
    if lname == "?" or rname == "?":
        return

    # Both sides must be Set-typed.
    if lname != "Set" or rname != "Set":
        bad_side = "left" if lname != "Set" else "right"
        bad_t = lt if bad_side == "left" else rt
        if ces._ces:
            ces._ces.report_fatal(2034, source_file, getattr(e, "line", 0) or 0, 0)
        raise ValueError(
            f"set-algebra operator `{op}` requires Set-typed operands; "
            f"{bad_side} operand has type `{_format_type(bad_t)}`."
        )

    # Element types must agree.
    _tables = getattr(_program, "symbols", None)
    l_args, r_args = template_uses.type_args(lt, _tables), template_uses.type_args(rt, _tables)
    l_elem = l_args[0] if l_args else None
    r_elem = r_args[0] if r_args else None
    if l_elem is not None and r_elem is not None:
        l_elem_name = head_name(l_elem)
        r_elem_name = head_name(r_elem)
        if l_elem_name != "?" and r_elem_name != "?" and l_elem_name != r_elem_name:
            if ces._ces:
                ces._ces.report_fatal(2035, source_file, getattr(e, "line", 0) or 0, 0)
            raise ValueError(
                f"set-algebra operator `{op}` operands have mismatched "
                f"element types: left is `{_format_type(lt)}`, right is "
                f"`{_format_type(rt)}`."
            )
        # Class-element check: if T is a known class, require Cloneable.
        if l_elem_name in class_names and l_elem_name not in cloneable:
            if ces._ces:
                ces._ces.report_fatal(2036, source_file, getattr(e, "line", 0) or 0, 0)
            raise ValueError(
                f"set-algebra operator `{op}` requires class element "
                f"type `{l_elem_name}` to declare `IMPLEMENTS Cloneable` "
                f"(needed for the per-element clone in the "
                f"`ev_set_union_class<T>` family). Add `IMPLEMENTS "
                f"Cloneable` (with AUTO METHOD clone() {{ }}) to "
                f"`{l_elem_name}`. See compiler-bugs.md L-15."
            )


def _format_type(t) -> str:
    """Does:    renders a type for a diagnostic: its bare name plus shape modifiers.
    When:    the ValueError and detail messages of this module's checks (comparison,
             return, set-algebra, operand, FOR-bound and declaration checks).
    Expects: t: a ResolvedType, a declared TypeRef, or None.
    Returns: "?" for None. A ResolvedType through the reading vocabulary: head name,
             `[args]`, `[]` for a dynamic array, `?` for an OPTIONAL. A TypeRef as
             written: name, `[params]`, `[]` for an array, `?` for an optional, so the two
             render to the same text.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None:
        return "?"
    from compiler.common.resolved_type import ResolvedType

    if isinstance(t, ResolvedType):
        s = head_name(t) or "?"
        if head_args(t):
            s += "[" + ", ".join(_format_type(p) for p in head_args(t)) + "]"
        if is_dynamic_array(t):
            s += "[]"
        if t.kind is TypeKind.OPTIONAL:
            s += "?"
        return s
    s = getattr(t, "name", "?")
    if getattr(t, "params", None):
        s += "[" + ", ".join(_format_type(p) for p in t.params) + "]"
    if getattr(t, "is_array", False):
        s += "[]"
    if getattr(t, "is_optional", False):
        s += "?"
    return s
