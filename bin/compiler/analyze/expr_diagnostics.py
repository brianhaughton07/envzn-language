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
#   Consume the `expr_types` side table built by Phase 1's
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
#   bad method doesn't hide errors in sibling methods (Bug #98 follow-up).
#
#   The numeric / integer primitive sets are sourced from the canonical
#   `primitives` table — `_INTEGER_TYPES` covers signed_int /
#   unsigned_int / byte / binary / char (the latter to support UTF-8
#   bit-twiddling); `_NUMERIC_TYPES` adds floats.
#
#   Bug #57 (operator +/- overload) noted in `_check_binary` is now
#   handled elsewhere; the in-line comment documents the historical
#   anchor.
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
#   ─ Public entry
#       diagnose_expr_types(program)      — per-class, per-method walk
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
# ─────────────────────────────────────────────────────────────────────────────
"""Type-driven expression diagnostics.

Phase 2 + Phase 6 of the analyzer-pass implementation plan: consume
`program.expr_types` (populated by Phase 1's `expr_typing.type_program`)
to fire the operand-type checks that were previously deferred:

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

# DEAD-CANDIDATE 2026-10-08 — only the field helpers moved to control_flow_scope used it:
# import dataclasses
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

# DEAD-CANDIDATE 2026-10-08 — only the field helpers moved to control_flow_scope used it:
# from compiler.common.ast_node_index import EXCLUDED_FIELDS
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
    qualifier_param_admits_owning,
    qualifier_pins_param_to_primitive,
)
from compiler.common.conversions import conversion_type_token, decompose_decimal_lexeme
from compiler.common import coercion
from compiler.common.coercion import CoerceKind, CrossingShape
from compiler.analyze.support import _operator_scopes

# The VALUE-CLASS operator table and its type lookup (Phase 8 family #3). Module
# level is safe in THIS direction — `expr_typing` imports `analyze`'s siblings but
# never this file, so the edge diagnostics -> typing closes no cycle (verified
# 2026-09-19); the reverse edge is the one that does, which is why the argument
# arm's callee resolution is still imported lazily above.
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
# bitwise / shift / rotate operators. `byte` and `binary` (Bug #56,
# both lower to uint8_t) participate in bitwise/shift because the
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

# Operators on which a `decimal128` operand must stay "clean" (Bug #271): the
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
    and (p.bit_width is None or p.bit_width <= 64)  # int128/uint128 are INTO-fallible (Bug #269)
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
# SPLIT BY FALLIBILITY 2026-09-19 (Phase 8 family #3, Brian's ruling R5). The set
# used to be one blanket exemption that skipped the E2086 check AND the AS/INTO
# coherence verdict with it — so `f32 INTO decimal128` was admitted, lowered to
# the FALLIBLE assembled sequence, and emitted a `_EvTuple<Decimal128,_EvStatus>`
# into a `Decimal128` slot for clang to refuse. The registry knows a declared
# operator's fallibility; an ASSEMBLED pair has no registry entry, so the split
# has to be stated, and `primitives.admission_kind` already states which half is
# which: "INTEGER -> decimal128 is total; float -> decimal128 is NOT (fallible)".
# An integer widens exactly into decimal128's 34 digits and owes an `INTO`;
# everything else rounds, signals `inexact`, or parses, and owes an `AS`.
# ≤64 BITS, exactly as `_DECIMAL_APPROX_WIDEN` above draws the same line and for
# the same reason: `docs/CONVERSIONS.md` §5 records `int128`/`uint128 INTO
# decimal128` as fallible — exact below 10^34, FAILURE above it (Bug #269) — so
# the two widest integers belong in the FALLIBLE half despite their kind.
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
# DEAD-CANDIDATE 2026-09-15 — hand-copied from `GROUP Collectors`
# (kernel/src/interfaces.ev). The kernel declares that group; the compiler now
# READS it (`kernel_inventory.active_group("Collectors")`) instead of mirroring
# it. Three of the four mirrors in the compiler had already drifted from the
# original — all three were missing `OwnedList`.
# _COLLECTION_CLASS_NAMES: frozenset[str] = frozenset({
#     "Array", "LinkedList", "Stack", "Queue", "Deque",
#     "SortedList", "Set", "Dictionary", "Box",
# })


def _collection_class_names() -> frozenset:
    """The kernel's collection classes — `GROUP Collectors`, read not copied."""
    from compiler.common.kernel_inventory import active_group

    return active_group("Collectors")


# The program under check, for the two facts a resolved expression table cannot
# answer by itself: a DECLARED type's resolution (`_declared`) and the one
# written-form flag kept on the TypeRef (`_written_is_storage`). Published the way
# `_set_value_class_names` publishes the value classes.
_program: Any = None


def _set_program(program) -> None:
    """Publish the program under check (see `_program`)."""
    global _program
    _program = program


def _vouch(node, obligation_name: str) -> None:
    """A rule here vouches for `node` from its positive branch (Phase 9 of 11,
    step 4), through the program under check."""
    from compiler.analyze.acceptance import obligations
    from compiler.analyze.acceptance.proof import vouch

    vouch(_program, node, getattr(obligations, obligation_name), "expr_diagnostics")


def _declared(type_ref, scope=()):
    """The resolved type of a DECLARED TypeRef (a local's, a parameter's, a return
    slot's) — the other side of every conversion question (`resolve_operand`)."""
    return resolve_operand(_program, type_ref, scope)


def _parameter_names(owner) -> set:
    """The type-parameter names a declaration binds."""
    names = set()
    for parameter in getattr(owner, "type_params", None) or ():
        names.add(parameter if isinstance(parameter, str) else getattr(parameter, "name", ""))
    names.discard("")
    return names


def _ctx_scope(ctx) -> tuple:
    """The type-parameter names bound where a walk context sits: its enclosing
    method's (slot 4) and class's (slot 5)."""
    names = set()
    for owner in (ctx[4] if len(ctx) > 4 else None, ctx[5] if len(ctx) > 5 else None):
        for parameter in getattr(owner, "type_params", None) or ():
            names.add(parameter if isinstance(parameter, str) else getattr(parameter, "name", ""))
    names.discard("")
    return tuple(sorted(names))


def _written_is_storage(node) -> bool:
    """Was `node`'s type written in storage form? A written-form fact the resolved
    type does not carry (Brian, 2026-11-02: kept on the TypeRef), so it is read
    from the analyzer's TypeRef table."""
    written = type_by_nid(getattr(_program, "expr_types", None) or {}, node)
    return bool(getattr(written, "is_storage", False))


def diagnose_expr_types(program: "Program") -> None:
    """Walk every method/INIT body; fire L-1 / L-3 / L-4 / L-15.2
    diagnostics based on `program.expr_types`. No-op when the side
    table is missing (e.g. single-file mode or programs that bypassed
    Phase 1). Cloneable-class lookups (for L-15.2) read from
    `program.symbols.cloneable_classes` when the symbol tables are
    attached; without them, the Cloneable check is skipped (the L-15.2
    cascade still fires elsewhere)."""
    # Run whenever expression typing executed — including when it produced an
    # empty side table (a body with no expressions still has RETURN-shape and
    # undefined-var checks to make). Only bail when typing never ran at all
    # (expr_types attribute absent / None), e.g. a path that bypassed Phase 1.
    if getattr(program, "expr_types", None) is None:
        return
    # Every reader below reads RESOLVED expression types (Phase 8 of 11, steps
    # 11–16): `expr_types` is the program's resolved table, same node ids.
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
    # Per-method recovery (Bug #98 follow-up): wrap each method / INIT
    # walk in try/except RecoverableError so a single error in method A
    # doesn't hide errors in method B. Each RecoverableError absorbs at
    # the per-method boundary; the error was already printed at its
    # origin so we continue silently to the next method.
    from compiler.common.ces import RecoverableError

    # Bug #133: report undefined-variable references (E2051) collected during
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
    # an object or struct instance is always an error, and vice versa" —
    # Brian, 2026-09-03), but `classes_by_name` holds classes only, so a
    # struct-typed declaration was invisible to the check and reached clang.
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
            # Slot 14 (Phase 4d.3) is `declaring_target`: the primitive type a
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
        # CLEANUP (Phase 6, 2026-09-10): the same arms, with no enclosing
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
        # Phase 4d.3 — the OPERATOR bodies of a CONVERSIONS host. Until now
        # `c.methods` reached only the host's PRIVATE helpers, so every
        # declaration, assignment and RETURN inside an `OPERATOR AS|INTO` body
        # was unchecked: 122 findings in the kernel alone. Each operator enters
        # as the `MethodDecl` it already almost is (see `_operator_scopes`),
        # carrying its declared target so a crossing INTO that type is admitted
        # as NARROW_BY_OPERATOR — the operator IS the door for that narrowing,
        # and its own preceding range check is the proof (Brian, 2026-09-09).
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
        # gh #528 (Phase 9 of 11, step 4): a class CONSTANT's initializer. The typer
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
    """Every bare name a VarRef may legitimately resolve to *outside* the
    lexical scope (which `expr_typing` already checked): declared types
    (class/interface/struct/enum/group, incl. deps), enum members, class-scope
    CONSTANTs, FOREIGN constants, and type parameters. Used to filter the
    undefined-variable check (Bug #133) so it fires only on genuine typos /
    out-of-scope references."""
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
    """Drain `tables.unresolved_varrefs` (recorded by expr_typing) and fire
    E2051 for each name that isn't in the known-name universe."""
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
        # fallback — so the known-name filter does not apply to it (gh #337).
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
        # line above Example (ces.py:530).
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
    """Drain `tables.lambda_findings` (recorded by expr_typing's §D inference) and
    fire each — E7027 (arity) / E7028 (return mismatch) / E7030 (uninferable) /
    E7032 (result type). Bug #59 / I.F.v.

    Each code is written OUT as a literal. `run_diagnostic_protocol.sh` CHECK E
    ratchets reporting calls whose code is a VARIABLE, because CHECK B then has
    no code to verify against the catalog. A drain loop is the natural place to
    pass the loop variable straight through, and that is exactly the shape the
    ratchet exists to prevent, so the dispatch is spelled out instead."""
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
        # EVERY finding carries the offending node, so every report passes
        # `at=` and renders a caret. The three older codes recorded only a line
        # until 2026-09-01 — they now carry the LAMBDA itself, which is the
        # construct all three are complaining about, and E7032 carries the
        # return expression that actually mismatched. `run_span_census.sh`
        # CHECK A ratchets reporter sites that omit `at=`; a drain loop is where
        # they accumulate, so there is deliberately no no-span branch here.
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
    """E7030 — a LAMBDA parameter invoked as a statement, `job()`, whose result
    nothing uses. A lambda's signature is inferred from how its receiving method
    invokes it (I.F.v), and a bare statement call says nothing about what it
    returns. The form is a lambda that returns nothing, which is coming in V2
    (I.F.v (b)). Until 2026-11-30 it reached IR build with no type and crashed as
    E9039."""
    if not ces._ces:
        return
    from compiler.common.ast_node_index import _child_field_names, _children_of
    from compiler.common.ces import RecoverableError

    def _walk(node):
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
    """E4009 — a `RETURN` or `PANIC` inside a `FINALLY` block. FINALLY runs on
    every exit path, so it may not begin one of its own: a RETURN there would
    replace the value or failure already leaving, and a PANIC would replace the
    error being unwound. The catalog carried E4009 with no fire site, and both
    forms compiled. A LAMBDA inside the block is its own body and is not judged."""
    if not ces._ces:
        return
    from compiler.common.ast_node_index import _child_field_names, _children_of
    from compiler.common.ces import RecoverableError

    def _walk(node):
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


# ── Field-derived descent (Phase 7 step 9) ───────────────────────────────────
# The statement and expression walks below used to name the fields they descend
# through, and the names went stale as the AST grew. These read the node's own
# dataclass fields instead, skipping the same back-references the shared node
# index skips (`ast_node_index.EXCLUDED_FIELDS`: the hoist plans alias nodes
# already in the tree). A TypeRef is not walked: it is a type, not a value.

# Moved to `control_flow_scope` in Phase 7 step 12, so the other ordered walks
# share one definition; the local names stay so this module's walks read as before.
from compiler.analyze.control_flow_scope import (  # noqa: E402
    child_values as _child_values,
    expression_children as _expression_children,
    is_clause_node as _is_clause_node,
    is_expression_node as _is_expression_node,
    is_statement_node as _is_statement_node,
)

# DEAD-CANDIDATE 2026-10-08 — moved verbatim to control_flow_scope (above).
# _LEAF_FIELDS = frozenset({"nid", "line", "col", "end_line", "end_col",
#                           "source_file", "was_parenthesized"})
#
#
# def _is_statement_node(v) -> bool:
#     return (dataclasses.is_dataclass(v) and not isinstance(v, type)
#             and (type(v).__name__.endswith("Stmt") or type(v).__name__ == "VarDecl"))
#
#
# def _is_clause_node(v) -> bool:
#     return (dataclasses.is_dataclass(v) and not isinstance(v, type)
#             and type(v).__name__.endswith("Clause"))
#
#
# def _is_expression_node(v) -> bool:
#     return (dataclasses.is_dataclass(v) and not isinstance(v, type)
#             and not _is_statement_node(v) and not _is_clause_node(v)
#             and type(v).__name__ not in ("TypeRef", "Token"))
#
#
# def _child_values(node) -> list:
#     """The node's field values, in field order, minus leaves and back-references."""
#     kind = type(node).__name__
#     return [getattr(node, f.name, None) for f in dataclasses.fields(node)
#             if f.name not in _LEAF_FIELDS and (kind, f.name) not in EXCLUDED_FIELDS]
#
#
# def _expression_children(stmt) -> list:
#     """Every expression a statement holds directly — single or in a list."""
#     out: list = []
#     for v in _child_values(stmt):
#         if _is_expression_node(v):
#             out.append(v)
#         elif isinstance(v, list):
#             out.extend(e for e in v if _is_expression_node(e))
#     return out


def _walk_nested(node, ctx) -> None:
    """A statement's nested statements, blocks and clauses, in field order; a
    clause's own expressions (an IF's condition, a VALUE MATCH arm's pattern)
    are walked before its body."""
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
    if len(ctx) > _IN_LAMBDA_SLOT:
        return ctx
    return tuple(ctx) + (None,) * (_IN_LAMBDA_SLOT - len(ctx)) + (True,)


def _in_lambda(ctx) -> bool:
    return len(ctx) > _IN_LAMBDA_SLOT and bool(ctx[_IN_LAMBDA_SLOT])


def _walk_block(stmts: list, ctx) -> None:
    """Dispatch each statement in `stmts` to `_walk_stmt`."""
    for s in stmts:
        _walk_stmt(s, ctx)


def _walk_stmt(stmt, ctx) -> None:
    """Walk every expression-bearing attribute and every nested block on
    `stmt`, recursing into sub-expressions and sub-blocks. Fires the
    family checks via `_walk_expr` on each visited BinaryExpr/UnaryExpr.
    Statement-level type checks (E4014 FOR bounds) fire here before
    the generic recursion."""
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
    # ── OPERATOR LEGALITY RUNS FIRST (Phase 8 family #3, Brian's ruling R4,
    # 2026-09-19) ────────────────────────────────────────────────────────────
    #
    # This block used to sit at the BOTTOM of this function, after every
    # statement-level destination-conformance check. That order told the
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
    # Only the EXPRESSION attributes moved. The nested-BLOCK recursion stays at
    # the bottom, so an enclosing statement is still reported before the
    # statements inside it — moving that too would have an error deep in an `IF`
    # body outrank the condition that guards it.
    #
    # Every expression the statement holds, in field order (Phase 7 step 9). The
    # list this replaces named ten fields and three list fields, so an indexed
    # assignment's TARGET, a REPEAT count, a SYNCHRONIZED mutex and a C-style FOR's
    # condition were never checked.
    for e in _expression_children(stmt):
        _walk_expr(e, ctx)
    # E4014 — a FOR loop counts, so its bounds must be whole numbers.
    if isinstance(stmt, ForStmt):
        _check_for_bounds(stmt, expr_types, source_file)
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
    # E2020 / E3023 — the indexed-target arm (`arr[i] = owning`; Bug #144).
    if isinstance(stmt, IndexedAssignStmt):
        cn = ctx[2] if len(ctx) > 2 else set()
        inames = ctx[8] if len(ctx) > 8 else set()
        _check_indexed_assign_init_form(
            stmt, expr_types, cn, inames, source_file, ctx[5] if len(ctx) > 5 else None
        )
    # W10096 (#56) — the ASSIGNMENT arm of the conversion rule. All three scalar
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
    # E2052/E2053 (Bug #134) — RETURN value-presence + arity vs declared return.
    if isinstance(stmt, ReturnStmt):
        method_or_init = ctx[4] if len(ctx) > 4 else None
        # A RETURN inside a LAMBDA returns from the lambda, not from the method
        # that holds it; the method's return contract does not apply (Phase 7
        # step 9 — the walk began entering lambda bodies).
        if isinstance(method_or_init, MethodDecl) and not _in_lambda(ctx):
            _check_return_type(stmt, method_or_init, expr_types, source_file)
            _check_return_shape(stmt, method_or_init, source_file)
            # W10095 — returning a char of a different code-unit type than the
            # declared return (clang -Wcharacter-conversion parity). Skip the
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
    if isinstance(stmt, MultiReturnStmt):
        method_or_init = ctx[4] if len(ctx) > 4 else None
        if isinstance(method_or_init, MethodDecl) and not _in_lambda(ctx):
            _check_return_shape(stmt, method_or_init, source_file)
    # E5012 — FOREACH requires an iterable receiver (collection or
    # collection-storage shorthand). E5013 — FOR IN requires an
    # array-shaped receiver in V1.
    # DEAD-CANDIDATE 2026-08-18 — FOREACH was withdrawn from V1 on 2026-08-18 and is rejected at parse (E1163), so nothing can construct a ForEachStmt and this code is unreachable.
    # Restore with the E5012 catalog entry when #68 relights FOREACH (V3).
    # if isinstance(stmt, ForEachStmt):
    #     _check_foreach_iterable(stmt, expr_types, source_file,
    #                             ctx[6] if len(ctx) > 6 else {})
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
        # Part F: numeric coercion — constant range (E1027, extends Bug #131
        # to folded literal arithmetic) + implicit-widening / narrowing-or-
        # sign-mix (E2007). Subsumes the old bare-literal-only range check.
        _check_numeric_coercion(
            stmt, expr_types, ctx[3] if len(ctx) > 3 else "", ctx[14] if len(ctx) > 14 else None
        )
        # W10095 — implicit cross-char-type conversion (clang -Wcharacter-conversion
        # parity). `char16 u = someChar8` → use an explicit AS/INTO. Variable/expr
        # RHS only (literals context-type to the target). Bug-handoff Part-F site.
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
    # inside it. Derived from the node's fields (Phase 7 step 9): the names this
    # replaces missed VALUE MATCH's DEFAULT arm, both WHEN IMPLEMENTS arms, a
    # C-style FOR's init and step, and every VALUE MATCH arm's pattern (a
    # `WhenValueClause` holds `pattern`; the walk read `cond`).
    _walk_nested(stmt, ctx)


def _walk_expr(expr, ctx) -> None:
    """Recurse through an expression tree; fire diagnostics on the
    relevant BinaryExpr/UnaryExpr ops + receiver-type expression
    checks (E2024)."""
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
        # E2056 (Bug #134) — subscript on a scalar primitive (non-indexable).
        _check_index_receiver(expr, ctx[0], src)
        # E5018 (Bug #285) — statically-negative literal subscript on a GENUINE
        # indexed sequence (array / String / ByteBuffer), NOT a user operator[] key.
        _check_negative_index(expr, ctx[0], src)
    if isinstance(expr, CreateExpr):
        # E2057 (Bug #134) — CREATE arg count must match an INIT (local classes).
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
        # E2062 (Bug #132) — Stdio print-builtin argument-count check.
        _check_print_builtin_arity(expr, ctx[0], src)
        # E2023 (Bug #134 callPrimitive) — any method call on a primitive.
        _check_method_on_primitive(expr, ctx[0], src)
        # E7018 (Bug #218) — method-call arg-count mismatch (local classes).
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
        # E2021 (Bug #247) — wrong-type arg to a TYPE-PARAM param of an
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
        # element type and takes the scalar arm's admission (Phase 8).
        _check_array_lit_elements(expr, ctx[0], src, ctx[14] if len(ctx) > 14 else None)
    if isinstance(expr, ConvertExpr):
        # E2086/E2087 — `value AS/INTO T` use-site resolution.
        _check_convert_expr(expr, ctx)
    if isinstance(expr, ComplexLit):
        # E2120 (SCAFFOLD, number/complex) — a two-part complex literal
        # (`real ± coeff im`) found here is a nested sub-operand (the bare
        # top-level RHS is marked exempt in _walk_stmt) and must be
        # parenthesized so its boundary is unambiguous under a tighter operator
        # (constitution I.C(f), Brian 2026-06-24). Pure-imaginary literals
        # (`4im` / `im`, real is None) and parenthesized ones are fine.
        if (
            getattr(expr, "real", None) is None
            or getattr(expr, "was_parenthesized", False)
            or getattr(expr, "_complex_rhs_ok", False)
        ):
            _vouch_claim(expr, "COMPLEX_PARENTHESIZED")
        elif ces._ces:
            # #15 Phase 5 — `at=expr` supplies the real column and the
            # literal's extent (this site passed a hardcoded col 0), and the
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
    # Recurse into every child, derived from the node's fields (Phase 7 step 9).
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
# RELOCATED from the first-gen emitter (_emit_ConvertExpr, emit/emitter.py:9063;
# the evir emitter is error-code-free). A `value AS/INTO T` use site resolves
# against the merged (src,tgt)->kind registry built by the conversion-coherence
# pass. E2086: no conversion declared for the pair. E2087: `INTO` (lossless)
# demanded, but only an `AS` (lossy) conversion is declared. Both non-fatal
# (report_error), matching first-gen. Conservative on an unresolved source type
# (skip rather than risk a false E2086) — e.g. a method-call-return source or a
# WHEN-IS-narrowed type-parameter source that expr_typing didn't reduce to the
# narrowed class. (The emitter's extra resolution fallbacks aren't replicated;
# their absence only ever suppresses a report, never invents one.)


def _vouch_conversion(expr, form_matches: bool) -> None:
    """CONVERSION_EXISTS, and CONVERSION_FORM_MATCHES when the form is right."""
    from compiler.analyze.acceptance.obligations import CONVERSION_EXISTS, CONVERSION_FORM_MATCHES
    from compiler.analyze.acceptance.proof import vouch

    vouch(_program, expr, CONVERSION_EXISTS, "expr_diagnostics")
    if form_matches:
        vouch(_program, expr, CONVERSION_FORM_MATCHES, "expr_diagnostics")


_INTEGER_NAMES = primitives.names_of_kind("signed_int", "unsigned_int")


def foreign_scalar_names(program) -> frozenset:
    """Does:    names every FOREIGN_TYPE the C catalog classified as a scalar (`nfds_t`).
    When:    the conversion check and the foreign-scalar rule pass, deciding whether a type
             is a foreign scalar.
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
    """Does:    rules on `x AS F`, `x INTO F`, `f AS T` and `f INTO T` for a foreign scalar F
             (foreign-scalar-type-design §4.1, §4.2; decisions D2).
    When:    _check_convert_expr, when either side is a foreign scalar.
    Expects: expr: the ConvertExpr. src, tgt: the two head names. kind: "AS" | "INTO".
             scalars: every foreign scalar's name. source_file: where the expression is.
    Returns: None.
    Mutates: expr.is_fallible for an AS; the acceptance ledger through _vouch_conversion.
    Fails:   never.
    Errors:  E2086 for a pair with no conversion: INTO a foreign scalar (its width is
             unknown, so no INTO can promise totality), INTO any integer but int128 out of
             one, or a partner that is not an integer. E2105 for `f AS int128`, which is
             total and owes INTO.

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
    # expression on a literal `binary` compiled (2026-09-15).
    #
    # Both the enclosing CLASS and the enclosing METHOD are consulted: a generic
    # method carries its own qualifier (I.K.ix), and its parameter shadows the
    # class's of the same name.
    _encl_m = ctx[4] if len(ctx) > 4 else None
    _encl_c = ctx[5] if len(ctx) > 5 else None

    def _resolve_param(nm):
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
    # is never emitted (#76) — each instance is a concrete copy analyzed in the
    # full run, where this check sees the real pair and fails closed there. So
    # the check is deferred to the instance, never waived (Brian, 2026-11-03).
    def _unbound_param(nm):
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
    # A FOREIGN_TYPE scalar (`Nfds`, foreign-scalar-type-design §4). Its width is the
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
    # OPERATOR INTO would emit malformed C++ (Bug #233 — int8 INTO int32 →
    # E9028). Fail closed: an unregistered pair is a located E2086 at analysis
    # time, never reaching emit. The lossless integer/float widenings are now
    # registered as total operators in PrimitiveConversions.ev (Bug #233/#234).
    is_widening = primitives.widens_to(head_name(src_t) or "", head_name(tgt_t) or "")
    # Conversions INTO decimal128 are compiler-assembled (no registry operator):
    # the kernel can't construct a value-class primitive, so build_ir lowers each
    # inline. Exempt the supported sources from the E2086 "no operator" check (and
    # the AS/INTO coherence below): String (fallible parse) and the integer
    # primitives (exact widen). float/number/complex land here as they're added.
    if tgt == "decimal128" and src in _ASSEMBLED_DECIMAL_SRC:
        # STAMP THE FALLIBILITY, then return — Brian's ruling R5, 2026-09-19.
        # The KEYWORD is right as written: `docs/CONVERSIONS.md` §5 states the
        # inbound decimal set deliberately as the LOSSLESS-FALLIBLE cell —
        # "exact-when-representable, else FAILURE, never a silent round" — so it
        # is `INTO`, not `AS`, and that axis is not what was broken.
        #
        # What was broken is the SHAPE. A fallible conversion returns the
        # pipe-XOR `(T value | STATUS status)` of I.M.i and must be consumed as
        # the condition of an `IF`/`WHILE`; using it as a plain value is E6064,
        # fired by `pipe_caller_diagnostics` off exactly this `is_fallible`
        # stamp. A REGISTERED pair gets stamped ~20 lines below, from
        # `entry.fallible`. An ASSEMBLED pair has no registry entry, and this
        # exemption returned BEFORE the stamp — so `decimal128 d = (f INTO
        # decimal128)` passed analysis and emitted a
        # `_EvTuple<Decimal128,_EvStatus>` into a bare `Decimal128` slot for
        # clang to refuse. Same finding, same code and same walk as family #1's
        # FALLIBLE-conversion-as-a-value row: a conversion is the same shape as
        # a call. The TOTAL half (a ≤64-bit integer widening exactly) is not
        # stamped, because it genuinely returns a plain value.
        if src in _FALLIBLE_DECIMAL_SRC:
            expr.is_fallible = True
        # The positive branches (Phase 9 of 11, step 4): a decimal is assembled
        # from this source, and the form matches unless a total one is spelled AS.
        _vouch_conversion(expr, form_matches=not (kind == "AS" and src in _TOTAL_DECIMAL_SRC))
        # KEYWORD COHERENCE, which this arm used to skip on its way out — and
        # skipping it is what made `i AS decimal128` compile into a shape with no
        # meaning (Phase 8 family #2's full matrix, 2026-09-21: 8 BROKEN rows,
        # clang reporting `no matching function for call to '_EvGet'`).
        #
        # ONLY THE TOTAL HALF. The split above is the authority and it states the
        # keyword directly: an integer widens exactly into decimal128's 34 digits
        # and owes an `INTO`; everything else rounds, signals `inexact`, or
        # parses, and owes an `AS`. So `AS` is wrong for the eight ≤64-bit
        # members — and RIGHT for the fallible half, which is why int128/uint128
        # ADMITTED in the same matrix where the other eight were BROKEN, and why
        # `decimal128Smoke` spends a whole section on `float* AS decimal128`.
        #
        # NOTE, unresolved: `docs/CONVERSIONS.md` §5 (hand-authored, outside the
        # generated §2a region) tabulates the fallible half as `INTO`, which
        # disagrees with both this code and that smoke. Flagged for Brian rather
        # than settled here — deciding it either way is a language-rule change
        # that moves a designed feature, not a bug fix.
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
            # Mandatory per adding-a-diagnostic.md Step 5; run_span_census
            # CHECK A ratchets at=-less sites downward. (2026-08-25.)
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
# RELOCATED from the first-gen emitter (_emit_stmt_IndexedAssignStmt,
# emit/emitter.py:5330; the evir emitter is error-code-free). An object-array
# cell is handle-stored (`_ObjectArray` backing — element is String / a class /
# an interface), so `arr[i] = src` for an existing lvalue `src` would silently
# clone the owning handle; the relocation must use `:=` (move). Construction
# (`= CREATE`), clearing (`= NONE`), and rvalue results stay on `=` — they are
# genuine moves, not relocations of an existing object. This `:=`-for-objects
# rule is the one outward difference between `int32[]` and an object `T[]`
# (Brian ruling, object-array migration 2026-06-08).


def _check_object_array_slot_relocation(stmt, ctx) -> None:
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
# RELOCATED from the first-gen emitter (_lint_format_template /
# _scan_format_spec_type_letter / _check_spec_type_compat, emit/emitter.py:1148;
# the evir emitter is error-code-free). The parser's E8005/E8011/E8017 family
# already catches placeholder-index / arg-count mismatches on a literal
# template; this is the *type-aware* check the parser can't make. stdio-spec.md
# §4.5 / §4.4.1.
# The arg types the integer-base letters (d/x/X/o/b) accept. DERIVED — the
# hand-written set carried `char`, which is not a primitive (the characters are
# char8/char16/char32).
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
    """The arguments a format call hands its template — after the rewrite to
    `CREATE Formatter(…)->format(template, args…)` the template is the first."""
    args = list(getattr(expr, "args", None) or [])
    obj = getattr(expr, "obj", None)
    if isinstance(obj, CreateExpr) and obj.class_name == "Formatter":
        return max(len(args) - 1, 0)
    return len(args)


def _check_format_template(expr, expr_types: dict, source_file: str) -> bool:
    """E8020 — fire when a literal `format()` template's spec type-letter is
    incompatible with the corresponding arg's static type (e.g. `:x` on a
    `float64`). Only literal (`StringLit`) receivers are linted; the runtime
    `format` path on a dynamic template can't be checked statically.

    True when the template is well formed as far as it can be known here: every
    spec judged and fitting its argument, or a dynamic template, which the runtime
    formats (Phase 9 of 11, step 4)."""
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
        # E8022 (gh #289): the `:` opens a spec, and nothing after it parses as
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
    """`(end position, type letter or None)` — `Formatter.parseSpec`'s states in
    order: fill+align or align, sign, width, grouping separator, type letter. ONE
    mirror, so the length (E8022) and the letter (E8020) cannot drift apart."""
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
    """How many characters `Formatter.parseSpec` consumes from `start`. 0 means
    the `:` before `start` opened an empty spec (E8022)."""
    return _walk_format_spec(tmpl, start, end)[0] - start


def _scan_format_spec_type_letter(tmpl: str, start: int, end: int):
    """The spec's type letter, or None (E8020)."""
    return _walk_format_spec(tmpl, start, end)[1]


def _format_argument_value(a):
    """The value a `FormatArgument` CREATE the format rewrite built was made from."""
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
    """E8020 gate. Conservative: returns without firing when the arg's static
    type can't be resolved. True only when it judged the letter and it fits —
    the positive branch a proof reads (Phase 9 of 11, step 4)."""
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
    """Mark a bare two-part complex literal at a sanctioned top-level-RHS
    position exempt from the E2120 parens rule (SCAFFOLD, number/complex). Only
    the literal *directly* at the RHS is exempted; a complex literal nested
    inside a larger RHS expression is not."""
    if (
        isinstance(expr, ComplexLit)
        and getattr(expr, "real", None) is not None
        and not getattr(expr, "was_parenthesized", False)
    ):
        setattr(expr, "_complex_rhs_ok", True)


_COMPLEX_ARITH_OPS: frozenset[str] = frozenset({"+", "-", "*", "/"})


def _produces_complex(expr, expr_types) -> bool:
    """True if `expr` evaluates to a `complex` (SCAFFOLD, number/complex). Used by
    the E2118 ordering check. Covers the cases the analyzer cannot type on its own
    because `complex` literals stay untyped until build_ir fills them: a direct
    `ComplexLit` (`(3 + 4im)`), a typed-complex expression (a variable / accessor
    resolving to `complex`), and complex-producing arithmetic / unary-minus built
    from those. A fully numeric expression that never touches a complex term is
    not complex, so this stays narrow."""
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
        # A UnaryExpr holds its operand in `expr`; this read `operand`, which no
        # node has, so `-c` was never complex and `-c < x` escaped E2118 to clang
        # (Phase 7 of 11, step 16).
        # return _produces_complex(getattr(expr, "operand", None), expr_types)   # DEAD-CANDIDATE 2026-10-10
        return _produces_complex(expr.expr, expr_types)
    return False


def _fixed_nd_dims(resolved) -> list:
    """The written extents of a FIXED N-D array (`T[3,4]` -> [3, 4]); [] for the
    type spine `T[,]`, which names a rank and no extents."""
    from compiler.analyze.resolve_names import _unreferenced

    current = _unreferenced(resolved)
    if current is None or current.kind is not TypeKind.FIXED_NDARRAY:
        return []
    return [d.value for d in current.dims]


def _check_ndarray_arith(e: BinaryExpr, expr_types: dict, source_file: str) -> None:
    """#31 E2125: `b + c` / `b - c` / `b * c` element-wise arithmetic requires both
    operands to be N-D arrays of equal rank (and equal dims for the compile-time
    fixed form). No scalar broadcast in V1 (stride-0 broadcast is V2). Fires only
    when at least one operand is N-D, so plain scalar arithmetic is untouched."""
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
    """Dispatch a BinaryExpr to the per-family operand check (L-1 / L-3 /
    L-15.2). No-op when `op` matches none of the tracked families."""
    expr_types, cloneable, class_names, source_file = ctx[:4]
    op = e.op
    # #31 N-D element-wise arithmetic conformance (E2125) — keep clang from ever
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
    # — Part F (implicit widening) and C2 (inheritance dispatch) own
    # those compatibility checks respectively.
    if op in _COMPARISON_BINARY_OPS:
        # E2118 — ordering `<`/`<=`/`>`/`>=` on a `complex` operand is a compile
        # error: ℂ has no canonical total order (I.D.g.v). Fires before
        # _check_comparison_operands so the complex case gets the dedicated
        # message rather than the generic clang catch-all (E9028). `==`/`!=`
        # stay valid (complex is Equatable).
        #
        # COMPLEX ONLY — this comment said "SCAFFOLD, number/complex" until
        # 2026-09-02, but the predicate was always `_produces_complex` alone, so
        # `number` ordering was never checked here and fell through to clang as
        # `invalid operands to binary expression ('Number' and 'int')`. It is now
        # deliberately not checked, because `number` IS ordered (I.D.g.v, split
        # from complex that day): it lowers to Number.isLessThan /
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
        # 42 of these cases were admitted here and refused by clang (Phase 8).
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
        # `float` JOINED the partner set 2026-09-19 (Phase 8 family #3, Brian's
        # ruling R7b). I.D.i(b.ii) enumerates a code point's comparison partners
        # as "another code point of the same width or an integer" — a float is
        # neither, and `char32_t < double` is a C++ arithmetic comparison over a
        # code-unit number, not a question about text. All six operators against
        # all three char widths were admitted; the rule already named the legal
        # set, so this is the same refusal the value classes take, under the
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
        # boolean-to-boolean only (Phase 8 family #4, Brian 2026-09-19).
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
        # (`recv->equals(other)`). RELOCATED from the first-gen emitter (the
        # second-gen evir emitter carries no error codes by design); fires at
        # analysis time so both backends reject it. Keyed on the module's own
        # classes (class_names) exactly like the emitter (emit/emitter.py:2067).
        if op in ("==", "!="):
            lt = resolved_of(expr_types, e.left)
            lname = head_name(lt) if lt is not None else None
            # E8013 — `==`/`!=` on a String compares references, not content;
            # this is a compile error (use `->equals()`). Brian's ruling
            # 2026-06-20: String `==` is rejected, and the constitution (I.E.iii.c)
            # is amended to match. Previously this slipped to the emit catch-all
            # (E9039); now it fails closed at analysis. Keyed on either operand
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
        # E2121 — the COMPARISON half of "decimal stays clean" (Phase 8 family
        # #3, ruling R1). `_DECIMAL_CLEAN_OPS` has named the six comparisons
        # since Bug #271, but the arithmetic call site sits below this branch's
        # `return`, so a comparison never reached it. One door, two callers.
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
    # E2019 — an arithmetic operator the VALUE CLASS DOES NOT DEFINE (Phase 8
    # family #3, Brian's ruling R1, 2026-09-19). Asked BEFORE E2121 because an
    # operator that does not exist cannot have a clean counterpart: "which
    # counterpart does `%` want" is unanswerable when `%` is not an operation on
    # a `Decimal128` at all. Same precedence R4 states for the destination —
    # legality first, conformance second.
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
    # E2121 — "decimal stays clean" (Bug #271). A decimal128 operand on an
    # arithmetic/comparison op combines only with another decimal128 or a widening
    # integer; a float/number/complex counterpart would emit `d.__op_plus__(double)`
    # (etc.) that clang rejects. Mirror the E2119 ≈-clean check. Integer operands
    # widen in (build_ir `_widen_into_decimal`); decimal128 op decimal128/int falls
    # through to the normal operator handling below.
    _check_decimal_clean(e, op, expr_types, source_file)
    # E2019: arithmetic operator not valid for the operand type.
    # Narrow scope — fires only on String operands for ops other than
    # `+` (which is concatenation). Class-typed operands are covered
    # by E2060 (Bug #57) in the emitter; numeric-on-numeric is fine.
    # Bug #57: arithmetic ops (+, -, *, /, %) on a class-typed LHS require an
    # operator method on that class. V1 supports `+`/`-` only via `OPERATOR
    # +/-(...)` (→ __op_plus__/__op_minus__); *,/,% are never overloadable.
    # RELOCATED from the first-gen emitter (emit/emitter.py:2084 — the second-gen
    # evir emitter carries no error codes). Runs BEFORE _check_operator_validity so
    # a class LHS gets E2060/E2061; a String/non-class LHS falls through to the
    # E2019 path. Fires (raises) for a class LHS; a no-op otherwise.
    if op in {"+", "-", "*", "/", "%"}:
        _check_class_arith_operand(e, ctx)
    # E2084 — `^` (power) requires numeric operands. RELOCATED from the first-gen
    # emitter (_emit_power, emit/emitter.py:2183; evir emitter is error-code-free).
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
    """True if class `lname` or its EXTENDS chain declares `method_name`. Used by
    the E2060 operator-method skip (`__op_plus__`/`__op_minus__`)."""
    _seen = _seen if _seen is not None else set()
    cd = classes_by_name.get(lname)
    # Walk the declarations, each parent resolved by module from its edge ref
    # (Phase 8 of 11, step 6b) — never a joined name looked up again.
    while cd is not None and cd.nid not in _seen:
        _seen.add(cd.nid)
        if any(
            getattr(m, "name", None) == method_name for m in (getattr(cd, "methods", None) or [])
        ):
            return True
        cd = parent_declaration(cd, classes_by_name)
    return False


# Overloadable arithmetic operators → their mangled method name (parser.py:2840).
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
    """A native array — `T[]`, `T[N]`, `T[N+]` or N-D — as opposed to an element of
    one or an `Array[T]` wrapper class."""
    return is_array_like(t)


def _class_declares_ordering(lname, classes_by_name) -> bool:
    """TRUE when the class (or its EXTENDS chain) declares ANY ordering operator.

    Declaring `operator <` alone is the recommended form — the emitter derives the
    other three from it — so validity for `>`/`<=`/`>=` cannot be keyed on the
    exact method name. Keying it on "any ordering operator present" is what lets
    `Money`, which declares `<` and `>`, answer `<=` and `>=` as well."""
    return any(_class_declares_method(lname, m, classes_by_name) for m in _ORDERING_METHODS)


def _check_class_arith_operand(e, ctx) -> None:
    """E2060/E2061 — arithmetic `+`/`-`/`*`/`/`/`%` on a class-typed LHS.
    RELOCATED from the first-gen emitter (emit/emitter.py:2084; the second-gen evir
    emitter is error-code-free). `+`/`-`/`*`/`/` need the matching `operator` method
    (`__op_plus__`/`__op_minus__`/`__op_times__`/`__op_divide__`) on the class or its
    EXTENDS chain (so `DateTime + TimeDuration` and `Matrix * Matrix` are allowed);
    `%` has no operator-method form and stays non-overloadable (E2061). Keyed on a
    GENUINE class type (in the class table, incl. deps). NOTE, corrected 2026-09-20:
    an earlier version of this line claimed String was "left to the E2019 path". It
    is not — `String` IS in the class table (it is a kernel class), so `a + b` on
    text reaches here and takes E2060, which is correct: String declares no
    `__op_plus__`. That is why E2060 carries the `text-concat` situation naming
    `->format()`. Fires at analysis time for both backends."""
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
        # question, which means it belongs here and not in the backend. Phase 8
        # family #2's full matrix, 2026-09-21: 12 E9039 rows, and the FLOAT bank
        # carries the identical rows, so this was never integer-specific; it is
        # the hole family #4 found as `boolean + String` and closed with E2152,
        # still open for every other numeric.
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
    """E2061 — unary `-`/`+` on a class-typed operand. The parser declares only
    BINARY operator methods (`__op_plus__`…), so unary arithmetic on a class is
    never overloadable — a named method (e.g. `->negate()`) is the surface. Without
    this guard the emitter would emit C++ `-a` on the class's owning handle, which
    clang rejects. Keyed on a GENUINE class type (in the class table), so
    number/complex/decimal (their own desugar paths) and primitives are untouched."""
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
    """Dispatch a UnaryExpr — BNOT to the integer check, ++/-- to the
    numeric + lvalue checks (L-4), `#` to the WordKey check (E2153)."""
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
    # E2085 — postfix factorial `!` requires an INTEGER operand. RELOCATED from
    # the first-gen emitter (_emit_UnaryExpr `!post`, emit/emitter.py:2201).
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
    """E2153: both forms of `#` (I.F.ii(a)) take a WordKey operand — an integer,
    a char or an octet, whose value IS a bit pattern, so mod 2^64 is a fold and
    not a reinterpretation. A float, `decimal128`, `number`, `complex`,
    `boolean`, an array or a class is refused. A type parameter is not judged
    here: its body is checked against its instantiations, and `WordKey` is the
    constraint that admits it. Skip on unknown type — never fire on
    uncertainty."""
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
    """E2134: the wrapping operators &+ &- &* require a fixed-width integer
    operand. Float has no wrap (IEEE ±inf); `number` promotes; `decimal128`
    rounds — so a non-integer operand is a compile error here, caught in the
    analyzer rather than reaching the emitter (phase-responsibility contract).
    Skip on unknown type — never fire on uncertainty."""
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
    """L-3: reject when `operand`'s type isn't an integer primitive.
    Skip when type is unknown — never fire on uncertainty."""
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
    """L-1 anchor: BEQUALS / BNEQUALS only valid on primitives. Reject
    String / class / struct operands at the analyzer instead of letting
    clang catch them."""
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
    """L-4: reject ++/-- when operand isn't a numeric primitive."""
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
    """L-4: reject ++/-- on non-lvalue operands (literals, computed
    expressions, method calls, CREATE expressions). Lvalues for V1:
    VarRef, FieldAccess, IndexExpr."""
    if isinstance(operand, (VarRef, FieldAccess, IndexExpr, SelfRef)):
        return
    if ces._ces:
        ces._ces.report_fatal(2033, source_file, getattr(operand, "line", 0) or 0, 0)
    raise ValueError(
        f"`{op}` requires an lvalue (variable, field, or indexed) "
        f"operand; got a non-lvalue expression."
    )


def _check_match_target_value(stmt: MatchStmt, expr_types: dict, source_file: str = "") -> None:
    """E4012 + E4020: MATCH target must produce a value — void
    expressions cannot be matched. Fires when the target's static
    type resolves to `void` (e.g. matching a method-call whose
    `RETURNS void` / no-return form). E4012 and E4020 cover the
    same semantic from two catalog categories (`control:match-void`
    and `control:match-on-non-value`); detector emits E4012 as the
    canonical code."""
    t = resolved_of(expr_types, stmt.expr)
    if t is None:
        return
    name = head_name(t)
    if name != "void":
        return
    if ces._ces:
        ces._ces.report_fatal(4012, source_file, getattr(stmt, "line", 0) or 0, 0)
    raise ValueError(
        "[E4012] MATCH target expression has type `void` — "
        "only a value-producing expression may be matched."
    )


def _check_value_match_type_arm(stmt: ValueMatchStmt, class_names, source_file: str = "") -> None:
    """E4031: a MATCH arm that names a TYPE must bind it — `WHEN Circle c:`.

    A well-formed GROUP match parses as a `MatchStmt` (type + bind name). The
    bind-LESS spelling `WHEN Circle:` is the ENUM arm form, so it parses as a
    `ValueMatchStmt` and the type name is lowered as an EXPRESSION — emitting
    `if (subject == Circle)`, which clang rejects with "'Circle' does not refer
    to a value". The developer never wrote a comparison and never named a C++
    type, so that error is unreadable (gh #163).

    The rule is exact and needs no group registry: an enum case is never a class
    name, and a STATUS kind parses as a StatusLit. So a value-arm whose pattern
    is a bare VarRef naming a KNOWN CLASS can only be the bind-less type arm.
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
    """E4013: a WHEN pattern appears more than once in the same
    type-pattern MATCH. The duplicate is unreachable because the
    earlier occurrence already matches it. Compares by `type_name`
    (the parser-stringified pattern). Conservative: only fires on
    exact-string duplicates (alpha-equivalence / generic-arg
    variants are not normalized)."""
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
    """E4013 (value-pattern form): a WHEN pattern expression
    appears more than once in the same ValueMatchStmt. Patterns
    are stringified via a conservative repr — IntLit / StringLit /
    BoolLit / CharLit / VarRef literal-flavored patterns compare
    by their literal value; other expression shapes (BinaryExpr,
    MethodCallExpr, etc.) skip the check (those are condition-form
    WHENs, where structural equality is too risky to claim
    "unreachable" without evaluation)."""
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
    """Conservative pattern-key extractor for value-form WHEN
    duplicate detection. Only literal-flavored patterns get a key —
    expressions that may evaluate differently per call (method
    calls, computed binaries) return None and are skipped."""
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
    """Iterability of a class = it exposes a `METHOD iterator()` (the
    convention the emitter lowers FOR-IN / FOREACH to — `x->iterator()`).
    Walks the EXTENDS chain so an inherited `iterator()` still counts.

    Returns True if `iterator()` is found on the class or an ancestor,
    False if the whole chain is resolved and none has it, and None when
    the chain hits a parent that isn't in the table (undecidable — the
    caller must stay silent rather than risk a false positive)."""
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
    """An INTERFACE receiver (`Dictionary[K,V,H] d`) iterates when it declares or
    inherits `iterator()` — what the class table, which holds no interface, cannot
    answer."""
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
    """The positive branch of the FOR-IN gate (Phase 9 of 11, step 4): an array, a
    kernel collection, or a class that exposes `iterator()` is iterable, and its
    element type is what the typer binds the loop variable to."""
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
    """Shared iterability gate for FOR IN (E5013). (It also served
    FOREACH/E5012 until 2026-08-18; that arm is commented out — see #68.)
    Accepts array-shaped storage, the known kernel collection classes,
    and any class that exposes `iterator()`; rejects scalar primitives
    (E5013/E5012) and — the Bug #330 gap — a class that is definitively
    NOT iterable (no `iterator()` anywhere in its EXTENDS chain), which
    previously slipped past analysis to a clang reject (E9028)."""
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
        # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
        #   or getattr(t, "is_brace", False)):
        _vouch_iterable(stmt)
        return
    _cc = _collection_class_names()
    if _cc and name in _cc:
        _vouch_iterable(stmt)
        return
    if name == "String":
        # FOR IN over String is E5022 (Bug #217); FOREACH accepts it.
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
    # E5009 (Bug #330) — a known class that exposes no `iterator()` is not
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


# DEAD-CANDIDATE 2026-08-18 — FOREACH was withdrawn from V1 on 2026-08-18 and is rejected at parse (E1163), so nothing can construct a ForEachStmt and this code is unreachable.
# Its only caller is commented out above. Restore with the E5012 catalog entry
# when DESIGN_QUEUE #68 relights FOREACH (V3, post-LLVM).
# The body is commented out, not merely orphaned: the live `code=5012` below
# would be a fire site naming a code the catalog no longer carries, which is a
# HARD-ZERO failure of run_diagnostic_protocol.sh CHECK D.
# def _check_foreach_iterable(stmt: ForEachStmt, expr_types: dict,
#                              source_file: str = "",
#                              classes_by_name: dict | None = None) -> None:
#     """E5012: FOREACH requires the iterable to be a collection — array-
#     shaped storage (`T[]`, `T[N]`, `T[N+]`, `{T}`, `{K:V}`), a known
#     kernel collection class (Array / LinkedList / Stack / Queue /
#     Deque / SortedList / Set / Dictionary / Box), `String`, or a class
#     exposing `iterator()`. Fires E5012 on a scalar primitive and E5009
#     on a class that is definitively non-iterable (Bug #330)."""
#     _check_iterable_receiver(stmt, expr_types, source_file,
#                              classes_by_name or {}, code=5012, kw="FOREACH",
#                              hint="requires a collection type")


def _check_for_in_array(
    stmt: ForInStmt, expr_types: dict, source_file: str = "", classes_by_name: dict | None = None
) -> None:
    """E5013: FOR IN expects an array-shaped iterable or a class exposing
    `iterator()`. Types accepted: open `T[]`, fixed `T[N]`, SSO `T[N+]`,
    set-storage `{T}`, dict-storage `{K:V}`, the kernel collection
    classes, or an `iterator()`-bearing class. Fires E5013 on a scalar
    primitive, E5022 on String (Bug #217), and E5009 on a class that is
    definitively non-iterable (Bug #330)."""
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
    """E2121 — "decimal stays clean" (Bug #271). A `decimal128` operand on an
    arithmetic or comparison operator combines only with another `decimal128` or
    an integer that widens exactly into one; a `float`/`number`/`complex`
    counterpart would emit `d.__op_plus__(double)` (or, for a comparison, a
    `float < Decimal128` with no overload) that clang rejects. Mirrors the E2119
    ≈-clean check. An integer operand widens in (build_ir `_widen_into_decimal`),
    and `decimal128 op decimal128/int` falls through to the normal handling.

    A FUNCTION, called from TWO positions (Phase 8 family #3, Brian's ruling R1,
    2026-09-19). `_DECIMAL_CLEAN_OPS` has named the six comparisons since Bug
    #271, but `_check_binary_expr`'s comparison branch `return`s ~180 lines
    ABOVE the arithmetic call site, so a comparison never reached the check: all
    twelve `float32/float64 <cmp> decimal128` rows of the float matrix were
    admitted and refused by clang. The rule was already written; the door was
    the thing that was missing, which is why this needs no new code and no new
    text — just the second caller."""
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
    """E4014: FOR range bounds (`FROM` and `TO` expressions) must be
    integer primitives. Skip when either bound's type is unknown
    (TypeRef("?")) — never fire on uncertainty. STEP is checked the
    same way when present.

    THE CODE HAS ALWAYS CHECKED FOR AN INTEGER; the catalog text said "must be
    numeric", and the two disagreed in a way that read as nonsense from either
    side (Phase 8 family #3, Brian's ruling R7c, 2026-09-19). A `float` bound —
    which IS numeric — was refused with the sentence "FOR loop bounds must be
    numeric", while a `char8` bound, which is not numeric at all, satisfied
    `_INTEGER_TYPES` and passed this check. The text is now "a FOR loop counts,
    so its bounds must be whole numbers", which is what the code has always
    enforced and which answers the float case honestly.

    The CHAR/OCTET half now agrees with that sentence rather than contradicting
    it: a code point and a bit pattern are not whole numbers either, and they are
    deferred to E2144 ("an octet, code point, boolean or float is neither counter
    nor index") — the one code that already says this about a counter position,
    from `octet_diagnostics`. So both halves of the old contradiction are closed
    by one rule: the bound must be a whole number, and whichever code owns the
    offending kind says so in its own words."""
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


_VALUE_CLASS_NAMES: set = set()


def _set_value_class_names(names: set) -> None:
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
    """Unified `=` / `:=` operator rule (constitution §7 — *operator IS the
    meaning*). `=` assigns a VALUE; `:=` establishes OWNERSHIP of an object.
    An owning object (a class / interface handle) is therefore bound with
    `:=`, never `=` — with exactly two value-like `=` exceptions:

      * a String LITERAL   — `String s = "x"`           (String is the only
        object with a literal; computed/copy String → E2020, use `:=`);
      * EMPTY on an object  — `MyClass c = EMPTY`        (absence, not a copy).

    So `=` from a non-literal String, or from a `CREATE` / `clone()` / copy of
    any owning object, is rejected (E2020 for String, E3023 for other objects).
    `:=` and `=@` are the ownership / reference operators and are unrestricted
    here. `name` is the resolved LHS type name; `init` the RHS expr node.

    This closes two holes at once: Bug #232 (a String `=` field-copy that
    slipped to a `std::move` clang reject) and Bug #229 (E3023, the
    object-multi-owner code that was catalogued but never fired).

    Returns True where it judged the binding and found it fits (VALUE_FORM_FITS,
    Phase 9 of 11, step 4): `:=` / `=@` (this rule restricts only `=`), EMPTY, or
    `=` of a value it RECOGNISES — a primitive, a value class, a String literal, or a
    type parameter that admits no owning type. An array, an unresolved type, or a
    name it cannot classify is not judged: False."""
    if not ces._ces or init is None:
        return False
    if is_array and type(init).__name__ == "ArrayLit":
        # An array literal is built in place, so either operator binds it: `=` fits
        # for any element type (Brian, 2026-11-24 — the `:=` ruling is CREATE's).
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
    # For an INDEXED target (`arr[i] = rhs`, Bug #144) only the GENERIC arm below
    # applies: a CONCRETE `VALUE CLASS Pt[]` element is legally `=`-copied, and a
    # concrete owning-class element move-constructs from an rvalue `CREATE` —
    # neither is the copy-of-a-deleted-handle this rule guards. So skip the concrete
    # String / class arms for indexed and check only owning-admitting type-params.
    # A VALUE CLASS takes `:=` too (Brian, 2026-11-19; I.J(b)): `=` would make a
    # copy of a class implicit. A copy is written `:= v->clone()`. This reverses
    # the 2026-09-16 carve-out, in an indexed target as well as a named one.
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
        # A VALUE CLASS IS A VALUE, and `=` is its operator (2026-09-16).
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
    # Bug #144 — the GENERIC arm of the same rule. `base` is a template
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
    # a pointer value with no Envzn owner, so `=` copies it (Brian, 2026-11-24).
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
    """W8001 / E8016 + the unified `=`/`:=` operator rule (E2020 / E3023) —
    type-aware variable-init form checks, driven by the declared LHS type +
    the `=`/`:=` op + the init expression's *shape*.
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
    # DEAD-CANDIDATE 2026-09-20 — W8001 retired; its material moved into E2060's
    # `text-concat` situation (Brian's call). Evidence that it can never be the
    # operative diagnostic: `kernel/src/String.ev` declares only
    # `OPERATOR [](int64 i)` and NO `operator +`, so every `String + String`
    # is unconditionally refused by E2060 at
    # `_check_class_arith_operand` — measured on two locals, two literals, and both
    # `=` and `:=`, under both the PROD and DEV compilers. W8001 therefore only ever
    # printed BESIDE a build-failing error, advising the developer to prefer an
    # alternative to the operator they had just been denied; its own CES prompt
    # ("(Y) Noted, continue") was unreachable for the same reason. `run_compiler_battery.sh`
    # surfaced it as "expected warning W8001, NOT emitted" once ruling R4 let the
    # error reach its exit before this statement-level check ran.
    # Remove after a clean full-suite run. Coverage impact: none — the battery
    # ratchet is errors-only and warnings are advisory (run_battery_coverage.sh:7).
    #     if t.name == "String" and isinstance(init, BinaryExpr) and init.op == "+":
    #         ces._ces.report_warning(8001, source_file, line, 0, at=stmt)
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
    """The reassignment arm of the unified `=`/`:=` rule (E2020 / E3023).
    `_check_vardecl_init_form` covers the declaration form (`String s = expr`,
    `MyClass o = CREATE …`); this covers a later bare-name reassignment
    (`s = expr`) and the RETURNS-result form (`result = .source`), where the
    LHS type isn't on the node — so the type is inferred from the RHS (an `=`
    object-to-object copy is the signal). A chained LHS (`a.b = …`) is judged
    the same way (gh #532). Closes the Bug #232 reassignment hole."""
    if not ces._ces:
        return
    # A chained target (`h.owned = b`) is judged the same way (gh #532): the LHS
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
        # assigned like an owned object handle (Brian, 2026-11-20, gh #563): its form
        # waits on that rule, so it is left owed here.
        _vouch_value_form(stmt)
        return
    if isinstance(init, NoneLit) and not getattr(stmt, "chain", None):
        # EMPTY has no type of its own; its target's declared type decides it. A
        # String / ByteBuffer field is always present, so `.name = EMPTY` is E5006,
        # as `String s = EMPTY` is (I.D.vii(b), gh #582) — and so is a primitive's.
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
            # is T's default (I.D.iv(c), gh #423) — a String instance's `.value =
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
                # A primitive value (an `UNSAFE` handle waits on gh #563).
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
                # seen here (gh #563).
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
    """Vouch `claim_name` on `node` from a rule's positive branch, where it is owed."""
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(node) or not ledger.entry_of(node).owes(claim_name):
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    vouch(_program, node, getattr(owed, claim_name), "expr_diagnostics")


def _is_unsafe_handle(resolved) -> bool:
    """`UNSAFE.HANDLE` / `UNSAFE.MUTEX` / `UNSAFE.CONDVAR` (I.I.viii(b)): only an
    owning handle may be assigned to one."""
    return (
        resolved is not None
        and resolved.decl is not None
        and resolved.decl.name in ("HANDLE", "MUTEX", "CONDVAR")
    )


def _targets_unsafe_handle(stmt, class_decl) -> bool:
    """The place `stmt` writes is declared an `UNSAFE` handle (or is not known)."""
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
    """An `UNSAFE` handle is assigned with `=` from another `UNSAFE` handle, an owned
    handle, a `FOREIGN::` call, or EMPTY (Brian, 2026-11-20, gh #563) — never a
    borrow (REFERENCE / MUTABLE REFERENCE / SHARED MUTABLE REFERENCE) and never a
    primitive. True where it admitted the value; a refused one is E10096 (a
    reinterpretation of the value); an unknown one is left unjudged."""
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
            # freed memory (Brian, 2026-11-20). The handle takes a fresh copy.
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
    """The resolved type of the place `stmt` writes, when it is an `UNSAFE` handle."""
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
    return (
        isinstance(expr, MethodCallExpr)
        and isinstance(expr.obj, VarRef)
        and expr.obj.name == "FOREIGN"
    )


def _vouch_value_form(stmt) -> None:
    """VALUE_FORM_FITS, where the form rule judged the binding and it fits."""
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
    """The indexed-target arm of the unified `=`/`:=` rule (E2020/E3023, Bug #144).
    `arr[i] = rhs` that copies an owning object — a concrete class/interface value
    OR a generic type-param that admits one — must use `:= DUPLICATE`, never `=`
    (which copy-constructs the deleted owning handle). LHS type inferred from the
    RHS, as in `_check_assign_init_form`."""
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


def _char_norm(name: "str | None") -> "str | None":
    """Canonicalize the `char` alias to `char32` (owned `char` ≡ `char32`)."""
    return "char32" if name == "char" else name


def _char_conversion_warns(src: "str | None", dst: "str | None") -> bool:
    """W10095 trigger — does an implicit `src`→`dst` char-type conversion change the
    code unit? Mirrors clang's `-Wcharacter-conversion` (verified empirically
    2026-06-30): EVERY distinct char-type pair warns EXCEPT `char16→char32` (a
    non-surrogate UTF-16 unit is the same UTF-32 scalar). Non-char or same-type
    pairs never warn."""
    s, d = _char_norm(src), _char_norm(dst)
    chars = {"char8", "char16", "char32"}
    if s not in chars or d not in chars or s == d:
        return False
    return not (s == "char16" and d == "char32")


def _check_char_literal_fits(target_type, lit, source_file: str, line: int) -> None:
    """E2151 — a char LITERAL whose code point the declared slot cannot hold
    WHOLE. The question is the LOCKED one `primitives.smallest_char_for` answers
    (docs/CONVERSIONS.md): a `char8` is a UTF-8 code unit, so its boundary is
    U+007F, not 0xFF — `'ç'` (U+00E7) is two UTF-8 bytes and no single char8 —
    and a `char16` holds one non-surrogate BMP unit. Read from the SLOT because a
    literal that did not fit kept char32, so its own stamp no longer says what
    was asked of it. Before this check the case was SILENT: the literal stayed
    char32, and W10095 skips a literal RHS, so `char8 c = 'ç'` emitted
    `char8_t c = U'\U000000e7'` — a code point where a code unit was declared
    (pre-existing; closed 2026-09-10 with Phase 4d.3b)."""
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
    """W10095 — implicit cross-char-type conversion may change the code unit; use
    an explicit `AS`/`INTO`. `target_type` = the declared LHS / return `TypeRef`;
    `src_node` = the assigned / returned expression. Fires on a meaning-changing
    char pair (clang `-Wcharacter-conversion` parity). Scalar char only (not
    `char[]`). Literal RHS is skipped — a char literal context-types to the target,
    so there is no cross-type reinterpret. Inside a conversion OPERATOR a
    crossing into the type the operator DECLARES it returns is the door
    defining itself (Phase 4d.3, `declaring_target`) — silent by ruling; until
    4d.3 the exemption was free because the walker never visited
    `ConversionOp` bodies, and now it does."""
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
        # same refusal whether or not an operator put it there. (2026-09-10,
        # Phase 4d.3b — before this the literal silently stayed char32 and the
        # only thing that noticed was the runtime.)
        _check_char_literal_fits(target_type, src_node, source_file, line)
        return
    if isinstance(src_node, (*INTEGER_LITERALS, FloatLit, BoolLit, StringLit)):
        return
    st = resolved_of(expr_types, src_node)
    if st is None or is_dynamic_array(st):
        return
    # DEAD-CANDIDATE 2026-09-18 (Phase 8, Brian's char ruling B4): a cross-width
    # char conversion is now E10096 from the shared `coercion_kind` door in
    # every position — declaration, assignment, argument and return — so this
    # warning would double-report a site that is already an error, and its
    # `char16 -> char32` exemption is exactly the hole the ruling closes.
    # E2151 (a char literal that does not fit the slot's code unit) is a
    # different question and still fires above.
    # if _char_conversion_warns(head_name(st),
    #                           getattr(target_type, "name", None)):
    #     ces._ces.report_warning(10095, source_file or "", line or 0, 0)
    return


# ── The non-literal declaration-init check (E2002) ───────────────────────────
#
# `_check_vardecl_type`'s docstring deferred every non-literal RHS to "Part F +
# C2 + a proper compatibility lattice". Part F LANDED: measured 2026-09-03, the
# numeric lattice is already decided for a non-literal RHS by E2007 (narrowing)
# and E10096 (implicit conversion) —
#
#   int64 a = i32   legal (widen)      int32 a = i64    E2007
#   float64 a = i32 legal (widen)      int32 a = f64    E2007
#   char32 a = i32  legal (kernel)     int32 a = ch     E10096
#   number a = i32  legal (widen in)   int32 a = nm     E10096
#   uint32 a = i32  E2007 (sign)
#
# So the deferral is STALE, and what remained was not a lattice but a short,
# enumerable residue that reached clang or — worse — compiled silently:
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
# and `String s = d` had been admitted here and refused by clang (primitive
# matrix, class A: 6 rows in each of decimal/number/complex). Brian,
# 2026-09-24: `String s = <primitive-number>` fails with E2002, as it does for
# every other numeric primitive.
_K_VALNUM = "valnum"
_VALUE_NUMERICS = frozenset({"number", "complex", "decimal128", "Number", "Complex", "Decimal128"})
# The TEXT family, not just `String`. `interfaces.ev:137` declares
# `GROUP Text { String, DynamicString, ByteBuffer, DynamicByteBuffer }` and the
# constitution names that declaration the authority for the set; the two VIEW
# classes are the same family and are included for the same reason — a
# primitive is not a text value under any of these spellings, in either
# direction. (Brian, 2026-09-03: "any assignment of a primitive to a String
# instance should be an error … extended to all of the Text Group classes".)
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
    # THE 128-BIT PAIR BELONGS HERE TOO. Their absence was not a judgement about
    # wide integers — it made this check fall silent on them entirely: `rk`/`dk`
    # came back None, `int128` is neither a declared class nor a struct, and the
    # function returned before reaching any rule. So `String s := <int128>` was
    # admitted and emitted as a raw `__int128` into an `_ev_unique<String>`, and
    # `int128 v := <String>` as a `const String*` into an `__int128`, while all
    # eight narrower members reported E2002 correctly. (Phase 8 family #2's full
    # matrix, 2026-09-21: 12 of the 86 BROKEN rows, every one of them an omission
    # from this table rather than a rule that got the answer wrong.)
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
# not adjudicate them in either direction. (Brian, 2026-09-03: "the obvious
# exceptions are Complex, Number, and Decimal128".)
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
    # conversion requires IS or Convert"). Without this line the kind rule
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
    """E2002 for a NON-literal RHS — the residue the literal path never saw.

    THE RULE, in Brian's words (2026-09-03): assigning a primitive to a text
    instance is an error and so is the reverse; the same holds for an object or
    struct instance; the exceptions are `Number`, `Complex` and `Decimal128`.

    Fires only when BOTH sides resolve to a known KIND and the pair is not in
    `_E2002_OK`. Deliberately silent on:
      · two types of the same kind — widths and signs are E2007 / E10096's,
        and firing here too would replace a precise message with a generic one
        (measured: it stole float->int from E2007 until `(_K_INT, _K_FLOAT)`
        was added to the OK set);
      · `number` / `complex` / `decimal128` / `opaque` and their backing value
        classes — each has a conversion surface, and widening a primitive INTO
        a `number` is implicit and legal (I.D.g);
      · ENUMS and type parameters — enum-to-int is legal and is one of the
        named hazards of the original deferral;
      · arrays and N-D declarations, and `=@` reference bindings (E2048 /
        E2075 own those).

    `$!` reaches here already typed `String` (expr_typing types it from
    I.M.i(c)), so `int myerr := $!` is caught by the ordinary LHS/RHS path
    rather than by anything pipe-aware — which is the point: the token is
    ordinary once it carries its type."""
    if declared is None or init is None:
        return
    declared_name = getattr(declared, "name", None)
    if declared_name in (None, "?"):
        return
    # Phase 4d.3 — inside a conversion operator, a crossing INTO the type the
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
    # here and were then refused by clang (three of the matrix's 71 BROKEN rows).
    #
    # The CODE is E10096, not E2002 — this arm is the one place the boolean
    # crossing was reported differently at a DECLARATION than at an assignment,
    # return or argument, all three of which already say E10096 through
    # `report_refused_conversion`. Which of the two to keep is settled by what
    # each says: E2002 is "RHS type incompatible with declared type" and its
    # remedy is `int32 x = 42` — a shape complaint with no door in it, while a
    # crossing IS a conversion question and E10096's remedy names the door and
    # `docs/CONVERSIONS.md`. So the four arms now agree, and they agree on the
    # conversion code. (Phase 8 family #4, Brian 2026-09-19.)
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
    # `binary` VALUE is not that. (2026-09-08, the five octet refusals.)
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
    """E2002: VarDecl RHS type must match declared LHS type.

    LITERAL RHS is handled here directly:
    - `int32 x = "hello"` (StringLit into a primitive numeric)
    - `String s = 42` (IntLit/FloatLit/BoolLit into String)
    - `boolean b = "yes"` (StringLit into boolean)
    - `String s = TRUE` (BoolLit into String)

    NON-LITERAL RHS is `_check_vardecl_string_primitive` below. This docstring
    used to say that case was "deferred — Part F (implicit widening) + C2
    (inheritance dispatch) + a proper compatibility lattice are needed to avoid
    kernel false positives". Part F LANDED, and the deferral outlived it: the
    numeric lattice is already decided for a non-literal RHS by E2007 and
    E10096, so what was left was not a lattice but a short residue that reached
    clang or compiled silently. Lifted 2026-09-03; see that function.

    CONSTANT decls have a dedicated literal-type validator.
    """
    if getattr(stmt, "is_constant", False):
        return
    init = stmt.init
    if init is None:
        return
    declared = stmt.type
    # NON-LITERAL RHS: one bounded family, not the general lattice.
    #
    # The deferral above is real — cross-width, enum-to-int and
    # generic-iterator patterns need Part F before a general check can run
    # without false-positiving the kernel. But every hazard it names is
    # NUMERIC or CLASS shaped. `String` against a primitive is neither: there
    # is no implicit conversion between them in either direction, at any
    # width, through any hierarchy. So this one pair is decidable today.
    #
    # It is worth deciding, because the whole family reached clang. Measured
    # 2026-09-03, every one of these produced E9028 and no analyzer
    # diagnostic: `int myerr := s`, `int myerr = s`, `int32 x := s`,
    # `boolean b = s`, `float64 f = s`, `String s := n`. The literal path
    # rejects `int32 x = "hello"` and always has — and its battery case uses
    # exactly that literal, so the code fired, coverage stayed green, and the
    # variable form was never covered.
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
    """The integer value of an integer-literal init, honouring a leading
    unary minus (`int8 x = -200`). None when the init isn't a plain integer
    literal (variable / method-call / compound expression RHS is out of scope —
    those need full constant-folding the analyzer doesn't do in V1)."""
    if isinstance(expr, INTEGER_LITERALS):
        return expr.value
    if isinstance(expr, UnaryExpr) and expr.op == "-" and isinstance(expr.expr, INTEGER_LITERALS):
        return -expr.expr.value
    return None


# The range table moved to `primitives.int_range` on 2026-08-24 so the TYPER can
# ask the same question (an integer literal adopts an operand's type when its value
# fits). Kept as a local name so the call sites below read unchanged.
_int_type_range = primitives.int_range


# ── Part F — numeric coercion (literal polymorphism, widening, narrowing) ─────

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
    """Fold a compile-time-constant numeric expression to its Python value
    (`int` or `float`), or None when `expr` is not a numeric constant. Folds
    integer/float literals, a leading unary `-`, and `+ - * ~/ %` (and `/`,
    which yields a float) over constant operands — so `100 + 28` folds to 128
    and the range check below sees the post-fold value (constitution §28.3)."""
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
    # "does not fit". (2026-08-25: `^` and `!` were the only arithmetic the folder
    # did not know, which is why `int32 i = 3! ^ 2` could not be range-checked and
    # reported a narrowing instead.)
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
                    # `7 / 2` is 3); by zero is the runtime PANIC, not a fold (#549).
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
                # (a runtime PANIC, DESIGN_QUEUE #37, not a compile-time fold).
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
    """Max number of value bits the expression can provably occupy — derivable
    from a constant mask / modulo / right-shift — or None when not provable.
    Lets §28.3's 'narrowing only where the compiler can prove it safe' clause
    admit the bit-exact idioms (`x BAND 0xFFFFFFFF`, `x % 256`, `x RSHIFT k`)
    without an explicit conversion."""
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


# DEAD-CANDIDATE 2026-09-10 — its only reader was `_octet_offset_into_octet`,
# deleted in 61439742 after three green promotes; `_crossing_shape_of` reads
# `coercion.OCTET_ARITH` directly. Delete after a green full-suite run.
#     _OCTET_ARITH = coercion.OCTET_ARITH


def _is_bit_literal(node) -> bool:
    return isinstance(node, INTEGER_LITERALS)


# Largest finite float32 (2 - 2^-23) x 2^127. A folded double beyond this
# overflows to ±inf when narrowed to float32 (constitution I.C literal-fit).
# DEAD-CANDIDATE 2026-11-21 — float32's range is now judged by rounding
# (`_rounds_to_finite_float32`): a literal up to half an ULP above this rounds onto
# it, so the bare comparison refused FLT_MAX's own spelling `3.4028235e38`.
# _FLOAT32_MAX = 3.4028234663852886e38

# Decimal128 storage: int128 coefficient, int32 exponent (primitives.py I.D.i).
_INT128_MAX = (1 << 127) - 1
_INT128_MIN = -(1 << 127)
_INT32_MAX = (1 << 31) - 1
_INT32_MIN = -(1 << 31)


def _check_decimal_literal_range(init, source_file: str, line: int) -> None:
    """E1027 for a `decimal128` literal: its EXACT (coeff, exp) — value =
    coeff x 10^exp, decomposed from the raw lexeme (never binary float) — must
    fit Decimal128's int128 coefficient and int32 exponent. Bare literal only
    (a variable/compound RHS has no lexeme to decompose). Uses the SAME
    `decompose_decimal_lexeme` as `evir.build_ir` builds the value with, so the
    check and the construction cannot drift."""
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
    """True iff `expr` is a bare float literal (or its unary-minus) whose WRITTEN
    mantissa is non-zero — so a fold to exactly 0.0 means it UNDERFLOWED (`1e-400`,
    a typo), not that the author wrote zero (`0.0`, `0e5`). A compound expression
    (`1.0 - 1.0`) legitimately yields zero and is NOT a candidate."""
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
    """#56 — the FFI arm of I.F/§28.3 (2026-08-25).

    `FOREIGN::ev_str_find32(src, start, hlen, needle, nlen)` binds a C signature
    whose parameter widths are written out in the `.ev` (`int32 start, int32 hlen,
    ...`). Passing an int64 there narrows AT THE ABI BOUNDARY, and nothing saw it:
    the emitter writes a bare C call and the C compiler takes the implicit
    conversion without a word. A shim declared int32 while the caller now holds an
    int64 `.length` is exactly the shape this arm exists for.

    The stakes are higher than an ordinary in-language call. A narrowing between
    Envzn methods is a wrong number; a narrowing into a C function that then
    INDEXES A BUFFER with it is an out-of-bounds access — and the `FOREIGN BIND`
    declaration is the only place the compiler can see the C side's expectation at
    all, so if this arm does not check it, nothing does."""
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
            continue  # its address — no width to narrow (§19.2)
        dst = _declared(getattr(params[i], "type", None))
        if dst is None:
            continue
        src = resolved_of(expr_types, arg)
        if src is None:
            continue
        # TWO questions, and both must pass, because they are not the same
        # question. `_conversion_is_implicit` asks whether the conversion LOSES
        # information — the #56 width rule. It answers True for `int32 ->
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
    # The positive branch (Phase 9 of 11, step 4): every argument has its parameter
    # and every one was admitted (a refused one is not counted).
    if len(arguments) == len(params) and admitted == len(arguments):
        from compiler.analyze.acceptance.obligations import CALL_ARGUMENTS_CONVERT
        from compiler.analyze.acceptance.proof import vouch

        vouch(_program, call, CALL_ARGUMENTS_CONVERT, "arg_coercion")


def diagnose_arg_coercion(program, index=None) -> None:
    """#56 — the ARGUMENT arm, as a PROGRAM-level pass.

    Program-level, not per-statement, and for a specific reason: `_iter_method_calls`
    recurses into nested bodies, so calling it from the statement walk would report
    a call inside an IF once for the IF and again for the statement itself. The
    `call_type_args` pass next door has the same shape for the same reason."""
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
    # A PROGRAM-WIDE map of parameter names would be wrong, not merely loose:
    # `K` is pinned to `binary` in StringKeyedDictionary and ProHashDictionary
    # and constrained to `int32, int64, …` in IntKeyedDictionary. Resolving `K`
    # globally would hand the int-keyed dictionary a byte. So the owner is
    # recorded per CALL NODE, in one extra walk, and scoping stays exact.
    # The owner comes from the call's declaration chain on the shared node index
    # (Phase 7 step 9): `_calls_by_owner` walked METHOD, INIT and CLEANUP bodies
    # only, so a call inside a CONVERSIONS operator had no owner, and an argument
    # typed by the host's type parameter could not be resolved.
    # FOREIGN BIND signatures, by bound name. A `FOREIGN::name(...)` call parses
    # as `MethodCallExpr(VarRef("FOREIGN"), name, args)`, so the ordinary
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
    """The `octet_literal_adoption` PREPARE pass: an integer literal passed to a
    `binary` parameter (`append(0x3F)`, `append(0)`) adopts `binary`, and every
    later pass reads the adopted type.

    Same walk and same resolution as `diagnose_arg_coercion` — both go through
    `_argument_slots`, so the two cannot disagree about which slot an argument
    lands in. This pass only stamps; a literal that cannot adopt (out of range,
    or a non-zero DECIMAL spelling) is left as it is for `arg_coercion` to
    refuse. Until Phase 7 step 1 the stamp was written from inside that check,
    so a pass that ran before it saw `int64` where every pass after it saw
    `binary`."""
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
    """`t` with a pinned type-parameter name replaced by its primitive."""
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
    """`{call_node.nid: owning ClassDecl}` for every method call in the program.

    One pre-pass, so the argument check can ask what the CALLER's type
    parameters mean without changing `_iter_method_calls`' program-level shape.

    KEYED ON `nid`, NOT `id()` (2026-09-16). Every AST node carries a stable
    monotonic `nid` (ast_nodes.py) precisely so tables like this one do not key
    on a CPython object address: `id()` is only unique among LIVE objects, so a
    node that is garbage-collected can have its address reused by a later one and
    silently hand back the wrong owner. `test_nid_grep_zero.py` enforces the rule
    corpus-wide, and it caught this table.
    """
    out: dict = {}

    def walk(node, owner, seen):
        # The cycle guard keys on `nid` too. It could defensibly use `id()` —
        # every node is live for the duration of one walk — but then the file
        # would need a WHITELIST entry, and an exception is a thing future
        # readers must re-litigate. `nid` is exact here and needs no exception.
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
    """#56 — the ARGUMENT arm of I.F/§28.3.

    `matchesAt(int32 at, ...)` called with an `int64` narrows silently: the
    emitted C++ narrows implicitly at the call, so the analyzer said nothing and
    clang said nothing either — until a template instantiation forced the issue and
    clang reported it against emitted code the developer never wrote.

    This is the position that DOMINATES a width migration. `.length` became int64
    (item 4), and the idiom is to pass it — as a start, a count, a limit — into a
    method whose parameter is still int32. The declaration and assignment arms
    cannot see any of those sites."""
    if not ces._ces:
        return
    from compiler.analyze.support import Resolution

    slot_info: dict = {}
    why, slots = _argument_slots(
        call, expr_types, callee_index, callee_hier, caller_owner, slot_info
    )
    owner = _receiver_owner(call, expr_types)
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
        # method (§19.12), checked like any other with its `T` bound to the element
        # (2026-11-06). The array receiver was skipped outright, so `fs->append(d)`
        # narrowed a float64 into a float32[] with no diagnostic.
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
    """The positive branch (Phase 9 of 11, step 4): CALL_ARGUMENTS_CONVERT holds when
    EVERY argument has a judged slot and each one lands — an octet literal the
    language adopts, or a landing the width question allows and the admission rule
    ADMITS (`slot_verdict`; `slot_kind_fits` would also pass what it declines to
    judge). A call with no arguments that resolved has nothing to convert. The
    arguments in a variadic tail are boxed by design, whatever they are, so the
    slots before it are all a call with one owes."""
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
    """The ARGUMENT arm for `SUPER->m(args)`, whose receiver names no owner: the
    slots are the recorded parent method's parameters. A parameter whose declared
    type is not in this module's table (a dependency's parent) is not judged."""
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
    """(argument, parameter type, argument type) for a call on an array's own
    method: the one NativeArray / NativeNdArray method of that name and arity, its
    type parameter bound to the receiver's element. A parameter that mentions the
    type parameter any other way (`REFERENCE NativeArray[T] other`) is left to the
    instance's own lowering. None when the receiver is not an array, or when the
    method is overloaded at that arity (no guess at which one was meant); an empty
    list when the one method takes no arguments."""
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


def _receiver_owner(call, expr_types):
    """The declared type that owns the method a call names, or None."""
    from compiler.analyze.support import receiver_type_key, ARRAY_RECEIVER

    owner = receiver_type_key(call, expr_types)
    return None if owner is ARRAY_RECEIVER else owner


def _type_parameter_interface(call, parameter: str, caller_owner, index, name):
    """`(owner key, signature, resolution, atom type arguments)` for a call on a
    `parameter`-typed receiver that the call record resolved through T's qualifier
    (call_resolutions._type_parameter_callee), else None."""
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
    """Resolve `call` and return `(resolution, [(arg, dst, src), ...])` — each
    argument that lands in a judgeable parameter, with the parameter's type as
    the receiver binds it and the argument's own type. Shared by the
    `octet_literal_adoption` prepare and the `arg_coercion` check, so the two
    agree on every slot. The slot list is empty unless the resolution is
    RESOLVED."""
    from compiler.analyze.support import (
        Resolution,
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
    owner = receiver_type_key(call, expr_types)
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
    # against a parameter written `binary`. Until 2026-09-08 the bare `T` was
    # "out of scope" and every generic slot accepted every width — the probe
    # matrix's `Array[uint8]->append(int32 v)` compiled clean.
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
        # is `int32`. Until 2026-10-13 nothing bound it, so the slot arrived as a
        # bare name and was refused as a conversion (E10096) — except where some
        # OTHER declaration happened to use the same name for one of its own
        # parameters, which the guard below reads as "inherited" and skips. That
        # is why `echo[T]` compiled and `pick[A]` did not (gh #403).
        if head_name(dst) in method_tparams:
            dst = _bind_method_type_param(dst, method_tparams, call_type_args)
            if dst is None:
                continue  # unbound (a shape, or no type arguments — E2133's)
        # AN UNBOUND FOREIGN TYPE PARAMETER CANNOT BE JUDGED (2026-09-16).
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
    """What an INTEGER LITERAL argument meeting an OCTET parameter amounts to:
    `(verdict, literal)` where verdict is None (not this position), "adopt" (the
    literal fits and takes `binary`), 2147 (outside 0x00..0xFF) or 2136 (a
    non-zero DECIMAL spelling), and `literal` is the literal node under any
    unary sign. Pure — the prepare stamps an adoption, the check reports a
    refusal.

    An argument is the one literal position the typer cannot see a slot for —
    the callee is resolved after typing — so `bytes->append(63)` reaches this as
    an int64 literal against a `binary` (or a `T` bound to one). The rules are
    the octet pass's, applied at the one position it cannot reach."""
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
    """True for an integer literal an octet parameter ADOPTS — the positive half of
    `_octet_literal_verdict` (a refusal is reported by `_octet_literal_argument`)."""
    verdict, _literal = _octet_literal_verdict(arg, dst)
    return verdict == "adopt"


def _octet_literal_argument(arg, dst, source_file: str, call) -> bool:
    """True when an integer literal meeting an octet parameter has taken the
    position: refused here (E2147 / E2136), or adopted `binary` in the
    `octet_literal_adoption` prepare. Either way the width/kind checks that
    follow have nothing to say about it."""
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
    """Type-parameter names declared by interfaces ABOVE `owner` in its EXTENDS
    chain — the names `_bind_receiver_type_param` structurally cannot bind,
    because they belong to a parent's parameter list rather than the owner's.

    Deliberately NAME-based and deliberately small: it exists only to recognise
    "this slot is stated in a vocabulary we have not substituted", so the
    conversion check declines to judge rather than refusing a correct call.
    """
    from compiler.analyze.support import _TYPE_PARAMS_KEY

    out: set = set()
    for _name, _ent in (index or {}).items():
        if _name == owner or not isinstance(_ent, dict):
            continue
        out |= set((_ent or {}).get(_TYPE_PARAMS_KEY) or ())
    return frozenset(out)


def _bind_method_type_param(dst, method_tparams: list, call_type_args: list):
    """`A` at `pick[int32](8)` is `int32` — the mirror of
    `_bind_receiver_type_param` for a generic METHOD, whose parameters bind
    positionally from the call's explicit type arguments (I.K.ix(f): they are
    never inferred). `None` when the slot cannot be bound: a shape built on the
    parameter (`A[]`, `Pair[A]`), or a call whose type-argument count is not the
    declaration's, which is E2133's to report."""
    name = head_name(dst)
    if len(call_type_args) != len(method_tparams) or not is_bare(dst):
        return None
    return call_type_args[method_tparams.index(name)]


def _bind_receiver_type_param(dst, ordered_tparams: list, receiver_args: list):
    """`T` on an `Array[binary]` receiver is `binary`. A BARE type-parameter
    name only — `T[]`, `Pair[T]` and the rest keep their shape and stay out of
    scope, as before. Positional, which is how a class's type parameters bind."""
    name = head_name(dst)
    if name in ordered_tparams and len(receiver_args) == len(ordered_tparams) and is_bare(dst):
        bound = receiver_args[ordered_tparams.index(name)]
        return bound if head_name(bound) else dst
    return dst


def _check_octet_no_match(
    call, expr_types: dict, index, owner: str, name: str, source_file: str
) -> None:
    """NO_MATCH — several overloads, none accepting these argument types —
    stays silent in general (check (c) of the call-site checker, pending the
    assignability rule). ONE shape is named anyway: the position where every
    same-arity overload wants an OCTET and the argument is not one, or the
    reverse. That is `DynamicByteBuffer.append(uint8 v)` — the fifteen kernel
    sites CONVERSIONS.md §2e.i records — and no width rule will ever explain
    it better than I.D.i's own sentence. (2026-09-08.)"""
    args = list(getattr(call, "args", None) or [])
    bucket = (index or {}).get(owner) or {}
    candidates = [
        c for c in (bucket.get(name) or []) if len(getattr(c, "params", None) or []) == len(args)
    ]
    if not candidates:
        return
    from compiler.analyze.support import report_refused_conversion

    def _scalar_prim(t):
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
    """#56 — the RETURN arm of I.F/§28.3.

    E2017 already checks a RETURN against the declared return type, but by type
    NAME — it accepts any numeric where a numeric is declared, so `RETURNS int32`
    with an int64 expression passes. Width is exactly what it does not look at."""
    if not ces._ces or ret_type is None:
        return
    expr = getattr(stmt, "expr", None) or getattr(stmt, "value", None)
    if expr is None:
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
    """Build the `coercion.CrossingShape` the analyzer can see for one VALUE
    expression — the AST-side twin of whatever build_ir's Part B pass will
    read off an `IrExpr` later. Reproduces, without changing, the syntactic
    tests `_octet_offset_into_octet`/`_literal_mask_into_integer`/
    `_narrowing_is_provably_safe` used to run directly against `expr`; see
    `compiler/common/coercion.py` for what `coercion_kind` does with each field."""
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
        # MIXED-SIGN `+ - *` (Phase 8 family #2, Brian's ruling 2). Read off the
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
    """Does `src` -> `dst` need NO explicit conversion?

    THE single answer for every position — declaration, assignment, ARGUMENT and
    RETURN. Extracted 2026-08-24 when the argument and return arms were added:
    three copies of a conversion rule is how the same question comes to have three
    answers, and the widths only matter because they must agree everywhere.
    Reduced 2026-09-09 (Phase 4d.1) to the array/N-D and name-resolution
    early-exits — genuinely AST-shaped questions this function alone can see
    — plus a `CrossingShape` build; `compiler.common.coercion.coercion_kind` is now
    THE rule, shared with `build_ir`'s Part B pass, and names WHICH clause
    admitted the crossing instead of collapsing that to a bool.

    DEFAULT-DENY (I.F / §28.3): identical, or admitted by some clause of
    `coercion_kind`. Everything else is a conversion the developer must state.

    `src` and `dst` are RESOLVED types (Phase 8 of 11, steps 11–16)."""
    for t in (dst, src):
        if is_dynamic_array(t) or is_fixed_array(t) or is_ndarray(t):
            return True  # arrays / N-D are not a scalar conversion question
    from compiler.common.resolved_type import TypeKind

    if (
        getattr(src, "kind", None) is TypeKind.ENUM
        and primitives.get(primitives.canonical(head_name(dst) or "") or "") is not None
    ):
        # An enum into a primitive slot is never implicit: its integer is read
        # with `.value` (I.K.viii(a), Brian 2026-11-29).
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
    """The positive half of `_conversion_is_implicit`: two scalar primitives, and a
    clause of `coercion_kind` that names how the crossing is admitted. The other
    True answers there (an array, a name that is no primitive) mean "not this
    rule's question", which proves nothing (Phase 9 of 11, step 4)."""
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
    """Every nested statement under `stmt`, found STRUCTURALLY.

    An allowlist of attribute names was wrong here and the kernel proved it on
    the first run: `IfStmt` holds its THEN body in `if_clause.body` and its
    ELIF bodies in `elif_clauses[].body`, neither of which an allowlist of
    ("body", "then_body", …) reaches. A reassignment inside an `IF` was
    therefore invisible, the variable stayed "constant", and W10097 fired on
    five sites that were fine. Walking the dataclass fields cannot miss a
    carrier the way a hand-written list can. (2026-08-25.)"""
    import dataclasses as _dc

    if not _dc.is_dataclass(stmt):
        return

    def _from(v):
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
    """`name -> int` for locals given a compile-time constant and never written
    again in this body. Single-assignment only, and conservatively so: a name
    that appears as ANY assignment target anywhere in the body is dropped, with
    no flow-sensitivity, so a value that is true only on some paths cannot leak
    in. That is the whole environment — no fields, no parameters, no call
    results.

    NOT memoised. `MethodDecl` carries no `nid`, and keying a cache on `id()`
    is exactly what `test_nid_grep_zero` forbids — node identity is `nid` or it
    is nothing. Recomputing is affordable because the only caller reaches this
    AFTER establishing that the statement is arithmetic into an integer slot,
    which is a small minority of statements."""
    consts: dict = {}
    written: set = set()

    def walk(stmts):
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
    """W10097 at a slot whose arithmetic RHS provably leaves the slot's range."""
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
        # (2026-09-10: without this arm the same walk that warns on `binary d =
        # top + one` said nothing about `char over = nearMax + one`.)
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
    # refined interval lies wholly outside it. Until 2026-09-10 this fired on
    # a PARTIAL excursion too (`refined.lo < lo or refined.hi > hi`), which for
    # an integer slot was masked by E2007 on the same line (a same-width
    # partner is TOP, so the refined interval was the base one and the guard
    # above already silenced it) but on a char offset — no narrowing error to
    # hide behind — warned "provable overflow" on `char back = digit - seven`
    # with `digit` unknown. The code's own name is the rule.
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
    """#56 (W10096) — the ASSIGNMENT arm of I.F/§28.3.

    `_check_numeric_coercion` below is called from the `VarDecl` branch and has
    no assignment counterpart, so `int32 x = big` is E2007 while `x = big`
    truncates in silence — the emitted C++ narrows implicitly, so clang says
    nothing either. This closes that half.

    DEFAULT-DENY: the two types must be identical or the conversion must be
    ADMITTED by `primitives.assignment_admits` (which consumes `widens_to` and
    adds the edges ruled 2026-08-23). Everything else is reported.

    Ships as a WARNING behind a ratchet: the corpus has sites that cannot be
    written correctly until the total truncating cast exists, and a check whose
    remedy is unwritable is not a check. The §28.3 `prove safety` carve-out is
    shared with the declaration arm so a mask/shift-bounded narrowing stays
    silent in both positions."""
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
    # argument arm E2021, and the assignment arm had nothing (Phase 8, the
    # char matrix's 3 `asg intoPartner String` BROKEN cases). Only the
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
    # `int64 x = <too big>` is (Brian, 2026-09-24 — until then the assignment
    # arm reported the generic E10096 conversion instead), and `n = <big>` for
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
    # replaces. Step 5's test is "does this site hold the span of the offending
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
    """Part F: type-check a numeric initializer against its declared type.

    A compile-time constant initializer is checked by VALUE — it must fit the
    declared integer range (E1027), after constant folding. A non-constant
    typed value must either match the declared type or widen to it implicitly
    (`_can_widen`); narrowing or sign-mixing requires an explicit conversion and
    fires E2007. Float targets accept any numeric constant. Non-numeric or
    unresolved targets are left to the existing type checks."""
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
    # the source was ever looked at (2026-09-08; the probe matrix's
    # `assignTo_decimal128` compiled and clang refused it).
    # Only the TARGET KINDS the arm below never judges: it returns on `decimal`
    # after the literal range check and on every kind outside its list
    # (`number`, `complex`, `opaque`, `char`, ...). Integer and float targets
    # take the ordinary path, where the mask and offset admissions get their
    # say before anything is refused (`uint64 b = t BAND 0xFF` is a number).
    # A LITERAL adopts its slot (`char lf = 0x0A`, the kernel idiom) and the
    # fit rules own it; only a typed octet VALUE is the refusal here.
    # Phase 4d.3 — with ONE exception, stated here rather than routed through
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
    # with the sentence about code units. Without this guard B4's new char/char
    # refusal fires first and fatally, and the reader gets a width message for
    # a code-unit problem. (Phase 8.)
    if dprim.kind == "char" and isinstance(init, CharLit):
        _check_char_literal_fits(declared, init, source_file, line)
        return

    # A CHAR / BOOLEAN / OCTET source into a VALUE-CLASS-BACKED slot
    # (`number`, `complex`, `decimal128`) has no door either, and the kind
    # filter below returns on all three target kinds before the source is
    # ever looked at — which is how `number x = c`, `decimal128 x = c` and
    # `complex x = c` reached clang (Phase 8, the char matrix's 9 `dcl
    # intoPartner` BROKEN cases). The ASSIGNMENT arm already refused them
    # (`_conversion_is_implicit` -> `coercion_kind` has no such edge); only
    # the declaration arm was silent. Widening a NUMBER into a `number` stays
    # implicit (I.D.i(g)) — this refuses the three kinds that carry no
    # numeric meaning at all, not the numeric lattice.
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
    # `char` joined this list 2026-09-10 (Phase 4d.3b, gh #285): a code point
    # slot is checked like any other, so a plain integer landing in one is a
    # crossing with no door (E10096) and the OFFSET spelling `'0' + d` is what
    # states the intent. A char LITERAL still adopts its slot — the folded-
    # constant branch below has no `char` arm and returns.
    # REVERTED 2026-09-20, same day: `number` and `complex` were REMOVED from this
    # list again. R5's aim was right — one crossing must not get two answers by
    # position — but it was made to agree on the WRONG side. `docs/CONVERSIONS.md`
    # §2g is explicit: "Widening *into* either is implicit/total", and its table
    # registers `int8…int64 / uint8…uint32 / float* / number` -> `complex` as `INTO`
    # ✓total. So `complex a = n` MUST admit; judging it here refused a documented
    # total widen and broke `smokes/complexSmoke` (`complex ubc = ubig`, the #38
    # case that a complex part is a plain `number` of ANY kind). PROD admits that
    # declaration and always has.
    #
    # The REAL defect R5 found is still open and is on the other arm: ASSIGNMENT
    # (`b = n`) refuses the same documented widen, because `coercion.coercion_kind`
    # carries no WIDEN edge into a value class for a NON-constant source — only
    # `CONST_FITS` for a folded one. Closing it properly means adding that edge so
    # both arms admit, which stamps an `IrCoerce` on a path that today has none.
    # That is a design decision, not a cleanup, so it is Brian's. `decimal` stays
    # in the list below: R5's decimal128 half was genuine (`decimal128 d = f32`
    # reached clang as `no viable conversion from 'double' to 'Decimal128'`).
    #
    # `number` and `complex` JOINED this list 2026-09-19 (Phase 8 family #3,
    # Brian's rulings R1 and R5), and `decimal` stopped returning early below.
    # Those three destination kinds were the last that this arm never judged, and
    # they are exactly where the float matrix's remaining BROKEN rows lived:
    # `decimal128 d = f32` compiled here and clang answered `no viable
    # conversion from 'double' to 'Decimal128'`, at a declaration, an array
    # element read and every array shape. R5's point is sharper still — the
    # ASSIGNMENT arm has refused all three all along, so `complex c = f32`
    # admitted while `c = f32` was E10096: one crossing, two answers, decided by
    # which line the developer wrote it on. This list is what made the
    # declaration the odd one out.
    #
    # `opaque` is deliberately NOT here. It is the type-erasure primitive and is
    # STRUCK from the Phase 8 worklist — everything crosses into it by design, so
    # a default-deny at this slot would be a rule nobody has ruled on.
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
    #    into an integer, which is the conversion rule's below (#549: `int32 x =
    #    1.0 / 2.0` was range-checked and truncated in silence).
    val = _fold_const(init)
    if isinstance(val, float) and dprim.kind in ("signed_int", "unsigned_int", "binary"):
        val = None
    if val is not None:
        if dprim.kind == "binary":
            lo, hi = _int_type_range(dprim)
            if lo is not None and (val < lo or val > hi):
                # An octet's own sentence for its own range — `binary b =
                # 0x1FF` is "fits no octet", not the generic E1027. (2026-09-08)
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
    #    uses (Brian, 2026-08-23: "let and assign should follow the same rules").
    #
    #    It used to bail here on any source outside the widening lattice — "not a
    #    (resolved) widenable numeric value — not our concern" — which is how a
    #    declaration passed silently on nine of the twelve primitive kinds while
    #    an assignment one line later reported them.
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
    # RETIRED 2026-09-18 (Phase 8, Brian's char ruling B4) — a CHAR source into
    # a CHAR slot used to return here and leave the crossing to the W10095
    # WARNING, which exempted `char16 -> char32` outright. The ruling makes a
    # cross-width char conversion the DOOR, not a warning: widening
    # `char8 -> char16 -> char32` is `INTO`, narrowing is the fallible `AS`,
    # and neither is ever implicit. `coercion_kind` already refused every
    # char/char pair (`admission_kind` has no such edge), which is why the
    # ASSIGNMENT arm has reported E10096 on all nine pairs all along while the
    # declaration arm warned on some and said nothing at all on others. One
    # code per rule: E10096 is it, and the W10095 fire sites go with this
    # return (catalog entry retired below).
    # _sp = primitives.get(sname)
    # if dprim.kind == "char" and _sp is not None and _sp.kind == "char":
    #     return
    # THE single rule (Phase 4d.1, `compiler/common/coercion.py`), shared with the
    # assignment/argument/return arm's `_conversion_is_implicit`: identity,
    # widen, reinterpret, the §28.3 'prove safety' narrowing carve-out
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
    # when W10096 is promoted (Phase 5).
    if sname in _NUM_WIDEN and dname in _NUM_WIDEN:
        # `at=init` — the INITIALIZER is what the remedy replaces
        # (`int32 n = big AS int32`), exactly as the E10096 arm below does. This
        # site reported at column 0 with no caret until 2026-08-24, which made a
        # narrowing in a long declaration a hunt rather than a pointer.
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
    """The declaration fold arm's integer-range rule, for the ASSIGNMENT arm: an
    integer literal (a leading minus honoured) outside an integer slot's range is
    E1027 on the literal, and outside an octet's is E2147, the octet's own
    sentence — the same two codes `_check_numeric_coercion` fires for a
    declaration, so `x = <too big>` and `int64 x = <too big>` agree."""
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
    """An integer literal stored as a float lands on a finite value: float64's range,
    or a float32 slot's under round-to-nearest (`_rounds_to_finite_float32`). True
    for anything that is not an integer literal."""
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
    """E1027 for an INTEGER literal whose destination stores it as a float: a
    `float32`/`float64` slot, or a `number`/`complex` slot, where a literal too
    large for any integer arm becomes a float64 (`literal_types._value_class_arm`
    — `number` must take `18446744073709551616` exactly as it takes
    `1.8446744073709552e19`). The one value that cannot land is one past the
    type's finite range: it would be infinity, and NaN/Infinity are never
    developer-assignable through a literal. Shared by the declaration and the
    assignment arm so `number n = <big>` and `n = <big>` answer alike.

    Until 2026-09-24 neither arm asked: the fold arm had no `number`/`complex`
    branch and the assignment arm no range check at all, so `float64 x = <2^128>`
    reached clang as an integer literal it could not represent, and `10^400`
    was admitted in all three kinds."""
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
    """A float value lands on a FINITE value of the float type `dprim`: not
    infinite or NaN, inside float32's range when the slot is float32, and — for a
    bare literal whose written mantissa is non-zero — not underflowed to zero."""
    return not (
        math.isinf(fv)
        or math.isnan(fv)
        or (dprim.bit_width == 32 and not _rounds_to_finite_float32(fv))
        or (fv == 0.0 and _literal_is_nonzero_float(init))
    )


def _rounds_to_finite_float32(fv: float) -> bool:
    """`fv` rounds (to nearest) onto a finite float32. A value up to half an ULP above
    float32's largest finite value rounds DOWN onto it: `3.4028235e38`, the shortest
    spelling that round-trips FLT_MAX, is a float32 literal, not an overflow."""
    import struct

    try:
        struct.pack("<f", fv)
    except OverflowError:
        return False
    return True


def diagnose_literal_fit(program, index) -> None:
    """E1027 on a float literal wherever it sits, and an integer literal a float
    slot stores (Phase 9 of 11, step 4). A declaration judged its own initializer
    and nothing else, so `half(1e400)` and `c = 1e400` reached clang as `inf.0`,
    `RETURN (1e50)` from a float32 method became infinity, and `x > 1e-400`
    compared against an underflowed zero. The type a literal adopts is its slot's;
    a decimal128 literal is judged exactly, from its lexeme. Each literal that
    lands vouches LITERAL_FITS_SLOT."""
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
    """E1027 (Bug #131): an integer literal assigned to an integer-typed local
    must fit that type's range. The literal value is statically known and the
    declared width is at the decl site, so an out-of-range literal is decidable
    here — without this it flows verbatim into the emitted C++ and only clang
    rejects it (opaque 'integer literal is too large')."""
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
            # the octet's own sentence for its own range (2026-09-08)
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
    """E2019: arithmetic operator (-, *, /, %) is not valid for the
    operand type. Narrow scope — fires when either operand is `String`.
    `+` on String is concatenation (legal). Class-typed operands route
    through Bug #57's E2060 (emitter)."""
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
    """E2022: all elements of an array literal must share the same
    type *kind*. Mixed-kind literals (`{1, "two", 3}`) fire. Skip
    when fewer than two elements have known types, when all known
    types are the same name, or when the mix is purely primitive
    (Part F widening will normalize). Class element kinds with
    different class names fire — `{a, b}` where `a` is `Foo` and
    `b` is `Bar` is a clear mistake."""
    if not expr.elements or len(expr.elements) < 2:
        return

    def _kind(name: "str | None") -> str:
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
    # Pure primitive cohort: defer to Part F widening.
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
    """Each ELEMENT of an array literal crosses into the slot's ELEMENT type,
    and takes the SAME admission a scalar `P x = m` takes.

    Phase 8, the char matrix's largest BROKEN class (78 of 133 cases). The
    analyzer types the elements against the slot's element type
    (`expr_typing._type_array_lit`'s `element_ctx`), but neither the
    declaration nor the assignment arm ever ran the conversion check PER
    ELEMENT — so `char16[] xs = [c32]` and `number[] ns = [c]` reached clang,
    which refused them (`-Wc++11-narrowing`, "no matching constructor").
    4c closed the one octet shape (`binary[] bs = [n]`, E2145) in
    `octet_diagnostics`' own `ArrayLit` arm; this is the same door for every
    other element kind, so the element position reports exactly what the
    scalar position reports: E10096 for a numeric narrowing, E2139/E2145 at
    the octet boundary, E2150-adjacent refusals already handled upstream,
    E2002 where the element is not a primitive at all.

    A LITERAL element is skipped: it adopts the slot as every literal does,
    and the by-value fit rules (E1027/E2147/E2022) own it."""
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
    """E2025: comparison `==` / `!=` / `<` / `<=` / `>` / `>=` operands
    must be type-compatible. Narrow scope — same as E2017: fires only
    on obvious-mismatch tiers (primitive↔String, primitive↔class,
    String↔class). Skip primitive↔primitive (Part F widening) and
    class↔class (C2 inheritance). Unknown operand types pass through."""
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
        if name == "String":
            return "string"
        if primitives.is_active(name):
            return "primitive"
        return "class"

    lk = _kind(lname)
    rk = _kind(rname)
    if lk == rk:
        # primitive↔primitive deferred to Part F; class↔class to C2.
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
    """E2062 (Bug #132): a Stdio print builtin called with the wrong number of
    arguments — e.g. `printline("hello", 5)` (printline takes one String). Gated
    on the receiver resolving to the `Stdio` singleton (the bare-call auto-route
    `printline(...)` → `MethodCallExpr(VarRef("Stdio"), …)`, or explicit
    `Stdio->printline(…)`) so a user class with its own print method is unaffected."""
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
    """E8008: a String-specific method (substring, toUpper, toLower,
    trim, split, ...) called on a non-String primitive receiver. The
    detector's method list is curated — only methods that are uniquely
    String's surface (not shared with Array / Dictionary / kernel
    classes) trip the check. Receivers whose type is a class are
    skipped here and flow to C4 (E7019 method-not-found)."""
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
        # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
        #   or getattr(t, "is_brace", False)):
        return
    if ces._ces:
        ces._ces.report_fatal(8008, source_file, getattr(expr, "line", 0) or 0, 0)
    raise ValueError(
        f"[E8008] String method `{expr.method}` called on a non-String value of type `{name}`."
    )


def _check_non_object_field(expr: FieldAccess, expr_types: dict, source_file: str = "") -> None:
    """E2024: field access (`obj.field`) on a primitive *scalar* type.
    Numbers, booleans, and chars carry no fields. Array-like shapes
    (open `T[]`, fixed `T[N]`, SSO `T[N+]`, set-storage `{T}`,
    dict-storage `{K: V}`) expose `.length` / `.iterator` / etc. and
    are skipped. SelfRef receivers and enum-case access patterns
    pass through naturally."""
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
        # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
        #   or getattr(t, "is_brace", False)
        or is_ndarray(t)
    ):  # #31 ND arrays carry .rank/.count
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
    """E2023 (Bug #134 callPrimitive): a method call on a primitive receiver.
    Per §4 the primitives carry no methods — number/width/text conversions go
    through the `Convert` singleton, arithmetic/comparison through operators —
    so `a->foo()` where `a` is `int32` is always invalid. The sibling of the
    E2024 field-on-primitive guard, with two extra carve-outs the field check
    doesn't need:
      - `String` — a value type with a real method surface (substring, etc.).
      - `opaque` — the Part-G primitive that DOES expose instance methods
        (`loaded`/`clone`, plus the `wrap`/`unwrap` static-style dispatch).
    Array-like shapes carry `.iterator()`/etc. and are skipped."""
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
        # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
        #   or getattr(t, "is_brace", False)
        or is_ndarray(t)
    ):  # #31 ND arrays carry container methods
        return
    # The UNSAFE handle primitives (HANDLE / MUTEX / CONDVAR) are not in the
    # primitive table, so `is_active` misses them, and they carry no methods
    # either: a handle is stored, tested, cleared and handed to C, never
    # dereferenced from Envzn (I.D, 2026-11-02). Before this the call reached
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
    """E2056 (Bug #134): subscript `obj[i]` on a scalar primitive. Mirrors the
    E2024 field-on-primitive guard: array-like shapes (open / fixed / SSO /
    storage / brace) and non-primitives (String, Dictionary, classes) carry
    structured indexing and are skipped; only a bare scalar primitive
    (int / float / char / byte / boolean) fires."""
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
        # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
        #   or getattr(t, "is_brace", False)):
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
    """E5018 (Bug #285): a statically-negative literal subscript (`arr[-1]`) on a
    GENUINE indexed sequence — a raw/fixed/SSO/storage value-array, the `Array`
    wrapper, or String/ByteBuffer (+ dynamic/view forms). NOT fired on a class's
    user `operator[]`, whose parameter is a KEY (a signed-int dict key of -1 is
    valid). Moved here from the parser, which had no receiver type and so
    false-positived on dict subscripts."""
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
        # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
        #   or getattr(t, "is_brace", False)
        or template_uses.head(t) in _NEG_INDEX_SEQUENCE_NAMES
    )  # M2
    if is_sequence:
        ces._ces.report_fatal(
            5018, source_file, getattr(expr, "line", 0) or getattr(expr.obj, "line", 0) or 0, 0
        )


def _resolve_super_init(
    stmt: SuperInitStmt, cls, expr_types, classes_by_name, src: str = "", hier=None
) -> None:
    """Record the parent INIT that `SUPER(args)` resolves to, as
    `resolved_init_params`: the same overload decision a CREATE records.

    The candidates are the IMMEDIATE parent's OWN INITs and nothing above it:
    `SUPER` names the parent, never a grandparent (Brian, 2026-10-19). The callee
    index deliberately merges the EXTENDS chain into each class's INIT bucket, so
    asking it here made a correct `SUPER(message)` AMBIGUOUS wherever parent and
    grandparent both take a String (OutOfMemoryError -> ResourceExhaustedError
    -> Error). Nothing is recorded when the resolver cannot decide; the target
    then stays unstated and no reader may guess it."""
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
    # A qualified parent is its module's class (Phase 8 of 11, step 6b); the joined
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
        # check (c), as for a CREATE (lens lowering Phase 3, step 2, F9: Phase 3
        # lowers SUPER to a call of the parent's INIT helper, where `SUPER(TRUE)`
        # against INIT(int64) would widen silently).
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
    """E6098 at the SUPER statement (spans protocol), naming the parent's own
    INITs so the developer sees what SUPER can reach."""
    if not ces._ces:
        return
    from compiler.common.ces import RecoverableError

    def _sig(ii):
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
    """(index, argument, its type, the parameter's type) for the first argument
    that may not land in its parameter of a RESOLVED signature, else None. The
    argument-fit half of a call (check (c)), shared by CREATE and SUPER: a lone
    candidate resolves on arity alone, so whether its arguments fit is asked here.

    `expr=a` carries the literal carve-out: a literal has no inherent width and
    adopts the slot it lands in, so `CREATE Widget(7)` stays legal against an
    int32 parameter. BOTH questions, as at the FFI boundary: `_conversion_is_
    implicit` owns width (and the literal / provably-safe carve-outs the language
    already grants), `slot_fits` owns whether the value may land in that slot at
    all — the second is what sees `String -> int32`, which is no narrowing and so
    invisible to the first. An unbound type parameter is not a type and is skipped."""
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
    """(index, argument) for the first argument the admission rule definitely
    REFUSES in its parameter, else None. Stricter than `_first_unfit_argument`,
    whose width question lets a literal adopt an array parameter's ELEMENT type
    (`5` into `REFERENCE char32[]`): only proven types and a REFUSED verdict count,
    so an argument the rule declines to judge never blames a candidate."""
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
    """`_first_unfit_argument`'s positive branch, strictly (Phase 9 of 11, step 4):
    every argument has its own parameter, both types are proven, the width question
    allows it and the admission rule ADMITS it. What that check skips — an untyped
    argument, a parameter typed by an unbound type parameter, a variadic tail — is
    not judged, so it proves nothing."""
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
    """The positive branches of the INIT resolution (Phase 9 of 11, step 4): the
    resolver chose exactly one INIT, or the class declares none and the CREATE
    passes nothing — the implicit default construction this check never judges.
    A STRUCT is built from its field list, which the resolver answers RESOLVED for
    any argument count: it is proven only when the count is the field count."""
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
    """E2057 (Bug #134): a CREATE whose argument count matches no INIT on the
        target class. A `PANIC Cls(args)` is the same call and comes here too.

        M4 of the merge back into the main flow. `CREATE Foo(args)` resolves to an
        INIT declaration and is a call site like any other (Brian, 2026-08-28), so it
        now asks the same resolver every other call site asks. That drops two
        restrictions this arm carried: it fired only for classes in `local_classes`,
        and a QUALIFIED head (`dep::Type`, Bug #315) returned early because the bare
        name could not be trusted against a local table. The resolver indexes
        dependencies under their qualified owner, so a `dep::Type` head resolves
        honestly rather than being skipped.

        Unchanged: no INIT at all means implicit default construction and is not
        judged, a variadic INIT means open arity, and a shortcut CREATE whose
        class_name the parser never filled has no target to resolve against.

    E6072 lived here until 2026-08-28 and is retired: it hardcoded
        "String has no INIT taking a String", which Phase 1 of the text/binary
        reconciliation made false. Argument-type matching for every call and every
        constructor is the universal call-site checker's job, not a per-class
        special case here."""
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
    # else the bare name (Phase 8 of 11, step 6b); a PanicStmt (the other node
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
    # instead of each ranking the same-arity INITs again (fallback census, #76).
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
    # gh #528: a STRUCT is built from its field list, and the resolver answers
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
    # rather than folding into the general conversion diagnostic (Brian,
    # 2026-09-01).
    #
    # This had NO check at all. E6072 was retired on 2026-08-28 for asserting a
    # per-class String fact, and its docstring named the universal checker as the
    # successor; until now `CREATE Widget(s)` against `INIT(int32 n)` reached
    # clang as `no matching constructor`.
    #
    # The rule is `slot_fits` — exact type, else an inherited or implemented
    # supertype, else a widening the analyzer already admits — the same predicate
    # the destructure, pipe-slot and lambda checks ask. NOT
    # `_conversion_is_implicit`, which answers only whether a conversion loses
    # information and so says True for `String -> int32`: a cross-KIND landing is
    # not a narrowing, which is exactly why it saw nothing here.
    # NO_MATCH WITH ONE SAME-ARITY INIT IS STILL CHECKABLE (2026-09-16).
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
            # `_ev_init`" (2026-11-30). When all candidates blame the SAME argument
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
        # UNDECIDABLE until #76 monomorphization binds them.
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
    """E7018 (Bug #218): a method call whose argument count matches no method of
    that name on the receiver's class.

    M3 of the merge back into the main flow. This used to read `local_classes`
    directly and fire only when the receiver typed to a LOCAL class with the
    method declared DIRECTLY on it — inherited, interface, kernel and
    cross-module callees were all skipped as uncertain. The universal resolver
    walks the EXTENDS chain and indexes dependencies, PRIMITIVE blocks and
    FOREIGN binds, so `WRONG_ARITY` is now a decided answer rather than a guess:
    it means candidates of that name EXIST and NONE takes this many arguments.

    Variadics stay excluded (open arity) and every undecided resolution still
    declines — the rule that this never fires on uncertainty is unchanged; what
    changed is how much is now certain."""
    if not ces._ces or callee_index is None:
        return
    from compiler.analyze.support import (
        Resolution,
        receiver_type_key,
        call_arg_types,
        resolve_callee,
        ARRAY_RECEIVER,
    )

    name = getattr(expr, "method", None)
    if not name:
        return
    owner = receiver_type_key(expr, expr_types)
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
    """E2021 — arity matches but an argument's type-KIND mismatches the param's.

    Split out of `_check_method_call_args` by M3, which moved the ARITY half onto
    the universal resolver. Behaviour is unchanged: this remains the conservative
    cross-KIND check over a local class with a single arity-matching overload.

    It is a candidate for retirement — check (c) in `_check_arg_coercion` now
    subsumes it with a strictly stronger rule (`_conversion_is_implicit` over the
    resolved overload, not a kind comparison over a guessed one). Retiring it
    means migrating its TWO battery cases, so that is M6's job, not M3's."""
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
    # 3C.0 (#84): a param typed by the METHOD's own type parameter is just as
    # unjudgeable as one typed by the CLASS's — union both, or a generic method's
    # `T` param reads as a concrete class name and every call fires E2021.
    tparams = set(getattr(cls, "type_params", []) or []) | set(
        getattr(chosen, "type_params", []) or []
    )

    def _arg_kind(nm: "str | None") -> str:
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
        # miss the single-arity match above (#346).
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
    """E5026 — `T[]->equals(other)` where the element T is a class / value-class
    that does not IMPLEMENTS Equatable. Value-array primitive elements compare via
    memcmp / `==` (no Equatable needed) and are skipped; class / value-class
    elements compare element-wise via `->equals()`, so the element type must be
    Equatable or the emitted call has no method (a clang reject). A class is taken
    to satisfy Equatable when it declares `IMPLEMENTS Equatable` directly, or
    `Comparable` (the kernel's `INTERFACE Comparable[T] EXTENDS Equatable[T]`)."""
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
        # The positive branch (Phase 9 of 11, step 4): a number, a code point, an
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
    """E5015 — `Array[T]->append(arg)` where arg's type-KIND mismatches the
    element type T. Conservative kind-based (mirrors E2021): only an obviously-
    wrong cross-kind (string / primitive / class) fires, so primitive↔primitive
    widening and class↔class inheritance never trip it. The kernel is all generics
    (the E6009 lesson) — skip a generic (`type_params`), array, or unresolved
    element/arg type. Without this a wrong-type append slips to a clang reject."""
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
    """E2021 — a method call on an INSTANTIATED generic (`Set[int32, …]`,
    `Dictionary[String, …]`, …) where an argument bound to a TYPE-PARAMETER
    parameter type-KIND-mismatches the concrete type argument. Bug #247:
    `Set[int32, …]->add("string")` slipped past the analyzer and emitted C++
    that clang rejects (E9028) instead of a located diagnostic.

    The general E2021 path (`_check_method_call_args`) bails on kernel/dep
    classes (`local_classes.get` is None) and skips type-parameter params
    ("can't judge kind"). This generalizes the `Array.append` precedent
    above: read the receiver's resolved type-args, look the class decl up in
    `classes_by_name` (which DOES include kernel/dep classes), map its
    `type_params` → the type-args, substitute into a type-param param, and
    apply the SAME conservative cross-kind (string/primitive/class) test —
    so primitive↔primitive widening and class↔class dispatch never fire.
    Single arity match only; arrays / unresolved / type-param-valued args are
    skipped. Never fires on uncertainty (the E6009 false-positive lesson)."""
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
    """E2017: RETURN expression type must match the method's declared
    return type.

    V1 narrow scope — fires only on "obviously wrong" mismatches:
    String returned from a primitive-return method, primitive returned
    from a String-return method, primitive returned from a class-return
    method, and class returned from a primitive-return method. The
    primitive↔primitive case is deferred to Part F (implicit widening
    is V1 scope but lives in expr_typing's promotion table). The
    class↔class case is deferred to C2 (OOP class-table walks) where
    inheritance-aware compatibility lives.

    Multi-return + pipe-XOR + REFERENCE shapes have dedicated detectors
    elsewhere and are skipped here.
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
    # this widening (gh #469) is the other direction, a STATUS method returning
    # a value — `RETURN ($!)` handing back the failure's message String.
    if a_kind == "status" and d_kind != "status":
        return
    # Skip primitive↔primitive (Part F handles widening) and
    # class↔class (C2 handles inheritance / interface dispatch).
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
    """Number of value slots the method's declared return produces. 0 for a
    void method (no `RETURNS`); 1 + len(extra_returns) otherwise."""
    rt = getattr(method, "return_type", None)
    rname = getattr(rt, "name", None) if rt is not None else None
    if rt is None or rname in _VOID_RETURN_NAMES:
        return 0
    return 1 + len(getattr(method, "extra_returns", []) or [])


def _check_return_shape(stmt, method: MethodDecl, source_file: str = "") -> None:
    """E2052 / E2053 (Bug #134): a RETURN's value-count must agree with the
    method's declared return arity.

    - bare `RETURN` (no value) in a value-returning method → E2052.
    - a value returned from a VOID method → E2077 (its own code since
      2026-09-03; it was E2053's `void_returns_value` situation, but a VOID
      method has no RETURNS clause for a count to disagree with).
    - `RETURN (a, b, …)` whose value-count ≠ declared slot-count → E2053.

    Pipe-XOR and REFERENCE-returning methods are skipped — their RETURN shapes
    (return one alternative / a borrowed handle) have dedicated detectors and
    don't follow the plain slot-count rule.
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
    # SPANS PROTOCOL (#15): the RETURN statement IS the subject of both codes,
    # and it carries a full span. All three sites below reported `line, 0` with
    # no node, so the developer got a line number and no caret — in a method
    # that may hold several RETURNs, which is exactly the case these codes fire
    # on. `mname` names the method for the per-site detail. (2026-09-03.)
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
        # Closes the Bug #224 hole (this slipped through; E7006, the older
        # catalogued return-count code, is retired in favour of E2052/E2053).
        if slots == 0:
            # E2077 — a VOID method returning a value. Its own code since
            # 2026-09-03: not an arity disagreement, because there is no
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
    """L-15.2: set-algebra operators require Set-typed operands on
    both sides; element types must agree; class-element T must
    implement Cloneable.

    Skips when either operand's type is unknown (TypeRef("?")) — never
    fire on uncertainty.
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
    """Render a type for diagnostics — bare-name plus shape modifiers. A declared
    TypeRef renders as written; an expression's resolved type through the reading
    vocabulary, to the same text."""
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


# ── DEAD-CANDIDATE 2026-10-07 — the named-field descent `_walk_stmt` / `_walk_expr` used before
# Phase 7 step 9; replaced by `_expression_children` / `_walk_nested` / `_child_values`. Remove
# after a clean full-suite run.
# for attr in ("expr", "init", "cond", "from_expr", "to_expr", "step",
#              "iterable", "rhs", "scrutinee", "message"):
#     e = getattr(stmt, attr, None)
#     if e is not None and not isinstance(e, list):
#         _walk_expr(e, ctx)
# for attr in ("args", "values", "exprs"):
#     items = getattr(stmt, attr, None)
#     if items:
#         for e in items:
#             _walk_expr(e, ctx)
# # E4014 — a FOR loop counts, so its bounds must be whole numbers.
#
# # Statements with nested blocks — recurse via _walk_block.
# for attr in ("body", "else_body", "none_body", "finally_body"):
#     block = getattr(stmt, attr, None)
#     if isinstance(block, list):
#         _walk_block(block, ctx)
# for attr in ("if_clause",):
#     clause = getattr(stmt, attr, None)
#     if clause is not None:
#         cond = getattr(clause, "cond", None)
#         if cond is not None:
#             _walk_expr(cond, ctx)
#         inner = getattr(clause, "body", None)
#         if inner:
#             _walk_block(inner, ctx)
# for attr in ("elif_clauses", "when_clauses", "catch_clauses"):
#     clauses = getattr(stmt, attr, None)
#     if clauses:
#         for cl in clauses:
#             cond = getattr(cl, "cond", None)
#             if cond is not None:
#                 _walk_expr(cond, ctx)
#             inner = getattr(cl, "body", None)
#             if inner:
#                 _walk_block(inner, ctx)
#
# # Recurse into common child-bearing expression kinds.
# for attr in ("obj", "expr", "index", "value"):
#     child = getattr(expr, attr, None)
#     if child is not None:
#         _walk_expr(child, ctx)
# for attr in ("args", "elements"):
#     items = getattr(expr, attr, None)
#     if items:
#         for e in items:
#             _walk_expr(e, ctx)
#
# (arg_coercion) the call loop's head before the node index:
# _owner_of = _calls_by_owner(program)
# from compiler.analyze.support import _iter_method_calls
# for call in _iter_method_calls(program):
#     where = getattr(call, "source_file", "") or src_file
#     …
#                         _owner_of.get(getattr(call, "nid", None)))
