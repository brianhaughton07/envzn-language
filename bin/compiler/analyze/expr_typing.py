# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/expr_typing.py — expression typing
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.expr_typing
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The analyzer pipeline's typing pass: compute a `TypeRef` for every
#   expression node in every method/INIT body and stash the result on
#   `program.expr_types` (keyed by `id(node)`). Pure observation — no
#   diagnostics fire here. Downstream passes (operand checks, INTERNAL
#   receiver checks, set-algebra type checks, …) consume the side table.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Public entries:
#     - `type_program(program, tables)` — walk every class, INIT, method,
#       and produce the side-table `dict[int(id(node)), TypeRef]`.
#     - `reclassify_fixed_array_dims(program, tables)` — second-pass
#       pre-typing rewrite that promotes `T[N]` IntDim slots to
#       `ConstDim` when N is a class-scope CONSTANT name.
#     - `type_expr(expr, scope, tables, expr_types)` — single-expression
#       typing primitive; used by downstream passes when they need a
#       type for a synthesised expression.
#
#   `Scope` is the immutable per-point lexical context (locals,
#   parameters, fields, enclosing class/method/module). The walker
#   creates a child scope via `Scope.with_local` rather than mutating
#   in place — avoids snapshot/restore bookkeeping at block boundaries.
#
#   Internal core: `_compute_type` dispatches over expression NodeType,
#   delegating to receiver-aware resolvers (`_resolve_field_type`,
#   `_resolve_method_return_type`, `_resolve_index_type`) and operand-type
#   functions (`_binop_type`, `_unop_type`). Unknown types are returned
#   as `UNKNOWN_TYPE = TypeRef("?")` — a sentinel; consumers treat it as
#   "permit, no diagnostic" by convention.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   Side-table over AST mutation — keeps AST nodes pure data; keeps this
#   pass independently testable and safely re-runnable.
#   `_T_*` module-level TypeRefs for the common literal types (int32,
#   float64, boolean, char, String, STATUS) are pre-allocated and reused.
#   `_resolve_*` helpers return `UNKNOWN_TYPE` when the receiver type is
#   cross-module / unresolvable; concrete types are always preferred.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   UNKNOWN_TYPE                              — sentinel TypeRef("?")
#   class Scope                               — immutable lexical scope
#     lookup(name)                            — locals → params → fields
#     with_local(name, t)                     — return child Scope
#
#   ─ Fixed-array pre-pass
#     reclassify_fixed_array_dims(program, tables)
#     _reclassify_typeref(t, class_name, tables)
#
#   ─ Walkers
#     type_program(program, tables)           — public entry; builds side-table
#     _walk_block(stmts, scope, tables, …)
#     _walk_stmt(stmt, scope, tables, …)
#     type_expr(expr, scope, tables, expr_types)
#     method_decl_named(type_name, method_name, tables) — public lookup
#
#   ─ Typing core
#     _compute_type(expr, scope, tables, expr_types) — NodeType dispatch
#     _resolve_field_type(recv_t, field_name, tables)
#     _resolve_method_return_type(recv_t, method_name, tables, …)
#     _resolve_index_type(recv_t, tables)     — `[i]` element type
#     _binop_type(op, lt, rt) / _unop_type(op, t)
#     _element_type_of(iterable_expr, scope, tables, …)
#     _substitute_type_params(t, recv_t, type_param_names)
# ─────────────────────────────────────────────────────────────────────────────
"""Expression typing for the canonical Envzn compiler.

Computes a TypeRef for every expression node in every method/INIT body,
and stashes the result in a side table keyed by `id(node)`. Pure
observation — no diagnostics fire here. Later passes consume
`program.expr_types` for type-sensitive checks (float bit-cast, operand
checks, cross-module INTERNAL on receivers, set-algebra type checks).

Design choice: side-table over AST mutation. Keeps AST nodes pure data;
keeps this pass independently testable and safely re-runnable.

Unknown types (cross-module method-call results we can't resolve, or
literal kinds whose target type depends on context) are returned as
`TypeRef("?")` — a sentinel. Consumers treat unknown as "permit, no
diagnostic" by convention. Concrete types are always preferred when
they can be derived.
"""

from __future__ import annotations

import dataclasses

import contextlib
import copy
from compiler.analyze.templates import uses as template_uses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from compiler.common import literal_types
from compiler.common import primitives
from compiler.common import template_names
from compiler.common.spans import stamp_like
from compiler.common.ast_nodes import (
    INTEGER_LITERALS,
    restamp_nids,
    ArrayLit,
    AssertStmt,
    AssignStmt,
    BinaryExpr,
    BlockStmt,
    BoolLit,
    CharLit,
    ComplexLit,
    # Class shape
    ClassDecl,
    ConcurrentStmt,
    ConstDim,
    ConvertExpr,
    CreateExpr,
    CStyleForStmt,
    DoWhileStmt,
    DuplicateExpr,
    ArrayCellExpr,
    LayoutOfExpr,
    array_cell_element,
    EmptyLit,
    ExprStmt,
    FieldAccess,
    FloatLit,
    ForEachStmt,
    ForeignBlockExpr,
    ForInStmt,
    ForStmt,
    IdentityExpr,
    IfStmt,
    IndexedAssignStmt,
    IndexExpr,
    InterfaceDecl,
    IntLit,
    IsStatusExpr,
    IsValidExpr,
    LambdaExpr,
    LoopIterStmt,
    MatchStmt,
    MethodCallExpr,
    MultiAssignStmt,
    MultiIndexExpr,
    MultiReturnStmt,
    NdForEachStmt,
    NoneLit,
    OpaqueReceiver,
    PanicStmt,
    ParallelStmt,
    PipeResultExpr,
    RepeatStmt,
    ReturnStmt,
    SelfAssignStmt,
    SelfRef,
    SnapshotStmt,
    StacktraceStmt,
    StatusLit,
    # Expression nodes
    StringLit,
    SuperInitStmt,
    SynchronizedStmt,
    TryStmt,
    TypeRef,
    UnaryExpr,
    UnsafeStmt,
    UntilStmt,
    ValueMatchStmt,
    # Statement nodes (only those that introduce locals or scopes)
    VarDecl,
    VarRef,
    WhileStmt,
    type_by_nid,
)
from compiler.common.supertype_edges import (
    parent_declaration,
    class_parent_ref,
    parent_refs,
    class_interface_refs,
)

from compiler.analyze.symbols import DECLARATION_KINDS

if TYPE_CHECKING:
    from compiler.analyze.symbols import SymbolTables
    from compiler.common.ast_nodes import Program


# Sentinel TypeRef returned when typing can't proceed (cross-module
# method-call receivers we can't resolve, ForeignBlockExpr, etc.).
# Consumers should treat this as "permit, no diagnostic".
UNKNOWN_TYPE = TypeRef("?")

# Common concrete types reused by literal-typing rules.
_T_INT32 = TypeRef("int32")
_T_INT64 = TypeRef("int64")
_T_FLOAT64 = TypeRef("float64")
_T_BOOLEAN = TypeRef("boolean")
_T_CHAR = TypeRef("char")
_T_STRING = TypeRef("String")
_T_STATUS = TypeRef("STATUS")

# Kernel-baked parametric type names. These cannot host a fixed-array
# reclassification: `LinkedList[Token]` is a parametric instantiation,
# not a fixed-size array of LinkedList. User-declared parametric classes
# additionally appear in `tables.parametric` and are filtered there.
_KERNEL_PARAMETRIC_NAMES: frozenset[str] = frozenset(
    {
        # THE LAST-RESORT ANSWER when no kernel inventory was scanned.
        #
        # The live source is `tables.parametric`, merged from the kernel's own
        # headers at the lexer/analyzer seam — which is right, and which the four
        # drifted hand-copies this replaced were not. But it is EMPTY whenever there
        # is no kernel to scan, and a pass-unit test compiles a snippet with exactly
        # that. Read as authoritative, empty says "nothing is parametric", so
        # `LinkedList[int32]` stopped being a generic instantiation and became a
        # FIXED-ARRAY of LinkedList with bound int32 — emitted as
        # `EvArray<LinkedList, int32, _FIXED>`.
        #
        # So this list is not a mirror competing with the derivation; it is the
        # answer for the case the derivation cannot reach. Real builds never consult
        # it: `tables.parametric` is checked alongside and is a superset.
        "Set",
        "Queue",
        "Stack",
        "Deque",
        "LinkedList",
        "SortedList",
        "OrderedArray",
        "Iterator",
        "BidirectionalIterator",
        "Box",
        "Dictionary",
        "Array",
        "_cxxatomic",
        "_cxxsetiter",
        "_cxxmapiter",
    }
)

# Integer-family primitive type names that may serve as a fixed-array
# bound when used as a class-scope CONSTANT. Float, boolean, char,
# String CONSTANTs are rejected as bounds (fixed_array_diagnostics fires the
# diagnostic; reclassification just declines). Sourced from primitives.py.
_INTEGER_CONSTANT_TYPE_NAMES: frozenset[str] = frozenset(
    p.name for p in primitives.all_active() if p.kind in {"signed_int", "unsigned_int", "binary"}
)

# Numeric primitive type names — used by arithmetic operator typing
# (the meet rule defaults to the first operand's type if both are
# numeric, falls through to UNKNOWN otherwise). Includes `binary`
# (wrap-on-overflow modular arithmetic, same as uint8).
_NUMERIC_TYPES: frozenset[str] = frozenset(
    p.name
    for p in primitives.all_active()
    if p.kind in {"signed_int", "unsigned_int", "float", "binary"}
)

# ── the VALUE-CLASS-BACKED primitives and the arithmetic each one defines ────
#
# The analyzer's mirror of `build_ir/lower_expr`'s three operator maps
# (`_NUMBER_OP_METHOD`, `_DECIMAL_OP_METHOD`, `_COMPLEX_OP_METHOD`), which are
# the ground truth of what actually LOWERS. Kept here because the TYPER needs
# the same answer the lowering gives: an operator the backing class does not
# declare has no result type, and typing it anyway is what admitted 106 of the
# float matrix's BROKEN rows.
#
#   number      + - * / ~/     (`__op_plus__` … `__op_floordiv__`); NO `%`
#   decimal128  + - * /        (cohort-preserving); NO `~/`, NO `%`
#   complex     + - * /        (ℂ has no floor division); NO `~/`, NO `%`
#
# `^` is deliberately absent from all three: it is typed by `_power_type`, not
# by this arm, and E2084 already refuses a value-class operand.
VALUE_CLASS_ARITH_OPS: dict[str, frozenset[str]] = {
    "number": frozenset({"+", "-", "*", "/", "~/"}),
    "decimal128": frozenset({"+", "-", "*", "/"}),
    "complex": frozenset({"+", "-", "*", "/"}),
}

# Both spellings reach the typer: the lowercase primitive surface name, and the
# backing value-class name a literal / kernel field can carry.
_VALUE_CLASS_BY_NAME: dict[str, str] = {
    "number": "number",
    "Number": "number",
    "decimal128": "decimal128",
    "Decimal128": "decimal128",
    "complex": "complex",
    "Complex": "complex",
}


def _value_class_of(t: "TypeRef | None") -> "str | None":
    """Does:    names the value-class-backed primitive (`number`, `decimal128`,
             `complex`) a TypeRef stands for.
    When:    _power_type and _binop_type, choosing the value-class arm of operator typing.
    Expects: t: a TypeRef, or None.
    Returns: "number", "decimal128" or "complex"; None for None, for an array or N-D
             array, and for any other type. Arrays are not it: `number[] xs` in an
             arithmetic expression is the element-wise rule's question, and that
             arm is asked first.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None or getattr(t, "is_array", False) or getattr(t, "is_ndarray", False):
        return None
    return _value_class_of_name(getattr(t, "name", "") or "")


def _value_class_of_name(name: "str | None") -> "str | None":
    """Does:    names the value-class-backed primitive a type NAME stands for, accepting
             both the lowercase surface name and the backing class name (`Number`).
    When:    _value_class_of; expr_diagnostics._check_binary, which reads an
             expression's resolved type rather than the typer's TypeRef.
    Expects: name: a type name, or None.
    Returns: "number", "decimal128" or "complex"; None for None, "" or any other name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _VALUE_CLASS_BY_NAME.get(name or "")


# Comparison operators — always yield boolean regardless of operand
# types (validity of operand types is a separate concern).
_COMPARISON_OPS: frozenset[str] = frozenset(
    {
        "==",
        "!=",
        "<",
        ">",
        "<=",
        ">=",
        "BEQUALS",
        "BNEQUALS",
        # Approximate-equality (≈ U+2248 / ≉ U+2249) — boolean-valued, same as `==`.
        "≈",
        "≉",
    }
)

# Logical operators — always yield boolean.
_LOGICAL_OPS: frozenset[str] = frozenset(
    {
        "&&",
        "||",
        "AND",
        "OR",
        "and",
        "or",
        "XOR",
    }
)

# Bitwise operators — preserve operand type (operand-type validity
# checked separately).
_BITWISE_OPS: frozenset[str] = frozenset(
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
)  # the parser's spellings: `ROTL`/`ROTR` matched nothing


# ── Scope ──────────────────────────────────────────────────────────────────


@dataclass
class Scope:
    """A lexical scope at a particular point in a method/INIT body.

    `locals` and `parameters` map var names to their declared types.
    `fields` maps the enclosing class's field names to their types
    (for `.<field>` SELF-rooted accesses). `enclosing_class` and
    `enclosing_method` carry context for SelfRef typing and for
    diagnostics that name the call site.

    Scopes are immutable from the caller's perspective — the walker
    creates a child scope by `.with_local(name, type)` rather than
    mutating in place. This avoids snapshot/restore bookkeeping at
    block boundaries.
    """

    locals: dict[str, TypeRef] = field(default_factory=dict)
    parameters: dict[str, TypeRef] = field(default_factory=dict)
    fields: dict[str, TypeRef] = field(default_factory=dict)
    enclosing_class: ClassDecl | None = None
    enclosing_method: Any = None  # MethodDecl | InitDecl | ConversionOp
    enclosing_module: str = ""
    # A generic body's `WHEN T IMPLEMENTS I { … }` arm: inside it, T is known to be
    # an I, so a call on a T receiver is a call of I's method (type parameter ->
    # the interface's TypeRef). Empty outside every such arm.
    narrowed: dict[str, TypeRef] = field(default_factory=dict)

    def lookup(self, name: str) -> TypeRef | None:
        """Does:    resolves a name against the scope's locals, then its parameters, then
                 the enclosing class's fields.
        When:    throughout the typing walk: _walk_stmt for assignment targets and
                 narrowing, _resolve_assign_target, and _compute_type for every VarRef.
        Expects: name: a bare identifier.
        Returns: the first matching TypeRef; None when no binding has that name.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if name in self.locals:
            return self.locals[name]
        if name in self.parameters:
            return self.parameters[name]
        if name in self.fields:
            return self.fields[name]
        return None

    def with_local(self, name: str, t: TypeRef) -> Scope:
        """Does:    makes a child scope with one more local, `name: t`, leaving this scope
                 unchanged (an immutable update, so no snapshot/restore at block ends).
        When:    _walk_stmt for each declaration, loop variable and arm binding;
                 type_program for named return slots; _type_lambda_arg for lambda params.
        Expects: name: the local's name. t: its TypeRef.
        Returns: the new Scope; a later local of the same name shadows the earlier one.
        Mutates: nothing; the locals dict is copied, the other maps are shared.
        Fails:   never.
        Errors:  never.
        """
        new_locals = dict(self.locals)
        new_locals[name] = t
        return Scope(
            locals=new_locals,
            parameters=self.parameters,
            fields=self.fields,
            enclosing_class=self.enclosing_class,
            enclosing_method=self.enclosing_method,
            enclosing_module=self.enclosing_module,
            narrowed=self.narrowed,
        )


# ── Fixed-array reclassification ─────────────────────────────────────────────
#
# At parse time the parser leaves single-bracket `Foo[X]` shapes as
# parametric (params=[TypeRef(X)]) when X is a bare IDENT, because it
# cannot tell `LinkedList[Token]` (parametric instantiation) from
# `Token[listMax]` (fixed-array with CONSTANT bound) without symbol
# resolution. This pass walks every TypeRef in field-decl and local-decl
# positions; when X resolves to a class-scope CONSTANT integer in the
# enclosing class AND `Foo` is not a parametric host, the TypeRef is
# rewritten to `fixed_dims=[ConstDim(X)], params=[]` in place.
#
# Mutates `program` in place. Must run after `build_symbol_tables` and
# before `type_program` (which reads field/local TypeRefs to derive
# expression types).


def reclassify_fixed_array_dims(program: Program, tables: SymbolTables) -> None:
    """Does:    rewrites every single-bracket `Foo[X]` the parser left parametric into
             fixed-array form `Foo` with `fixed_dims=[ConstDim(X)]`, and every
             all-identifier `Foo[m,n]` into an N-D array, when the head is not a
             parametric host.
    When:    the analyzer pipeline's `reclassify_fixed_array` pass (pipeline_definition),
             after the type universe and before `expr_typing`, which reads the rewritten
             dims; also tests/harness.py and tests.
    Expects: program: the parsed Program. tables: its symbol tables, already built.
    Returns: nothing.
    Mutates: the TypeRefs of every class field and of every VarDecl in every executable
             body (METHOD, INIT, CONVERSIONS operator, CLEANUP, at any depth), in place.
    Fails:   leaves a TypeRef untouched when the shape does not qualify (multi-arg
             bracket that names a type, parametric host, nested or qualified argument).
    Errors:  never; fixed_array_diagnostics later judges each ConstDim (E2042, E2043).

    The body walk covers every executable body at any depth, RECOVER arms (`catch_clauses`),
    REPEAT, UNTIL, DO, VALUE MATCH and bare blocks included; a `T[N]` local missed there would
    stay parametric and be rejected with E2103 + E2056. This prepare runs before the
    pipeline's shared node index exists, so it builds its own; the tree is not reshaped, only
    TypeRefs rewritten in place.
    """
    for c in program.classes:
        for f in c.fields:
            _reclassify_typeref(f.type, c.name, tables)
    # Every local in every executable body — METHOD, INIT, CONVERSIONS operator
    # and CLEANUP, at any depth, RECOVER arms (`catch_clauses`), REPEAT, UNTIL,
    # DO, VALUE MATCH and bare blocks included; a `T[N]` local missed there would
    # stay parametric and be rejected with E2103 + E2056. This prepare runs before
    # the pipeline's shared node index exists, so it builds its own — the tree is
    # not reshaped here, only TypeRefs rewritten in place.
    from compiler.analyze.control_flow_scope import owned
    from compiler.common.ast_node_index import build_node_index

    index = build_node_index(program, getattr(program, "source_file", "") or "")
    for entry, _owner, c in owned(index, "VarDecl"):
        _reclassify_typeref(entry.node.type, c.name, tables)


def _reclassify_typeref(t: TypeRef, class_name: str, tables: SymbolTables) -> None:
    """Does:    rewrites one TypeRef in place: parametric `Foo[X]` becomes fixed-dim `Foo`
             with `fixed_dims=[ConstDim(X)]`, and an all-identifier `Foo[m,n]` becomes an
             N-D array; recurses into params first, so `LinkedList[SomeClass[constName]]`
             is reached through its argument.
    When:    reclassify_fixed_array_dims, for each field and local type; itself, for
             nested params.
    Expects: t: a TypeRef. class_name: the enclosing class (unused by the rewrite).
             tables: the symbol tables, for `parametric`.
    Returns: nothing.
    Mutates: t and its nested params.
    Fails:   does nothing when `t` is already fixed-dim or an array, has other than one
             param (after the N-D try), its bracket argument is not a bare identifier,
             or its head is a known parametric host.
    Errors:  never.

    A single bare-identifier bracket on a non-parametric host is a fixed-array
    DIMENSION, not a type argument (`int32[cap]`, `Foo[N]`), so it becomes a ConstDim
    UNCONDITIONALLY, whether or not the name resolves to an integer class CONSTANT.
    The bound name is then never left as a TypeRef param and mistaken for an
    undefined type downstream, which stacked a spurious E2103 on the correct E2042.
    fixed_array_diagnostics validates the ConstDim: a valid int CONSTANT
    is fine, a non-integer CONSTANT is E2043, a non-CONSTANT (a runtime local) is E2042.
    """
    # Recurse first so nested parametric args (e.g. `LinkedList[T]`'s
    # T) get their chance to reclassify before we evaluate `t` itself.
    for p in t.params or []:
        _reclassify_typeref(p, class_name, tables)

    # Object-element N-D array (`String[m,n]`): the multi-arg sibling of the
    # single-bracket rewrite below. Try it first — it consumes the >= 2-param
    # shape, which the fixed-array rule never touches.
    if _reclassify_ndarray_extents(t, tables):
        return

    if t.fixed_dims or t.is_array or len(t.params) != 1:
        return
    arg = t.params[0]
    # Bracket arg must be a bare IDENT — no namespace, no nesting, no
    # qualifier flags. Anything else is real parametric usage.
    if arg.namespace or arg.params or arg.is_array or arg.is_optional or arg.fixed_dims:
        return
    # Don't reclassify when `t.name` is a known parametric host.
    if t.name in _KERNEL_PARAMETRIC_NAMES or t.name in (tables.parametric or {}):
        return
    # A single bare-IDENT bracket on a NON-parametric host (parametric hosts were
    # skipped above) is a fixed-array DIMENSION, not a type argument (`int32[cap]`,
    # `Foo[N]`). Reclassify it to a ConstDim UNCONDITIONALLY — whether or not
    # `arg.name` resolves to an integer class CONSTANT — so the bound name is never
    # left as a TypeRef param and mistaken for an undefined type downstream (which
    # would stack a spurious E2103 on the correct E2042). fixed_array_
    # diagnostics validates the ConstDim: a valid int CONSTANT → OK, a non-integer
    # CONSTANT → E2043, a non-CONSTANT (e.g. a runtime local) → E2042.
    t.params = []
    t.fixed_dims = [ConstDim(arg.name)]


def _identity_method_subject(e, scope, tables: SymbolTables) -> bool:
    """Does:    tests whether an IDENTITY subject path names a METHOD
             (`IDENTITY(Helpers.twice)`, `IDENTITY(p.describe)`) rather than a value or
             a data field.
    When:    _compute_type's IdentityExpr arm, before computing identity facts.
    Expects: e: the subject expression. scope: the current Scope. tables: the symbol
             tables.
    Returns: True when `e` is `<name>.<member>`, `<name>` is a variable of class or
             interface type or a class/interface name, and the member is a method of
             that declaration and not one of its fields; False otherwise.
    Mutates: nothing.
    Fails:   returns False for any other shape or an unknown owner.
    Errors:  never.
    """
    if not isinstance(e, FieldAccess) or not isinstance(e.obj, VarRef):
        return False
    v = scope.lookup(e.obj.name)
    owner = getattr(v, "name", None) if v is not None else e.obj.name
    decl: object = tables.lookup_class(owner) if owner else None
    if decl is None and owner and hasattr(tables, "lookup_interface"):
        decl = tables.lookup_interface(owner)
    if decl is None:
        return False
    if any(getattr(f, "name", None) == e.field for f in getattr(decl, "fields", None) or []):
        return False
    return any(getattr(m, "name", None) == e.field for m in getattr(decl, "methods", None) or [])


def _names_a_type(name: str, tables: SymbolTables, namespace: "str | None" = None) -> bool:
    """Does:    tests whether a name denotes a TYPE (so it could be a parametric type
             argument) rather than a VALUE (so it could be an N-D extent).
    When:    _reclassify_ndarray_extents, per bracket slot; _compute_type's IdentityExpr
             arm, judging an IDENTITY subject.
    Expects: name: a bare name. tables: the symbol tables. namespace: a module name, or
             None.
    Returns: with a namespace, True when that module declares `name` in any declaration
             kind; without one, True for a primitive or a name
             in the classes, interfaces, structs, enums, groups or parametric tables.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if namespace is not None:
        return any(
            tables.declaration(kind_table, name, namespace) is not None
            for kind_table in DECLARATION_KINDS
        )
    if primitives.is_primitive(name):
        return True
    return (
        name in tables.classes
        or name in tables.interfaces
        or name in tables.structs
        or name in tables.enums
        or name in tables.groups
        or name in (tables.parametric or {})
    )


def _reclassify_ndarray_extents(t: TypeRef, tables: SymbolTables) -> bool:
    """Does:    rewrites an all-identifier `Foo[m,n]` from parametric into an N-D array
             type whose extents are the named values.
    When:    _reclassify_typeref, before the single-bracket fixed-array rule.
    Expects: t: a TypeRef. tables: the symbol tables.
    Returns: True when `t` was rewritten; False otherwise.
    Mutates: t: sets is_ndarray, nd_rank and nd_dim_exprs (one VarRef per slot, spanned
             like the slot or like `t`), and clears params.
    Fails:   returns False, leaving `t` alone, unless ALL of: >= 2 params; every param a
             bare identifier (no namespace, nesting, `?`, `[]`, fixed or N-D dims); a
             head that is not a parametric host; every param naming a value, not a type.
    Errors:  never.

    The parser cannot decide this shape: `String[m,n]` (an N-D array of String with
    runtime extents m,n) is TOKEN-IDENTICAL to `Foo[A,B]` (a parametric instantiation).
    It has no symbol table, so it parks every all-IDENT bracket list in `params` and
    defers to here, the same contract the single-bracket fixed-array rewrite runs on
    (`Token[listMax]`).

    The discriminator is the HEAD, not the slots: a type that takes no type parameters
    cannot be instantiated, so `String[m,n]` has exactly one possible reading. A single
    `Foo[X]` belongs to the fixed-array rule; this pass must not steal it. Requiring
    every slot to name a VALUE is what keeps a mis-written `Foo[String,int32]`
    (non-parametric head, type-name args) from being silently reinterpreted as an N-D
    array with extents called `String` and `int32`; it stays parametric and the
    existing arity/host diagnostics report it honestly. Unambiguous N-D shapes
    (`String[,]`, `String[3,4]`, `String[n+1,m]`) never reach here; the parser already
    routes those (parse/parser/typeref.py, `_ndarray_slots_unambiguous`).
    """
    if t.is_ndarray or t.fixed_dims or t.is_array:
        return False
    params = t.params or []
    if len(params) < 2:
        return False
    for a in params:
        if a.namespace or a.params or a.is_array or a.is_optional or a.fixed_dims or a.is_ndarray:
            return False
    if t.name in _KERNEL_PARAMETRIC_NAMES or t.name in (tables.parametric or {}):
        return False
    if any(_names_a_type(a.name, tables) for a in params):
        return False
    # Justified — the head is a non-generic type and every slot names a value,
    # so the N-D reading is the only one available. Rewrite in place.
    t.is_ndarray = True
    t.nd_rank = len(params)
    t.nd_dim_exprs = [
        stamp_like(VarRef(name=a.name), a if getattr(a, "line", 0) else t) for a in params
    ]
    t.params = []
    return True


# ── Public entry point ────────────────────────────────────────────────────


def type_program(
    program: Program, tables: SymbolTables, assign_targets: dict[int, TypeRef] | None = None
) -> dict[int, TypeRef]:
    """Does:    types every expression in the program: each class's CONSTANT field
             values, every INIT overload, its CLEANUP, every method and every
             CONVERSIONS operator body; then exports cross-module lambda signatures.
    When:    the analyzer pipeline's `expr_typing` pass (pipeline_definition), which
             stores the result on `program.expr_types`; also tests/harness.py and tests.
    Expects: program: the Program, its fixed-array dims already reclassified. tables:
             its symbol tables. assign_targets: a dict to receive each assignment's
             destination type keyed by its RHS nid, or None to skip that.
    Returns: the side table, nid -> TypeRef, for every expression typed.
    Mutates: tables.unresolved_varrefs (cleared first, then refilled) and the other
             side records the walk writes; assign_targets; the module-level assignment
             sink; LAMBDA parameter TypeRefs (through _export_lambda_signatures).
    Fails:   an expression it cannot type gets UNKNOWN_TYPE.
    Errors:  never; unresolved names and lambda findings are recorded for
             expr_diagnostics to report (E2051, E7027, E7028, E7030, E7032).

    Each typing walk re-derives the unresolved names from scratch. Run 1's resolution
    prefix runs this pass, and when nothing is instantiated run 2 types the SAME program
    over the SAME tables; without the reset its records would be appended to run 1's, and
    the E2051 drain would report every undefined name twice. CONSTANT values are typed
    against their declared field type, as a VarDecl's init is. CLEANUP bodies and
    CONVERSIONS operator bodies (`OPERATOR AS/INTO`) are typed too.
    """
    expr_types: dict[int, TypeRef] = {}
    # Each typing walk re-derives the unresolved names from scratch. Run 1's
    # resolution prefix runs this pass, and when nothing is instantiated run 2
    # types the SAME program over the SAME tables — without the reset its records
    # would be appended to run 1's, and the E2051 drain would report every
    # undefined name twice. The prefix must stay
    # non-diagnosing, and that includes not leaving a drain a double load.
    if tables is not None:
        tables.unresolved_varrefs.clear()
    # The DESTINATION type of each assignment, keyed by the RHS expression's
    # nid. Recorded here because this is the only walk that holds a live `Scope`;
    # `expr_diagnostics` has the class but not the locals, which is why its own
    # assignment check infers from the RHS instead (and so cannot judge a
    # conversion). Opt-in: callers that pass nothing get the prior behaviour.
    _AT = assign_targets if assign_targets is not None else None
    _set_assign_target_sink(_AT)
    for c in program.classes:
        field_types = {f.name: f.type for f in c.fields}
        # EvIR completeness: type-walk CONSTANT field values (class scope, no
        # enclosing method) so their sub-expressions land in expr_types — build_ir's
        # total guard needs them. The C++ emitter doesn't read these entries,
        # so emit stays byte-identical.
        const_scope = Scope(
            fields=field_types,
            enclosing_class=c,
            enclosing_module=template_uses.home_module(c, tables.current_module),
        )
        for f in c.fields:
            cv = getattr(f, "constant_value", None)
            if cv is not None:
                # The declared field type is the slot the value is computed FOR,
                # so it is the context — exactly as a VarDecl's declared type is
                # (see `_walk_stmt`). Without it `CONSTANT uint64[] P = [...]`
                # would type each element by the literal's own default (int64, or
                # int128 past that), and build_ir's coerce pass would have to wrap
                # every element to cross into the declared type.
                type_expr(cv, const_scope, tables, expr_types, f.type)
        # All INIT overloads (primary + extras) share field scope.
        all_inits = []
        if c.init is not None:
            all_inits.append(c.init)
        all_inits.extend(getattr(c, "extra_inits", []) or [])
        for ii in all_inits:
            scope = Scope(
                parameters={p.name: _param_scope_type(p) for p in ii.params},
                fields=field_types,
                enclosing_class=c,
                enclosing_method=ii,
                enclosing_module=template_uses.home_module(c, tables.current_module),
            )
            _walk_block(ii.body, scope, tables, expr_types)
        # CLEANUP — fields only, no parameters, no return slot. Untyped, `IF .fd >= 0`
        # in File's CLEANUP would leave its `0` unstamped, and anything else in a
        # CLEANUP block would be invisible to every check that reads `expr_types`.
        if getattr(c, "cleanup", None):
            scope = Scope(
                fields=field_types,
                enclosing_class=c,
                enclosing_module=template_uses.home_module(c, tables.current_module),
            )
            _walk_block(c.cleanup, scope, tables, expr_types)
        for m in c.methods:
            scope = Scope(
                parameters={p.name: _param_scope_type(p) for p in m.params},
                fields=field_types,
                enclosing_class=c,
                enclosing_method=m,
                enclosing_module=template_uses.home_module(c, tables.current_module),
            )
            # Named return slot — the RETURNS form `(T name)`.
            if m.return_name and m.return_type:
                scope = scope.with_local(m.return_name, m.return_type)
            for extra in m.extra_returns or []:
                if extra.name and extra.type:
                    scope = scope.with_local(extra.name, extra.type)
            _walk_block(m.body, scope, tables, expr_types)
        # A CONVERSIONS host parses to a NAMESPACE ClassDecl whose operators sit
        # on `c.operators`, NOT in `c.methods`, so a walk of the methods alone
        # leaves every literal inside an `OPERATOR AS/INTO` untyped. Walk them
        # like methods.
        # The FROM parameter is the operator's one parameter; the named return
        # slots mirror a method's.
        for operator in getattr(c, "operators", None) or []:
            from_param = operator.from_param
            scope = Scope(
                parameters={from_param.name: from_param.type},
                fields=field_types,
                enclosing_class=c,
                enclosing_method=operator,
                enclosing_module=template_uses.home_module(c, tables.current_module),
            )
            if operator.return_name and operator.return_type:
                scope = scope.with_local(operator.return_name, operator.return_type)
            for extra in operator.extra_returns or []:
                if extra.name and extra.type:
                    scope = scope.with_local(extra.name, extra.type)
            _walk_block(operator.body, scope, tables, expr_types)
    _export_lambda_signatures(program, tables, expr_types)
    return expr_types


def _export_lambda_signatures(program, tables, expr_types=None) -> None:
    """Does:    infers, for each LAMBDA parameter of each method of a non-generic class,
             its (param types, return type) from the body, and stashes it on the
             parameter's TypeRef so `write_headers_file` serializes it as
             `LAMBDA(t...) -> r` (I.F.v, the definition side of cross-module lambdas).
    When:    type_program, last, once every body has been typed.
    Expects: program: the Program. tables: its symbol tables. expr_types: the side
             table the body walk filled, or None.
    Returns: nothing.
    Mutates: each exported parameter's TypeRef: lambda_param_types and
             lambda_return_type (None when the return type is unresolved).
    Fails:   leaves a parameter bare `LAMBDA` when it already carries a signature,
             is never invoked, or any inferred param type is unresolved.
    Errors:  never.

    A consumer module reads the signature back (`_type_lambda_arg`) to type a lambda
    literal passed across the boundary, the information that, same-module, comes from
    the body a dependency does not export. A generic class's signature is written in
    its type parameters (`LAMBDA(T) -> T`), and the consumer replaces them with the
    receiver's arguments.
    """
    for c in program.classes:
        # A GENERIC class exports its signature in its own type parameters
        # (`Array[T]->filter` is `LAMBDA(T) -> boolean`); the consumer reads it in the
        # receiver's terms (`_lambda_sig_in_receiver_terms`). There is no element-type
        # guess to fall back on: it could not tell `filter` from `map`.
        #
        # DEAD-CANDIDATE 2026-12-14 — the monomorphic first cut skipped generic
        # classes, leaving their lambdas to the element-type fallback, which is gone:
        #     if getattr(c, "type_params", None):
        #         continue
        for m in getattr(c, "methods", []) or []:
            for p in getattr(m, "params", []) or []:
                pt = getattr(p, "type", None)
                if pt is None or getattr(pt, "name", None) != "LAMBDA":
                    continue
                if getattr(pt, "lambda_param_types", None):
                    continue  # already carried (e.g. parsed from headers)
                sig = _infer_lambda_sig(m, p.name, tables, enclosing_class=c, expr_types=expr_types)
                if sig is not None:
                    ptypes, rtype = sig

                    # Export ONLY a fully-resolved signature: an unresolved param
                    # type would serialize as `LAMBDA(?)`, which the headers reader
                    # cannot parse. When any param type is unknown, leave the param
                    # bare `LAMBDA` (the safe, parseable fallback — the consumer
                    # then has no exported sig, exactly as before this feature).
                    def _ok(t):
                        """Does:    tests whether an inferred type is resolved.
                        When:    _export_lambda_signatures, before exporting a signature.
                        Expects: t: a TypeRef, or None.
                        Returns: False when its name is missing or "?";
                                 True otherwise.
                        Mutates: nothing.
                        Fails:   never.
                        Errors:  never.

                        An unresolved type would serialize as `LAMBDA(?)`,
                        which the headers reader cannot parse.
                        """
                        return getattr(t, "name", None) not in (None, "?")

                    if ptypes and all(_ok(t) for t in ptypes):
                        # Fresh copies, owned by the parameter: an inferred type is the
                        # typer's object for some OTHER node, and a walk keyed on node
                        # identity (the type-parameter scope `_validate_namespaces`
                        # reads) would place a shared `T` in whichever scope saw it first.
                        # Each copy takes the parameter's position (`stamp_like`): a
                        # diagnostic on it points at the LAMBDA parameter, not `:0:0`.
                        pt.lambda_param_types = [
                            stamp_like(restamp_nids(copy.deepcopy(t)), pt) for t in ptypes
                        ]
                        pt.lambda_return_type = (
                            stamp_like(restamp_nids(copy.deepcopy(rtype)), pt)
                            if _ok(rtype)
                            else None
                        )


# ── Statement walk (extends scope, dispatches to expression typer) ────────


def _walk_block(
    stmts: list | None, scope: Scope, tables: SymbolTables, expr_types: dict[int, TypeRef]
) -> Scope:
    """Does:    walks a block's statements in source order, typing each embedded
             expression and extending the scope at each declaration.
    When:    type_program, for every body; _walk_stmt, for every nested block.
    Expects: stmts: a statement list, or None. scope: the entry Scope. tables: the
             symbol tables. expr_types: the side table being filled.
    Returns: the scope after the last statement; the entry scope for None or [].
    Mutates: expr_types and the side records the typing writes on `tables`.
    Fails:   never.
    Errors:  never.
    """
    cur = scope
    for s in stmts or ():
        cur = _walk_stmt(s, cur, tables, expr_types)
    return cur


# ── assignment-target side table ────────────────────────────────────────────
# Module-level because `_walk_stmt` is called recursively through `_walk_block`
# and threading an out-dict through every arm would touch far more surface than
# the fact is worth. Set once per `type_program`, cleared by the next call.
_ASSIGN_TARGET_SINK: dict[int, TypeRef] | None = None


def _set_assign_target_sink(d) -> None:
    """Does:    installs the dict that collects assignment destination types.
    When:    type_program, once per call, before any body is walked.
    Expects: d: a dict keyed by RHS nid, or None to collect nothing.
    Returns: nothing.
    Mutates: the module-level _ASSIGN_TARGET_SINK.
    Fails:   never.
    Errors:  never.
    """
    global _ASSIGN_TARGET_SINK
    _ASSIGN_TARGET_SINK = d


def _record_chained_target(stmt, root, chain, scope: Scope, tables: SymbolTables) -> None:
    """Does:    computes a chained assignment target's type: the
             root binding's type, then each field of the chain in turn, as a field read
             resolves it.
    When:    _walk_stmt, for a chained AssignStmt or SelfAssignStmt.
    Expects: stmt: the statement. root: the root binding's TypeRef, or None. chain: the
             field names after the root. scope: the current Scope. tables: the symbol
             tables.
    Returns: nothing.
    Mutates: tables.chained_target_types[stmt.nid], read by the proofs only.
    Fails:   records nothing when any step is unknown or the statement has no nid.
    Errors:  never.
    """
    current = root
    via_class = getattr(scope.enclosing_class, "name", None)
    for field_name in chain:
        if current is None or current is UNKNOWN_TYPE:
            return
        current = _resolve_field_type(current, field_name, tables, via_class=via_class)
    if (
        current is not None
        and current is not UNKNOWN_TYPE
        and getattr(stmt, "nid", None) is not None
    ):
        tables.chained_target_types[stmt.nid] = current


def _record_assign_target(rhs, t) -> None:
    """Does:    records an assignment's destination type, keyed by the RHS node's nid,
             since statements carry no nid.
    When:    _walk_stmt, for an unchained AssignStmt or SelfAssignStmt and for an
             IndexedAssignStmt.
    Expects: rhs: the right-hand expression, or None. t: the target's TypeRef, or None.
    Returns: nothing.
    Mutates: the module-level sink installed by type_program.
    Fails:   does nothing when no sink is installed, either argument is None, or the
             RHS has no nid.
    Errors:  never.
    """
    if _ASSIGN_TARGET_SINK is None or rhs is None or t is None:
        return
    nid = getattr(rhs, "nid", None)
    if nid is not None:
        _ASSIGN_TARGET_SINK[nid] = t


# ── THE ASSIGNMENT-TARGET RESOLUTION DOOR ──────────────────────────────────────
#
# THE INVARIANT: an identifier that names a binding is resolved through exactly
# ONE mechanism, no matter which AST field parks it.
#
# It is easy to break, and silently so. `type_expr` resolves a
# `VarRef` and records anything unresolved into `tables.unresolved_varrefs`,
# which `expr_diagnostics._report_undefined_vars` drains into E2051. So every
# identifier stored as an EXPRESSION NODE was checked, and every identifier
# stored as a bare `str` field was not — structurally, not by oversight.
# Measured across the assignment forms:
#
#   nope = 5          AssignStmt.name:  str   -> UNCHECKED, reached clang
#   nope := 5         AssignStmt.name:  str   -> UNCHECKED, reached clang
#   nope.field = 5    name + chain:     str   -> UNCHECKED, died on E9039
#   nope += 1         parser synthesises VarRef into the RHS -> checked (E2051)
#   nope[0] = 5       IndexedAssignStmt.target: Expr        -> checked (E2051)
#
# The two that worked were not designed to; they worked because their target
# happened to land in a node field. This helper is the door the string-typed
# forms now go through, so the property holds for ALL of them for one reason
# rather than five. `run_target_resolution.sh` is the hard-zero guard that keeps
# a newly-added assignment form from skipping it.
#
# It RECORDS ONLY — it never reports. The drain owns reporting because it owns
# the known-name universe (enum members / CONSTANTs / FOREIGN constants / type
# params are resolved there, not here); reporting locally would fire on every
# one of them. Same reason the read path defers.
def _is_bare_field_read(expr, scope: Scope) -> bool:
    """Does:    tests whether a VarRef names one of the enclosing class's fields without
             its `.`, which is legal nowhere.
    When:    _compute_type's VarRef arm; _resolve_assign_target, for a bare-name target.
    Expects: expr: a VarRef (anything with `name`). scope: the current Scope.
    Returns: True when the name is a field of the enclosing class, not shadowed by a
             local or parameter, and not a class CONSTANT; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A field is spelled `.field` on SELF and `x.field` on another object; `Scope.lookup`
    falls back to fields only so the expression still types and nothing cascades from
    the one error. A class CONSTANT is read bare by design (I.G).
    """
    name = expr.name
    if name in scope.locals or name in scope.parameters or name not in scope.fields:
        return False
    owner = scope.enclosing_class
    declaration = next((f for f in (getattr(owner, "fields", None) or []) if f.name == name), None)
    return declaration is not None and getattr(declaration, "constant_value", None) is None


def _record_bare_field(name: str, scope: Scope, tables: SymbolTables, node) -> None:
    """Does:    records a bare field name for E2051's drain, under the `bare_field`
             situation; records only, like the other two ways in.
    When:    _compute_type's VarRef arm and _resolve_assign_target, once
             _is_bare_field_read says yes.
    Expects: name: the field name. scope: the current Scope. tables: the symbol tables,
             or None. node: the VarRef read, or the assignment statement.
    Returns: nothing.
    Mutates: tables.unresolved_varrefs: appends (name, source file, line, marker,
             "bare_field"); for a statement the marker is a new VarRef spanning the name.
    Fails:   does nothing for a node with no line, for None tables, or when the same
             name at the same line and column is already recorded.
    Errors:  never; expr_diagnostics reports it as E2051.
    """
    line = getattr(node, "line", 0)
    if not line or tables is None:
        return
    # Dedupe on the column too: `.xs.length { … xs[i] }` names the field twice
    # on one line, and each use needs its own `.`.
    col = getattr(node, "col", 0) or 0
    for _n, _sf, _ln, _node, *_rest in tables.unresolved_varrefs:
        if (
            _n == name
            and _ln == line
            and _rest
            and _rest[0] == "bare_field"
            and (getattr(_node, "col", 0) or 0) == col
        ):
            return
    sf = getattr(scope.enclosing_class, "source_file", "") if scope.enclosing_class else ""
    if isinstance(node, VarRef):
        marker = node
    else:
        # An assignment target is a bare `str`; span the name as the target
        # door does.
        marker = VarRef(name)
        marker.line = line
        marker.col = getattr(node, "col", 0) or 0
        marker.end_line = line
        marker.end_col = (marker.col + len(name)) if marker.col else 0
        marker.source_file = sf or getattr(node, "source_file", "") or ""
    tables.unresolved_varrefs.append((name, sf or "", line, marker, "bare_field"))


def _resolve_assign_target(name: str, scope: Scope, tables: SymbolTables, stmt) -> None:
    """Does:    resolves an assignment TARGET name through the same door as a read, and
             records it for E2051 when it binds to nothing.
    When:    _walk_stmt, for an AssignStmt (chained or not) and for the use-position
             names of a MultiAssignStmt.
    Expects: name: the bare-name root of the LHS; for a chained target
             (`base.f1.f2 = x`) the BASE, the part that must name a binding (the
             fields beyond it are a member lookup E6084 owns). scope: the current Scope.
             tables: the symbol tables, or None. stmt: the assignment statement.
    Returns: nothing.
    Mutates: tables.bound_assign_targets[stmt.nid] when the name binds; otherwise
             tables.unresolved_varrefs (an "assign_target" record, or a bare-field one).
    Fails:   records nothing for None tables, an empty name, a sigil (`$?`), a
             synthetic statement (line 0), a `::`-qualified name, or a name already
             recorded at that line (`nope += 1` is recorded by the read path).
    Errors:  never; it records only, and expr_diagnostics reports E2051.

    The invariant it serves: an identifier that names a binding is resolved through
    exactly ONE mechanism, whichever AST field parks it. `run_target_resolution.sh`
    is the hard-zero guard that keeps a new assignment form from skipping it.
    """
    if tables is None or not name:
        return
    # A bare field name as a target (`count = 0`) is the write half of the
    # bare-field rule; `.count = 0` is a SelfAssignStmt and never
    # reaches here.
    if getattr(stmt, "line", 0) and _is_bare_field_read(VarRef(name), scope):
        _record_bare_field(name, scope, tables, stmt)
        return
    # A SIGIL is not an identifier and can never name a binding. The parser
    # parks `$?` in these slots as a literal string (`extra_names.append("$?")`,
    # stmt_simple.py `parse_vardecl`) to mean "discard this slot", and I.C admits no
    # identifier beginning with `$`. Testing the identifier RULE rather than
    # listing `$?` keeps every other slot sigil out too. Found by the kernel
    # sweep: `prodHi, $? = umul128(a, b)` (FloatFormat.ev:1204) is legal and was
    # being told to declare `int32 $?`.
    if not (name[0].isalpha() or name[0] == "_"):
        return
    bound = scope.lookup(name)
    if bound is not None:
        # The positive branch: the target names a binding in scope. Recorded for
        # the proof (`expression_type_proofs`), keyed by the statement.
        if getattr(stmt, "nid", None) is not None:
            tables.bound_assign_targets[stmt.nid] = bound
        return
    # A synthetic statement (line 0, built by the compiler) names nothing the
    # developer wrote, and a namespace-qualified name resolves elsewhere —
    # both skipped exactly as the read path skips them.
    line = getattr(stmt, "line", 0)
    if not line or "::" in name:
        return
    # `parse_compound_assign` ALREADY routes its target through the read path,
    # by building `BinaryExpr(op, VarRef(name), rhs)`. Recording it a second
    # time here would report `nope += 1` twice for one identifier. Dedupe on
    # (name, line) rather than suppressing the read path, so no existing
    # diagnostic's rendered output moves.
    for _n, _sf, _ln, _node, *_rest in tables.unresolved_varrefs:
        if _n == name and _ln == line:
            return
    sf = getattr(scope.enclosing_class, "source_file", "") if scope.enclosing_class else ""
    # Span the NAME, not the statement: `stmt.col` is the target's first column
    # (the LHS identifier is the statement's first token in every form routed
    # here), so a VarRef spanned name-width underlines `nope` and not
    # `nope = 5`. A statement-wide caret would be a regression against the
    # precision the read path has.
    marker = VarRef(name)
    marker.line = line
    marker.col = getattr(stmt, "col", 0) or 0
    marker.end_line = line
    marker.end_col = (marker.col + len(name)) if marker.col else 0
    marker.source_file = sf or getattr(stmt, "source_file", "") or ""
    tables.unresolved_varrefs.append((name, marker.source_file, line, marker, "assign_target"))


def _walk_stmt(stmt, scope: Scope, tables: SymbolTables, expr_types: dict[int, TypeRef]) -> Scope:
    """Does:    types one statement's expressions and returns the scope the following
             statements see, dispatching on the statement type.
    When:    _walk_block, for each statement; itself, for a C-style FOR's init and step.
    Expects: stmt: a statement node. scope: the Scope before it. tables: the symbol
             tables. expr_types: the side table being filled.
    Returns: the scope extended by a VarDecl's name or a MultiAssignStmt's declared
             names; the entry scope for every other statement (block, loop, arm and
             catch bindings stay inside their bodies).
    Mutates: expr_types, the module-level assignment sink, and the tables' side
             records (bound and chained assignment targets, unresolved names).
    Fails:   does nothing for a statement with no expressions or an unknown type, and
             for a `WHEN T IMPLEMENTS I` whose T is neither in scope nor a generic
             type parameter of the enclosing class or method.
    Errors:  never; unresolved names are recorded, not reported.

    A slot's declared type is passed as the typing context of its RHS: a VarDecl's
    type, an assignment target's type, an indexed target's element type and the
    method's return type for RETURN. Loop counters bind as int64 (FOR, WITH INDEX,
    N-D coordinates); FOR-IN and FOR-EACH bind the element type; a typed MATCH arm,
    a RECOVER clause, a STATUS arm's message and PARALLEL's `currentTask` bind too.
    tests/test_stmt_walk_typing.py fails when a body-bearing statement type has no
    branch here.
    """
    if isinstance(stmt, VarDecl):
        if stmt.init is not None:
            # The declared type is the slot the RHS is computed FOR, so it is the
            # context. This is the first typing of that subtree —
            # see the memoisation note on `type_expr`.
            type_expr(stmt.init, scope, tables, expr_types, stmt.type)
        # ND runtime-form extents (`float64[a->dim(1), a->dim(0)] out`) live on
        # the declaration's TypeRef, not on `init`, so they are otherwise never
        # typed — a method-call extent then reaches build_ir untyped and raises
        # E9039. Type them here so build_ir's total-type contract is satisfied.
        _t = stmt.type
        if _t is not None and getattr(_t, "is_ndarray", False):
            for _dim_expr in getattr(_t, "nd_dim_exprs", None) or []:
                if _dim_expr is not None:
                    type_expr(_dim_expr, scope, tables, expr_types)
        return scope.with_local(stmt.name, stmt.type)

    if isinstance(stmt, AssignStmt):
        if stmt.expr is not None:
            _target = scope.lookup(stmt.name) if not (stmt.chain or []) else None
            type_expr(stmt.expr, scope, tables, expr_types, _target)
            if not (stmt.chain or []):
                _record_assign_target(stmt.expr, _target)
        # The target goes through the ONE resolution door — for the chained
        # form too, where `stmt.name` is the BASE. Runs whether or not there is
        # an RHS: an unresolvable target is unresolvable either way.
        if stmt.chain:
            _record_chained_target(stmt, scope.lookup(stmt.name), stmt.chain, scope, tables)
        _resolve_assign_target(stmt.name, scope, tables, stmt)
        return scope

    if isinstance(stmt, SelfAssignStmt):
        if stmt.expr is not None:
            _chained = bool(getattr(stmt, "chain", None) or [])
            _target = scope.lookup(stmt.field) if not _chained else None
            type_expr(stmt.expr, scope, tables, expr_types, _target)
            if not _chained:
                _record_assign_target(stmt.expr, _target)
        if getattr(stmt, "chain", None):
            _record_chained_target(stmt, scope.fields.get(stmt.field), stmt.chain, scope, tables)
        return scope

    if isinstance(stmt, IndexedAssignStmt):
        # Type the LHS chain (so the index expressions are typed too)
        # and the RHS. The result type of the LHS isn't recorded as a
        # statement type — it's just observation.
        _tt = None
        if stmt.target is not None:
            _tt = type_expr(stmt.target, scope, tables, expr_types)
        if stmt.expr is not None:
            # `_tt` IS the slot the RHS is computed for — the element type of
            # `b[0]`. DeclStmt, AssignStmt and SelfAssignStmt all thread their
            # target in as context; this form computed the same type for
            # `_record_assign_target` and then dropped it, so `char8[] b` could
            # not take `b[0] = 'a'`. No overload is selected by an assignment, so
            # unlike an ARGUMENT this context is safe to supply.
            type_expr(stmt.expr, scope, tables, expr_types, _tt)
            _record_assign_target(stmt.expr, _tt)
        return scope

    if isinstance(stmt, MultiAssignStmt):
        if getattr(stmt, "rhs", None) is not None:
            type_expr(stmt.rhs, scope, tables, expr_types)
        # Bind the newly-declared LHS names so later statements in the block
        # resolve them (without it, `int32 v, STATUS s := …` leaves v/s unknown
        # to the rest of the body).
        # A multi-assign slot is a DECLARATION or a USE depending on a flag,
        # and the two need opposite treatment. `first_is_existing=True` means
        # `first_name` is a pre-declared local (source form `a, b := f()` with
        # no leading typeref), and an EMPTY `extra_types` means every extra is
        # likewise pre-declared. Those are uses, so they go through the door;
        # the declaring forms bind instead. Unchecked, both use-positions would
        # reach clang as `use of undeclared identifier`.
        if stmt.first_name:
            if getattr(stmt, "first_is_existing", False):
                _resolve_assign_target(stmt.first_name, scope, tables, stmt)
            else:
                scope = scope.with_local(stmt.first_name, stmt.first_type)
        extra_types = getattr(stmt, "extra_types", []) or []
        if extra_types:
            for nm, ty in zip(stmt.extra_names or [], extra_types):
                if nm and ty is not None:
                    scope = scope.with_local(nm, ty)
        else:
            for nm in stmt.extra_names or []:
                _resolve_assign_target(nm, scope, tables, stmt)
        return scope

    if isinstance(stmt, ReturnStmt):
        if getattr(stmt, "expr", None) is not None:
            # The declared return type is the slot a `RETURN (5)` fills, the
            # same way a declaration's type is the slot for `int8 x = 5` — so
            # it reaches a literal as `ctx` and `literal_types.ctx_type`
            # decides. build_ir passes the same slot when it lowers the RETURN;
            # the analyzer stamping it too is what makes the two agree without
            # a fallback.
            return_slot = getattr(scope.enclosing_method, "return_type", None)
            type_expr(stmt.expr, scope, tables, expr_types, return_slot)
        return scope

    if isinstance(stmt, MultiReturnStmt):
        for e in stmt.exprs or []:
            type_expr(e, scope, tables, expr_types)
        return scope

    if isinstance(stmt, ExprStmt):
        type_expr(stmt.expr, scope, tables, expr_types)
        return scope

    if isinstance(stmt, PanicStmt):
        for a in stmt.args or []:
            type_expr(a, scope, tables, expr_types)
        return scope

    if isinstance(stmt, AssertStmt):
        if getattr(stmt, "cond", None) is not None:
            type_expr(stmt.cond, scope, tables, expr_types)
        if getattr(stmt, "message", None) is not None:
            type_expr(stmt.message, scope, tables, expr_types)
        return scope

    if isinstance(stmt, (SnapshotStmt, StacktraceStmt)):
        # II.M.a debug aids — bare statements, no subexpressions to type.
        return scope

    if isinstance(stmt, SuperInitStmt):
        for a in stmt.args or []:
            type_expr(a, scope, tables, expr_types)
        return scope

    # `WHEN c IS Circle { … } ELSE { … }` on a VALUE is a RUNTIME narrowing (a
    # dynamic_cast), not the compile-time `WHEN T IMPLEMENTS …` on a type
    # parameter that is excluded by design below. Both of its arms execute, so
    # both are typed; the first arm sees the variable narrowed to the class.
    # Untyped arms are hidden by build_ir's own fallback for plain values, but a
    # `names[i]->clone()` on a `REFERENCE String[]` in the ELSE of DataFrame.cols
    # would reach build_ir untyped.
    from compiler.common.ast_nodes import WhenImplementsStmt as _When

    # `WHEN T IS VALUE CLASS` is a category, not a type: T stays T inside the arm,
    # so `SIZE OF T` and a `T` local still name it, and both arms are typed even in a
    # PRIMITIVE template, whose T is not a scope local. Every category is
    # alike: PRIMITIVE, ARRAY and FOREIGN_TYPE rebound T to a type named
    # after the category. Only an interface narrows T.
    from compiler.common.type_universe import WHEN_CATEGORIES

    is_category = isinstance(stmt, _When) and stmt.interface_name in WHEN_CATEGORIES
    if (
        isinstance(stmt, _When)
        and stmt.type_param_name
        and (is_category or scope.lookup(stmt.type_param_name) is not None)
    ):
        import dataclasses as _dc

        narrowed = (
            scope
            if is_category
            else _dc.replace(
                scope,
                locals={
                    **scope.locals,
                    stmt.type_param_name: TypeRef(
                        stmt.interface_name, namespace=stmt.interface_name_namespace
                    ),
                },
            )
        )
        first, second = (
            (narrowed, scope) if not getattr(stmt, "negated", False) else (scope, narrowed)
        )
        _walk_block(stmt.if_body or [], first, tables, expr_types)
        if stmt.else_body is not None:
            _walk_block(stmt.else_body, second, tables, expr_types)
        return scope
    # A compile-time `WHEN T IMPLEMENTS I` in a GENERIC body (T a type parameter of
    # the enclosing class or method). An instance keeps only the arm its T selects
    # (templates/substitute), so the rule below that excludes the other arm by
    # design is about instances; the generic body itself is what build_ir lowers
    # for the kernel's own templates, so its arms are typed too — a call, a
    # subscript and a receiver in every `WHEN T IMPLEMENTS Equatable[T]`. The arm
    # that holds sees T narrowed to I; the other sees T as written.
    if (
        isinstance(stmt, _When)
        and stmt.type_param_name
        and not is_category
        and stmt.type_param_name in _generic_type_params(scope)
    ):
        import dataclasses as _dc

        interface = TypeRef(
            stmt.interface_name,
            params=list(getattr(stmt, "interface_type_args", None) or []),
            namespace=stmt.interface_name_namespace,
        )
        narrowed = _dc.replace(scope, narrowed={**scope.narrowed, stmt.type_param_name: interface})
        first, second = (
            (narrowed, scope) if not getattr(stmt, "negated", False) else (scope, narrowed)
        )
        _walk_block(stmt.if_body or [], first, tables, expr_types)
        if stmt.else_body is not None:
            _walk_block(stmt.else_body, second, tables, expr_types)
        return scope

    if isinstance(stmt, IfStmt):
        # IF / ELSE IF / ELSE — type each branch's condition + body.
        # Branches share the entry scope; locals declared in one branch
        # don't leak to the other (branch scopes are not merged).
        type_expr(stmt.if_clause.cond, scope, tables, expr_types)
        _walk_block(stmt.if_clause.body, scope, tables, expr_types)
        for ec in stmt.elif_clauses or []:
            type_expr(ec.cond, scope, tables, expr_types)
            _walk_block(ec.body, scope, tables, expr_types)
        if stmt.else_body is not None:
            _walk_block(stmt.else_body, scope, tables, expr_types)
        return scope

    if isinstance(stmt, (WhileStmt, UntilStmt, DoWhileStmt)):
        # The COND+BODY loop family. `WHILE c DO { }`, `UNTIL c DO { }`, and
        # `DO { } WHILE c` / `DO { } UNTIL c` differ only in where the test is
        # evaluated and whether it is negated (`DoWhileStmt.negate`) — neither
        # is a TYPING distinction, so one branch serves all three.
        #
        # The cond is typed in the ENCLOSING scope for every form, including
        # do-while. That is not an approximation: `build_ir` lowers
        # `_lower_DoWhileStmt` the same way (evir/build_ir/lower_stmt.py),
        # so a body local is out of scope in the trailing test. Analyzer and
        # backend agree by construction rather than by coincidence.
        #
        # Until and DoWhile have ZERO corpus usage, so the corpus can prove
        # nothing here; a positive-control test is the only evidence these walks
        # land.
        type_expr(stmt.cond, scope, tables, expr_types)
        _walk_block(stmt.body, scope, tables, expr_types)
        return scope

    if isinstance(stmt, NdForEachStmt):
        # `FOR (i, j) IN grid { }` — the dense N-D coordinate iterator.
        # Mirrors evir/build_ir/lower_stmt.py:_lower_NdForEach exactly: the
        # RECEIVER is typed in the enclosing scope (it is evaluated before any
        # coordinate exists), then every coord binds as int64 for the body.
        # int64 is not a guess — `_lower_NdForEach` makes each coordinate an
        # int64 counter (the N-D extent family is int64).
        # One binding per axis; without them every coordinate use in the body
        # would fire a spurious E2051.
        #
        # This construct was found by reflecting over every body-bearing Stmt
        # against this dispatch, not from a list. Trust that audit, not a list.
        type_expr(stmt.iterable, scope, tables, expr_types)
        body_scope = scope
        for _c in getattr(stmt, "coords", None) or []:
            body_scope = body_scope.with_local(_c, _T_INT64)  # N-D coordinate: int64
        _walk_block(stmt.body, body_scope, tables, expr_types)
        return scope

    if isinstance(stmt, ForStmt):
        type_expr(stmt.from_expr, scope, tables, expr_types)
        type_expr(stmt.to_expr, scope, tables, expr_types)
        if getattr(stmt, "step", None) is not None:
            type_expr(stmt.step, scope, tables, expr_types)
        # Loop var is int64.
        #
        # `FOR i = 0 UNTIL .length` is THE idiom, and `.length` is int64: a value
        # array's element count is int64. An int32 counter against an int64 bound
        # would be a width mismatch at every one of those sites, waved through by
        # the compiler and flagged by clang.
        #
        # int64 BY DEFAULT is the right direction of travel: the counter follows the
        # thing it counts. A narrower counter is still expressible by declaring the
        # variable, and a 64-bit induction variable costs nothing on any target we
        # build for. The emitter's `for (int64_t ...)` in stmt_control.py moves with
        # this — the two must agree or the analyzer types `i` as one width while the
        # emitted loop declares another.
        body_scope = scope.with_local(stmt.var, _T_INT64)
        _walk_block(stmt.body, body_scope, tables, expr_types)
        return scope

    if isinstance(stmt, ForInStmt):
        type_expr(stmt.iterable, scope, tables, expr_types)
        # Element type — try to derive from iterable's type.
        elem_type = _element_type_of(stmt.iterable, scope, tables, expr_types)
        body_scope = scope.with_local(stmt.var, elem_type or UNKNOWN_TYPE)
        # `LOOP e IN c WITH INDEX i` rides this node. The index is zero-based
        # and scoped strictly to the body, so it goes in body_scope and never
        # leaks to `scope`.
        # Bind through a LOCAL, not `stmt.index_var` directly: mypy does not
        # narrow `str | None` across a `getattr` guard, and the typecheck ratchet
        # may only ever decrease.
        _idx = getattr(stmt, "index_var", None)
        if _idx is not None:
            body_scope = body_scope.with_local(
                _idx, _T_INT64
            )  # WITH INDEX: int64, like the FOR counter
        _walk_block(stmt.body, body_scope, tables, expr_types)
        return scope

    if isinstance(stmt, ForEachStmt):
        type_expr(stmt.iterable, scope, tables, expr_types)
        elem_type = _element_type_of(stmt.iterable, scope, tables, expr_types)
        body_scope = scope.with_local(stmt.var, elem_type or UNKNOWN_TYPE)
        _walk_block(stmt.body, body_scope, tables, expr_types)
        return scope

    if isinstance(stmt, LoopIterStmt):
        # `iter_expr`, NOT `count`. LoopIterStmt declares `var` / `iter_expr` /
        # `body` and has never had a `count`, so `getattr(stmt, "count", None)`
        # was always None: the guard never fired and the ITERATOR EXPRESSION
        # was never typed. A dead branch that reads as live — the
        # wrong-attribute-name family (`dims` vs `fixed_dims`, `is_array` vs
        # `fixed_dims`, `init` vs `value`). mypy catches it:
        # `"LoopIterStmt" has no attribute "count"`.
        _iter = getattr(stmt, "iter_expr", None)
        if _iter is not None:
            type_expr(_iter, scope, tables, expr_types)
        _walk_block(stmt.body, scope, tables, expr_types)
        return scope

    if isinstance(stmt, CStyleForStmt):
        # init / cond / step + body. The init may declare a loop var.
        body_scope = scope
        if getattr(stmt, "init", None) is not None:
            body_scope = _walk_stmt(stmt.init, body_scope, tables, expr_types)
        if getattr(stmt, "cond", None) is not None:
            type_expr(stmt.cond, body_scope, tables, expr_types)
        if getattr(stmt, "step", None) is not None:
            _walk_stmt(stmt.step, body_scope, tables, expr_types)
        _walk_block(stmt.body, body_scope, tables, expr_types)
        return scope

    if isinstance(stmt, MatchStmt):
        type_expr(stmt.expr, scope, tables, expr_types)
        for wc in stmt.when_clauses or []:
            # WHEN <Type> name: { ... } binds `name` to `<Type>` in the body.
            bind_name = getattr(wc, "bind_name", None)
            bind_type = TypeRef(
                getattr(wc, "type_name", "?"), namespace=getattr(wc, "type_name_namespace", None)
            )
            body_scope = scope.with_local(bind_name, bind_type) if bind_name else scope
            _walk_block(wc.body, body_scope, tables, expr_types)
        if getattr(stmt, "none_body", None):
            _walk_block(stmt.none_body, scope, tables, expr_types)
        return scope

    if isinstance(stmt, ValueMatchStmt):
        # MATCH over the OTHER two closed sets — a dev `ENUM`'s cases and a
        # `STATUS`'s kinds (I.H.v(a)). Since the value role was removed
        # this node carries nothing else: no condition form, no
        # literal/list/range patterns, no guards, no DEFAULT.
        #
        # THE ONE SUBTLETY, and it is why this could not be a bare walk. A
        # STATUS arm BINDS:
        #     WHEN FAILURE(msg): { printline(msg) }
        # `msg` is introduced by the arm and exists in no enclosing scope, so
        # walking without binding it fires 6 spurious E2051 (measured). The
        # binder is `StatusLit.msg`, and it is a NAME BEING BOUND, not a value
        # to resolve — running `type_expr` on it would fire E2051 on the very
        # name we are about to introduce. So: bind it, never type it. This
        # mirrors `evir/build_ir/lower_stmt.py:_lower_ValueMatchStmt`, which has
        # always done exactly this on the IR side; the analyzer simply never did.
        #
        # An enum-case pattern (`WHEN NORTH:` / `WHEN Direction.NORTH:`) is a
        # plain reference and types normally — measured at 0 errors.
        if getattr(stmt, "expr", None) is not None:
            type_expr(stmt.expr, scope, tables, expr_types)
        for wc in stmt.when_clauses or []:
            arm_scope = scope
            pat = getattr(wc, "pattern", None)
            if type(pat).__name__ == "StatusLit":
                msg = getattr(pat, "msg", None)
                msg_name = getattr(msg, "name", None) if type(msg).__name__ == "VarRef" else None
                if msg_name:
                    arm_scope = scope.with_local(msg_name, TypeRef("String"))
            elif pat is not None:
                type_expr(pat, scope, tables, expr_types)
            _walk_block(getattr(wc, "body", None) or [], arm_scope, tables, expr_types)
        _walk_block(getattr(stmt, "default_body", None) or [], scope, tables, expr_types)
        return scope

    if isinstance(stmt, TryStmt):
        _walk_block(stmt.body, scope, tables, expr_types)
        for catch in getattr(stmt, "catch_clauses", None) or []:
            catch_scope = scope
            if getattr(catch, "bind_name", None):
                catch_scope = catch_scope.with_local(
                    catch.bind_name,
                    TypeRef(
                        getattr(catch, "error_type", "Error"),
                        namespace=getattr(catch, "error_type_namespace", None),
                    ),
                )
            _walk_block(catch.body, catch_scope, tables, expr_types)
        if getattr(stmt, "finally_body", None):
            _walk_block(stmt.finally_body, scope, tables, expr_types)
        return scope

    if isinstance(stmt, SynchronizedStmt):
        # SYNCHRONIZED <mutex_expr> { body }. Type the mutex
        # receiver expression + recurse into the body so inner expressions
        # (and their receivers) land in expr_types for downstream phases.
        if getattr(stmt, "mutex_expr", None) is not None:
            type_expr(stmt.mutex_expr, scope, tables, expr_types)
        _walk_block(stmt.body, scope, tables, expr_types)
        return scope

    if isinstance(stmt, (BlockStmt, UnsafeStmt, ConcurrentStmt)):
        # The BODY-ONLY family: a plain lexical block `{ }`, `UNSAFE { }`, and
        # `CONCURRENT { }` have byte-identical AST shape — one `body`, no
        # bindings of their own — so one branch types all three. Their entry
        # scope IS the enclosing scope, and locals are block-scoped, so the
        # entry scope is returned unchanged.
        #
        # A BlockStmt can declare what a later statement reads (a
        # `WHILE iter->next()` whose `iter` is declared in the block).
        #
        # For UNSAFE and CONCURRENT this is not a diagnostics nicety: an unwalked
        # body has no resolved types in `expr_types`, so the emitter cannot pick
        # the CHECKED arithmetic form and silently emits a raw `+` — the
        # overflow-PANIC contract of I.F.ii(a.iii) quietly off inside those
        # bodies, and the bounds-check hoist lost in an UNSAFE block. The
        # scope-binding hazard in the note below does not apply to them, because
        # neither binds anything.
        _walk_block(stmt.body, scope, tables, expr_types)
        return scope

    if isinstance(stmt, ParallelStmt):
        # PARALLEL { } — the one concurrency body that BINDS a name. The node
        # itself carries no `var` field; the binding is materialised by the
        # EMITTER, which opens the spawned body with
        #     ENVZN::Task& currentTask = *ENVZN::_ev_current_task;
        # (cxx_emit/emitter/stmt_concurrent.py). So `currentTask` is in scope
        # for the developer and was in NO analyzer scope — walking the body
        # without it fires 10 spurious E2051 across the corpus, one of them in
        # negatives/currentTaskNameBind, where a bogus error would have let
        # run_negatives stay green for the wrong reason. Measured: 10 spurious
        # without the bind, 0 with it.
        #
        # This is the phase that actually repairs the floor. Concurrency bodies
        # with non-trivial receivers are where the unwalked-body hole silently
        # disabled the overflow-PANIC contract of I.F.ii(a.iii) — the emitter
        # cannot choose the CHECKED form without a resolved type, so
        # `total.data + v` through a `Mutex[int32]` emitted a raw `+`.
        # concurrentContractSmoke goes 1 -> 8 checked-arithmetic sites.
        body_scope = scope.with_local("currentTask", TypeRef("Task"))
        _walk_block(stmt.body, body_scope, tables, expr_types)
        return scope

    if isinstance(stmt, RepeatStmt):
        # REPEAT (n) { } / REPEAT n { } — a counted loop that binds NOTHING, so
        # the body runs in the enclosing scope exactly like the BODY-ONLY family
        # above; the only extra work is typing the `count` expression itself.
        #
        # This walk carries real weight: it is what sees an E2007 narrowing in a
        # REPEAT body (`uintN mod = x - 10 * xDiv10`, both operands uint64, is
        # one; NumericUtilities.truncateToUint32 is the remedy).
        if getattr(stmt, "count", None) is not None:
            type_expr(stmt.count, scope, tables, expr_types)
        _walk_block(stmt.body, scope, tables, expr_types)
        return scope

    # STILL NOT type-walked here — ONE type, and it is an EXCLUSION rather than
    # a deferral.
    #
    # DO NOT re-derive that claim from any list — including this comment. A
    # list that asserts closure hides the type it misses. The only reliable
    # check is to reflect over every body-bearing Stmt dataclass and confirm
    # each is named in this dispatch; tests/test_stmt_walk_typing.py does
    # exactly that, and will fail if a new statement type is added without a
    # branch here.
    #
    #   WhenImplementsStmt — walked above in its runtime, category and generic
    #     forms; any other shape is EXCLUDED BY DESIGN, not deferred. It lowers to
    #     `if constexpr`, so exactly one arm survives per concrete T and the
    #     other is deliberately never checked against it. Walking both fires 4
    #     real errors on discarded arms (E3023 in Array.ev, 3x E6065 in Data) —
    #     the predicted `if constexpr` failure, confirmed by measurement.
    #
    # ValueMatchStmt/MatchStmt ARE walked (above). BreakStmt, ContStmt,
    # ForeignBlockStmt, etc. have no expressions to type.
    return scope


# ── §D: LAMBDA-parameter signature inference (I.F.v) ─────────────────────────
# A lambda literal passed to a `LAMBDA` parameter has its BODY typed here — which
# needs its parameters' types. Those are inferred from how the RECEIVING method
# invokes the parameter: the invocation's arg types are the lambda's param types;
# the context the result flows into is the lambda's return type. Codegen is
# `auto`-deduced, so this inference exists to type the body + drive diagnostics.


def _lambda_param_names(method):
    """Does:    collects the names of a method's LAMBDA-typed parameters.
    When:    _compute_type's MethodCallExpr arm, to spot an invocation of a LAMBDA
             parameter inside the method that receives it.
    Expects: method: a method declaration (anything with `params`).
    Returns: the set of names; empty when there are none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return {
        p.name
        for p in (getattr(method, "params", []) or [])
        if getattr(getattr(p, "type", None), "name", None) == "LAMBDA"
    }


def _typer_resolved(type_ref, tables):
    """Does:    resolves a TypeRef the typer holds in the run's type universe, for the
             conversion algebra.
    When:    _type_lambda_arg, before the E7032 result-fit check.
    Expects: type_ref: a TypeRef. tables: the symbol tables; their `type_universe` when
             set, else a universe built from them on the spot.
    Returns: the resolved type; a name the universe does not declare reads as a type
             parameter of that name.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; a resolver error propagates.

    The typer runs before the scope-aware resolution of `resolve_names`, so it resolves
    as build_ir does: reading an undeclared name as a type parameter is what the
    algebra's name compare read before (`slot_fits` treats an unbound parameter as
    undecidable).
    """
    from compiler.common.type_resolution import resolve_typeref

    universe = getattr(tables, "type_universe", None)
    if universe is None:
        from compiler.common.type_resolution import _build_type_universe
        from types import SimpleNamespace

        universe = _build_type_universe(SimpleNamespace(symbols=tables), {})
    return resolve_typeref(type_ref, universe)


def _lookup_method_decl(recv_t, method_name, tables):
    """Does:    finds the method named `method_name` on a receiver type's class or
             interface.
    When:    _compute_type's MethodCallExpr arm, to find a LAMBDA parameter's
             receiving method.
    Expects: recv_t: the receiver's TypeRef. method_name: the method. tables: the
             symbol tables.
    Returns: the first MethodDecl with that name, through the dep-inclusive
             `tables.classes` map too, so kernel and dependency generics (`Array.map`)
             resolve, not only local classes; None when not found.
    Mutates: nothing.
    Fails:   returns None for UNKNOWN_TYPE or a nameless receiver.
    Errors:  never.
    """
    if recv_t is UNKNOWN_TYPE or not getattr(recv_t, "name", None):
        return None
    return method_decl_named(recv_t.name, method_name, tables)


def method_decl_named(type_name, method_name, tables):
    """Does:    finds the method named `method_name` on the class or interface named
             `type_name`; _lookup_method_decl by the receiver's type NAME.
    When:    _lookup_method_decl; call_type_arg_diagnostics, which holds the receiver's
             resolved type rather than the typer's TypeRef.
    Expects: type_name: a class or interface name. method_name: the method. tables: the
             symbol tables.
    Returns: the first MethodDecl with that name, looking up a class, then an interface,
             then the dep-inclusive `tables.classes` map; None when not found.
    Mutates: nothing.
    Fails:   returns None for an unknown type or method.
    Errors:  never.
    """
    decl = (
        tables.lookup_class(type_name)
        or tables.lookup_interface(type_name)
        or (getattr(tables, "classes", None) or {}).get(type_name)
    )
    if decl is None:
        return None
    for m in getattr(decl, "methods", []) or []:
        if getattr(m, "name", None) == method_name:
            return m
    return None


def _method_candidates(recv_t, method_name, tables):
    """Does:    lists EVERY same-name method on a receiver type, not just the first.
    When:    _compute_type's MethodCallExpr arm, to give _arg_slot_ctx the overloads.
    Expects: recv_t: the receiver's TypeRef. method_name: the method. tables: the
             symbol tables.
    Returns: the methods with that name, in declaration order; [] for UNKNOWN_TYPE, a
             nameless receiver or an unknown type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `_lookup_method_decl` returns the first match, which is right for the LAMBDA lookup
    it was written for and wrong for deciding a literal's slot: for `HexCodec.toHex` it
    hands back the `ByteBuffer` overload, so a `binary` argument would be typed against
    a class.
    """
    if recv_t is UNKNOWN_TYPE or not getattr(recv_t, "name", None):
        return []
    decl = (
        tables.lookup_class(recv_t.name)
        or tables.lookup_interface(recv_t.name)
        or (getattr(tables, "classes", None) or {}).get(recv_t.name)
    )
    if decl is None:
        return []
    return [
        m for m in (getattr(decl, "methods", []) or []) if getattr(m, "name", None) == method_name
    ]


def _arg_slot_ctx(cands, i, n_args, arg):
    """Does:    picks the declared type of argument slot `i` as a literal's typing
             context, when that slot is UNAMBIGUOUS across the overloads.
    When:    _compute_type's MethodCallExpr arm, for each non-lambda argument.
    Expects: cands: the same-name methods. i: the slot index. n_args: the call's argument
             count. arg: the argument expression.
    Returns: the slot's TypeRef when every arity-matching candidate declares the same
             type there, or, for an integer literal, when exactly ONE candidate declares
             a primitive whose range holds its value; None otherwise.
    Mutates: nothing.
    Fails:   returns None when no candidate matches the arity or none types the slot.
    Errors:  never.

    A literal has no inherent width (`0xAB` is a VALUE), so the slot decides, and
    Constitution I.D(c.i) says as much: a `binary` literal "is written in hexadecimal or
    binary ... never in decimal", adopting its type "as any literal adopts its slot". A
    declaration slot already does this (`binary b = 0xAB`); an argument slot must too.
    The second rule is what resolves `HexCodec.toHex(0xAB)` against
    `(ByteBuffer)` and `(binary)`: a class is not a slot an integer literal can adopt.
    Where two candidates could BOTH accept the value, no context is supplied and the
    literal keeps its context-free type rather than a guess between them.
    """
    fit = [m for m in cands if len(getattr(m, "params", []) or []) == n_args]
    if not fit:
        return None
    types = []
    for m in fit:
        ps = getattr(m, "params", []) or []
        types.append(getattr(ps[i], "type", None) if i < len(ps) else None)
    named = [ty for ty in types if ty is not None]
    if not named:
        return None
    if all(getattr(ty, "name", None) == getattr(named[0], "name", None) for ty in named):
        return named[0]
    if not isinstance(arg, INTEGER_LITERALS):
        return None
    accepting = []
    for ty in named:
        cp = primitives.get(primitives.canonical(ty.name or "") or (ty.name or ""))
        if cp is None:
            continue  # a class slot: a literal cannot adopt it
        lo, hi = primitives.int_range(cp)
        if lo is not None and hi is not None and lo <= arg.value <= hi:
            accepting.append(ty)
    return accepting[0] if len(accepting) == 1 else None


def _iter_for_stmts(obj):
    """Does:    yields every counted `FOR` statement under a node, at any depth.
    When:    _infer_lambda_sig, to bind FOR counters in its flat scope; itself,
             recursively.
    Expects: obj: an AST node, a list or tuple of them, or any field value.
    Returns: a generator of ForStmt nodes, outer before inner.
    Mutates: nothing.
    Fails:   yields nothing for a scalar, None or a non-dataclass object.
    Errors:  never.
    """
    if isinstance(obj, ForStmt):
        yield obj
    if obj is None or isinstance(obj, (str, bytes, int, float, bool)):
        return
    if isinstance(obj, (list, tuple)):
        for x in obj:
            yield from _iter_for_stmts(x)
        return
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            yield from _iter_for_stmts(getattr(obj, f.name, None))


def _infer_lambda_sig(target_method, param_name, tables, enclosing_class=None, expr_types=None):
    """Does:    infers the (param types, return type) of a method's LAMBDA parameter,
             reading the first place its body invokes it.
    When:    _export_lambda_signatures (with expr_types); _type_lambda_arg (without);
             tests/test_lambda_sig_inference_scope.py.
    Expects: target_method: the method receiving the lambda. param_name: the LAMBDA
             parameter. tables: the symbol tables. enclosing_class: the class whose
             fields the body reads, or None. expr_types: the side table the body walk
             filled, or None.
    Returns: (list of param TypeRefs, return TypeRef); the return is UNKNOWN_TYPE when no
             recognised flow context is found.
    Mutates: nothing lasting: names the speculative re-type records unresolved are
             withdrawn from tables.unresolved_varrefs before it returns.
    Fails:   returns None when the parameter is never invoked (under-determined).
    Errors:  never.

    An invocation argument's type is read first from `expr_types`, which holds each
    expression's type IN ITS REAL LEXICAL SCOPE (FOR-loop coordinates, block bindings,
    WHEN narrowing), so `f(.data[i,j])` inside `FOR (i,j) IN .data` resolves to the
    element type. Only when the walk recorded nothing does it re-type the argument in a
    flat scope of params, local declarations, FOR counters (int64, as the walk types
    them) and the class's fields. That re-type is SPECULATIVE and cannot see every
    binding, so whatever it records unresolved is withdrawn, or correct code gets E2051.
    Without the FOR counters, a lambda passed to an instance's `map` would go untyped
    (`Array[Array[String]].map(LAMBDA x: DUPLICATE x)`).
    """
    from compiler.analyze.support import _iter_method_calls, _iter_vardecls

    body = getattr(target_method, "body", []) or []
    invs = [
        mc
        for mc in _iter_method_calls(body)
        if type(getattr(mc, "obj", None)).__name__ == "SelfRef"
        and getattr(mc, "method", None) == param_name
    ]
    if not invs:
        return None
    locs = {p.name: p.type for p in (getattr(target_method, "params", []) or [])}
    for vd in _iter_vardecls(body):
        if getattr(vd, "type", None) is not None:
            locs[vd.name] = vd.type
    # The FOR counters, int64 as the walk types them (`_walk_stmt`'s ForStmt arm):
    # `func(.data[i])` is THE invocation shape, and without `i` the argument re-types
    # to `?` — which left a lambda passed to an instance's `map` untyped (B2,
    # `Array[Array[String]].map(LAMBDA x: DUPLICATE x)`).
    for loop in _iter_for_stmts(body):
        locs.setdefault(loop.var, _T_INT64)
    fields = {f.name: f.type for f in (getattr(enclosing_class, "fields", []) or [])}
    tm_scope = Scope(
        parameters=locs,
        fields=fields,
        enclosing_class=enclosing_class,
        enclosing_method=target_method,
        enclosing_module=template_uses.home_module(
            enclosing_class, getattr(tables, "current_module", "")
        ),
    )
    et: dict = {}
    first = invs[0]

    def _arg_type(a):
        # Prefer the type the real body-walk recorded (correct loop/block scope) —
        # e.g. a lambda invoked with a plain param `f(x)`.
        """Does:    types one invocation argument for the lambda signature.
        When:    _infer_lambda_sig, for each argument of the first invocation.
        Expects: a: the argument expression.
        Returns: the type the body walk recorded for it when there is one; for an N-D
                 subscript `f(.data[i, j])`, the array's element type, typing only the
                 receiver; else the type a flat re-type in the inference scope gives.
        Mutates: the inference's private side table and, for the flat re-type, the tables'
                 side records (withdrawn by the caller for unresolved names).
        Fails:   gives UNKNOWN_TYPE when the flat re-type cannot resolve the argument.
        Errors:  never.

        The N-D element type is INDEPENDENT of the indices, so the loop-variable indices are
        never typed in the flat scope; typing them would spuriously record them unresolved
        (E2051). The analyzer otherwise leaves MultiIndex untyped.
        """
        if expr_types is not None:
            t = type_by_nid(expr_types, a)
            if t is not None:
                return t
        # An ND multi-subscript arg `f(.data[i, j])`: the element type is the
        # array's element and is INDEPENDENT of the indices, so type only the
        # receiver (a field/param already in `tm_scope`) and never the loop-var
        # indices — typing those in this flat scope would spuriously record them
        # unresolved (E2051). The analyzer otherwise leaves MultiIndex untyped.
        if isinstance(a, MultiIndexExpr):
            rt = type_expr(getattr(a, "obj", None), tm_scope, tables, et)
            if rt is not None and getattr(rt, "is_ndarray", False):
                return TypeRef(rt.name, namespace=rt.namespace)
        return type_expr(a, tm_scope, tables, et)

    # INFERENCE IS SPECULATIVE: the flat scope above has no FOR-loop variable or
    # block binding, so re-typing `func(.data[i])` in it cannot resolve `i`. The
    # real body walk is what reports a genuinely undefined name; anything this
    # re-type records is withdrawn, or correct code gets E2051.
    unresolved = tables.unresolved_varrefs if tables is not None else None
    recorded = len(unresolved) if unresolved is not None else 0
    ptypes = [_arg_type(a) for a in (getattr(first, "args", []) or [])]
    rtype = _infer_invoke_return_context(target_method, first, tm_scope, tables, et)
    if unresolved is not None:
        del unresolved[recorded:]
    return ptypes, rtype


def _infer_invoke_return_context(method, invoke, scope, tables, et):
    """Does:    finds the type an invocation's result flows into, by its syntactic
             context in the method's body.
    When:    _infer_lambda_sig, for the lambda's return type; _compute_type's
             MethodCallExpr arm, typing a call of a LAMBDA parameter in its own method.
    Expects: method: the method whose body holds the call. invoke: the call node.
             scope: the Scope to type receivers in. tables: the symbol tables. et: the
             side table to type into.
    Returns: the element type of `coll` for `coll->append(invoke)` or `appendCopy`; the
             method's return type for `RETURN invoke`; the declared type for
             `T x = invoke`; the target's scope type for `x := invoke` or `x = invoke`;
             boolean for `IF invoke`; UNKNOWN_TYPE when none matches.
    Mutates: et, through typing the append receiver.
    Fails:   gives UNKNOWN_TYPE for a context it does not recognise; it searches IF
             branches and any statement's `body`, not ELSE IF conditions or RECOVER arms.
    Errors:  never.
    """
    from compiler.analyze.support import _iter_method_calls

    body = getattr(method, "body", []) or []
    for mc in _iter_method_calls(body):  # append-arg context (map)
        if getattr(mc, "method", None) in ("append", "appendCopy") and any(
            a is invoke for a in (getattr(mc, "args", []) or [])
        ):
            rt = type_expr(getattr(mc, "obj", None), scope, tables, et)
            if rt is not None and getattr(rt, "params", None):
                return rt.params[0]
    result = [UNKNOWN_TYPE]

    def visit(stmts):
        """Does:    searches a statement list for the context the invocation flows into,
                 descending into IF branches and any statement's `body`.
        When:    _infer_invoke_return_context, on the method body; itself, recursively.
        Expects: stmts: a statement list, or None.
        Returns: True once a context is found; False otherwise.
        Mutates: result[0] in the enclosing function: the found context's type.
        Fails:   returns False when nothing matches.
        Errors:  never.
        """
        for s in stmts or []:
            nm = type(s).__name__
            if nm == "ReturnStmt" and getattr(s, "expr", None) is invoke:
                result[0] = getattr(method, "return_type", None) or UNKNOWN_TYPE
                return True
            if nm == "VarDecl" and getattr(s, "init", None) is invoke:
                result[0] = getattr(s, "type", None) or UNKNOWN_TYPE
                return True
            if nm == "AssignStmt" and getattr(s, "expr", None) is invoke:
                result[0] = scope.lookup(getattr(s, "name", "")) or UNKNOWN_TYPE
                return True
            if nm == "IfStmt":
                ifc = getattr(s, "if_clause", None)
                if ifc is not None and getattr(ifc, "cond", None) is invoke:
                    result[0] = _T_BOOLEAN
                    return True
                if ifc is not None and visit(getattr(ifc, "body", None)):
                    return True
                for ec in getattr(s, "elif_clauses", None) or []:
                    if visit(getattr(ec, "body", None)):
                        return True
                if visit(getattr(s, "else_body", None)):
                    return True
                continue
            if visit(getattr(s, "body", None)):  # FOR/WHILE/FOREACH body
                return True
        return False

    visit(body)
    return result[0]


def _lambda_kind(nm):
    """Does:    sorts a type name into a coarse KIND for the conservative lambda return
             check, mirroring E2021.
    When:    _type_lambda_arg, for the E7028 cross-kind check.
    Expects: nm: a type name, or None.
    Returns: "string" for String, "primitive" for an active primitive, "class" for any
             other name; None for None, "" or "?" (unresolved: never fire).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not nm or nm in ("?",):
        return None
    if nm == "String":
        return "string"
    if primitives.is_active(nm):
        return "primitive"
    return "class"


def _declaring_class(recv_t, method, tables):
    """Does:    finds the class that declares a method, walking up the EXTENDS chain from
             the receiver's type (`OrderedArray[int32]` inherits `map` from
             `Array[int32]`).
    When:    _type_lambda_arg, to give the lambda inference the declaring class's fields.
    Expects: recv_t: the receiver's TypeRef, or None. method: the MethodDecl object.
             tables: the symbol tables, or None.
    Returns: the ClassDecl whose methods include that very object; None when none does.
    Mutates: nothing.
    Fails:   returns None for an unknown receiver, tables without `lookup_class`, or a
             cycle in the chain.
    Errors:  never.
    """
    if recv_t is None or tables is None or not hasattr(tables, "lookup_class"):
        return None
    decl = tables.lookup_class(getattr(recv_t, "name", "") or "")
    seen: set = set()
    while decl is not None and decl.name not in seen:
        seen.add(decl.name)
        if any(m is method for m in (getattr(decl, "methods", None) or ())):
            return decl
        decl = parent_declaration(decl, tables)
    return None


def _published_method(declaring, method, tables):
    """Does:    finds, in a dependency's published template, the whole method (body
             included) that a signature-only declaration stands for.
    When:    _type_lambda_arg, when the receiving method has no body to read.
    Expects: declaring: the ClassDecl declaring the method. method: its MethodDecl.
             tables: the symbol tables, carrying `published_templates`.
    Returns: (the whole ClassDecl, the whole MethodDecl); (None, None) when the class is
             not a published template or no method matches by name and parameter names.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    whole = (getattr(tables, "published_templates", None) or {}).get(getattr(declaring, "name", ""))
    if whole is None or whole is declaring:
        return None, None
    names = [p.name for p in (getattr(method, "params", None) or ())]
    for m in getattr(whole, "methods", None) or ():
        if m.name == method.name and [p.name for p in (m.params or ())] == names:
            return whole, m
    return None, None


def _lambda_sig_in_receiver_terms(sig, recv_t, declaring, tables):
    """Does:    rewrites a lambda signature from the declaring class's type parameters
             into the receiver's arguments: `LAMBDA(T) -> boolean` on an `Array[int32]`
             is `(int32) -> boolean`.
    When:    _type_lambda_arg, on a signature read from the receiving body or from an
             exported `.headers` signature.
    Expects: sig: (param TypeRefs, return TypeRef). recv_t: the receiver's TypeRef, or
             None. declaring: the ClassDecl that declares the receiving method, or None.
             tables: the symbol tables.
    Returns: the rewritten (param TypeRefs, return TypeRef); `sig` itself when the
             declaring class is not generic or the receiver cannot be walked to it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Substitution is PER HOP up the EXTENDS chain, as `_resolve_field_type` does it: a
    method inherited from `Array[T]` by `Child[U] EXTENDS Array[U]` is read with T bound
    to what the receiver bound U to.
    """
    if recv_t is None or declaring is None or not getattr(declaring, "type_params", None):
        return sig
    cur_decl = tables.lookup_class(getattr(recv_t, "name", "") or "")
    cur_recv = recv_t
    seen: set = set()
    while cur_decl is not None and cur_decl.name not in seen:
        seen.add(cur_decl.name)
        tp = list(getattr(cur_decl, "type_params", None) or [])
        if cur_decl is declaring or cur_decl.name == declaring.name:
            ptypes, rtype = sig
            return (
                [_substitute_type_params(t, cur_recv, tp) for t in ptypes],
                _substitute_type_params(rtype, cur_recv, tp) if rtype is not None else None,
            )
        ref = class_parent_ref(cur_decl) if isinstance(cur_decl, ClassDecl) else None
        if ref is None:
            break
        parent_t = _edge_type_in_child_terms(ref, cur_recv, tp)
        nxt = tables.lookup_class(parent_t.name)
        if nxt is None:
            break
        cur_recv, cur_decl = parent_t, nxt
    return sig


def _type_lambda_arg(lam, target_method, param_name, outer_scope, tables, expr_types, recv_t=None):
    """Does:    types a lambda literal passed to a LAMBDA parameter: infers its signature,
             binds its params into the body's scope, types the body, and records the
             section D signature findings for the drain pass.
    When:    _compute_type's MethodCallExpr arm, for a LambdaExpr argument in a slot
             declared LAMBDA.
    Expects: lam: the LambdaExpr. target_method: the receiving MethodDecl, or None.
             param_name: its LAMBDA parameter. outer_scope: the call site's Scope.
             tables: the symbol tables. expr_types: the side table being filled.
             recv_t: the receiver's TypeRef, or None.
    Returns: the inferred (param types, return type) signature, or None.
    Mutates: expr_types; tables.lambda_findings; tables.lambda_results_accepted (the
             positive branch); a cached type hierarchy on
             `tables._lambda_hier` when the tables can carry it.
    Fails:   binds no params when no signature is found; an unmatched param binds to
             UNKNOWN_TYPE.
    Errors:  never; it records E7027 (arity), E7028 (cross-kind return), E7030 (no
             signature to read, or one whose owed type cannot be determined) and E7032
             (the result is not exactly the owed type) for expr_diagnostics to report.

    The signature is READ, never guessed (I.F.v), from the receiving method's body (with
    the DECLARING class's fields in scope, so an instance's `map` can read `.data`); else
    from the whole template a dependency publishes, for a generic dependency method,
    whose declaration here is cut to its signature; else from the signature a dependency
    exported on its parameter in `.headers`. Each is written in the declaring class's
    type parameters and read in the receiver's terms. A lambda with none of the three is
    E7030. The result must be EXACTLY the owed type: no widening; a bare literal takes
    the owed type, as `int32 n := 0` does.
    """
    # The class that DECLARES the receiving method gives the body's fields: an
    # instance's `map` invokes `func(.data[i])`, and without `.data` in scope the
    # argument re-typed to `?` and the lambda's `x` stayed untyped (E9039 at
    # build_ir: lambdaSmoke, `nums->map(LAMBDA x: x * 2)`, flag-on). A generic
    # dependency's method has no body here and never reached this scan.
    declaring = (
        _declaring_class(recv_t, target_method, tables) if target_method is not None else None
    )
    sig = (
        _infer_lambda_sig(target_method, param_name, tables, enclosing_class=declaring)
        if target_method is not None
        else None
    )
    # A dependency's GENERIC method arrives cut to its signature, but its module
    # publishes the whole template, bodies included: read the body there, exactly as a
    # same-module body is read (`Array[T]->filter` invokes `IF pred(.data[i])`).
    if sig is None and target_method is not None and declaring is not None:
        whole, whole_m = _published_method(declaring, target_method, tables)
        if whole_m is not None:
            sig = _infer_lambda_sig(whole_m, param_name, tables, enclosing_class=whole)
    # A signature read from a dependency's `.headers` (cross_module) was inferred from
    # that method's body where it was written, so it holds a lambda to its arity as a
    # body here does (exported). E7028 below still skips it.
    cross_module = False
    exported = False
    # Cross-module EXPORTED signature (I.F.v): a dependency's NON-generic method carries
    # its LAMBDA param's inferred `(param types, return)` on the param's TypeRef, parsed
    # from `.headers`. A generic one is read from its published body above.
    if sig is None and target_method is not None:
        for _p in getattr(target_method, "params", []) or []:
            if getattr(_p, "name", None) == param_name:
                _pt = getattr(_p, "type", None)
                _lpts = getattr(_pt, "lambda_param_types", None)
                if _lpts:
                    sig = (list(_lpts), getattr(_pt, "lambda_return_type", None) or UNKNOWN_TYPE)
                    cross_module = True
                    exported = True
                break
    # Both sources are written in the DECLARING class's type parameters; the lambda
    # receives and owes them as the receiver binds them (`Array[int32]`: T is int32).
    if sig is not None:
        sig = _lambda_sig_in_receiver_terms(sig, recv_t, declaring, tables)
        tables.lambda_signatures[lam.nid] = (list(sig[0]), sig[1])
    # DEAD-CANDIDATE 2026-12-14 — the element-type guess. It bound every lambda param
    # AND the result to the receiver's first type argument, which cannot tell `filter`
    # (owes a boolean) from `map` (owes T). Every generic class now exports its
    # signature, so a lambda with neither a body nor an export to read is E7030:
    #     if sig is None and recv_t is not None:
    #         targs = template_uses.type_args(recv_t, tables)  # M3: an instance's element
    #         if targs:
    #             elem = targs[0]
    #             sig = ([elem for _ in (getattr(lam, "params", []) or [])], elem)
    #             cross_module = True
    src = getattr(getattr(outer_scope, "enclosing_class", None), "source_file", "") or ""
    line = getattr(lam, "line", 0) or 0
    lam_params = getattr(lam, "params", []) or []
    body_scope = outer_scope
    if sig is None:
        if target_method is not None:  # E7030 — param never invoked
            tables.lambda_findings.append((7030, src, line, lam))
    else:
        ptypes, _rtype = sig
        if (not cross_module or exported) and len(lam_params) != len(ptypes):  # E7027 — arity
            tables.lambda_findings.append((7027, src, line, lam))
        for j, pn in enumerate(lam_params):
            body_scope = body_scope.with_local(pn, ptypes[j] if j < len(ptypes) else UNKNOWN_TYPE)
    # Route through type_expr (with params bound into body_scope) so the generic
    # LambdaExpr arm types the body AND records the LambdaExpr's own `LAMBDA` type.
    type_expr(lam, body_scope, tables, expr_types)
    # E7028 — return-type mismatch (conservative cross-kind, expr-form body only;
    # skipped under an exported signature, as it always was). E7032 below is the
    # exact check and covers every case E7028 does.
    if sig is not None and not cross_module and not getattr(lam, "is_block", False):
        _ptypes, rtype = sig
        body_t = type_by_nid(expr_types, getattr(lam, "body", None))
        ek = _lambda_kind(getattr(rtype, "name", None)) if rtype is not None else None
        ak = _lambda_kind(getattr(body_t, "name", None)) if body_t is not None else None
        if ek is not None and ak is not None and ek != ak:
            tables.lambda_findings.append((7028, src, line, lam))
    # E7032 — the lambda's RESULT does not fit what the receiver expects it to
    # produce. E7028 above is deliberately narrow: cross-KIND only, and only for
    # an expression-form body. That leaves two holes. A BLOCK body — the form
    # anything past a single expression must use — was never checked at all, and
    # a same-kind mismatch (`float64` where an `int32` is owed) is not a kind
    # difference, so nothing saw it.
    #
    # What the lambda owes is decided by the RECEIVER, not by the declaration: a
    # lambda parameter is bare (`METHOD map(LAMBDA func)`) and the method's own
    # return type cannot settle it either, since `map` and `filter` are both
    # `RETURNS Array[T]` while one owes T and the other a boolean. `sig` carries
    # the answer: `_infer_lambda_sig` reads how the result is USED in the callee's
    # body, in the receiver's terms, so `Array[int32]->filter` owes a boolean.
    #
    # An owed type nobody can determine (the body uses `f(x)` where nothing says
    # what it must be, `1 + f(2)`) is not judged as anything: it is E7030.
    # The positive branch: every result this check judged was ADMITTED (strictly),
    # so the lambda's result is proven accepted. Anything skipped proves nothing.
    _results_admitted = False
    if sig is not None:
        _pt2, _rt2 = sig
        _wn = getattr(_rt2, "name", None)
        if not _wn or _wn == "?":
            tables.lambda_findings.append((7030, src, line, lam))
        else:
            _results_admitted = True
            _bodies = (
                (getattr(lam, "body", None) or ()) if getattr(lam, "is_block", False) else ((lam,),)
            )
            for _st in _bodies:
                _e = (
                    getattr(_st, "expr", None) or getattr(_st, "value", None)
                    if getattr(lam, "is_block", False)
                    else getattr(lam, "body", None)
                )
                if _e is None:
                    continue
                _bt = type_by_nid(expr_types, _e)
                if _bt is None or getattr(_bt, "name", None) in (None, "?"):
                    _results_admitted = False
                    continue
                # The hierarchy is what lets the verdict judge a non-primitive
                # pair at all — without it a String landing in an int32 slot
                # falls through as "cannot say". Built once and cached on
                # `tables`; it is pure and derived, so caching changes nothing.
                _h = getattr(tables, "_lambda_hier", None)
                if _h is None:
                    from compiler.analyze.type_hierarchy import build_type_hierarchy

                    _h = build_type_hierarchy(tables)
                    # A `tables` that cannot carry the attribute (slots, a
                    # frozen stand-in) simply rebuilds it next time.
                    with contextlib.suppress(AttributeError):
                        tables._lambda_hier = _h
                # The algebra reads RESOLVED types;
                # the typer resolves its two operands in the run's universe.
                _got, _owed = _typer_resolved(_bt, tables), _typer_resolved(_rt2, tables)
                from compiler.analyze.support import SlotVerdict, lambda_result_verdict

                # EXACT, not assignable (I.F.v): the signature is read, never guessed,
                # so there is one owed type, and a primitive result must BE it. An
                # int16 where an int32 is owed is refused, though it would widen into
                # an int32 slot anywhere else; a bare literal takes the owed type, as
                # `int32 n := 0` does.
                _v = lambda_result_verdict(_got, _owed, _h, expr=_e)
                if _v is SlotVerdict.ADMITTED:
                    continue
                _results_admitted = False
                if _v is not SlotVerdict.REFUSED:
                    continue
                tables.lambda_findings.append((7032, src, line, _e))
                _results_admitted = False
                break
    # The positive branch: a signature this module states, the arity it states, no
    # finding against this lambda, and every result admitted.
    if (
        _results_admitted
        and sig is not None
        and len(lam_params) == len(sig[0])
        and not any(f[3] is lam for f in tables.lambda_findings)
    ):
        tables.lambda_results_accepted.add(lam.nid)
    return sig


# ── Expression typing (the heart of this pass) ─────────────────────────────


def _param_scope_type(p):
    """Does:    gives a parameter's type as its own body reads it: a variadic `T... args`
             is an ARRAY of T inside the body (`args.length`, `args[i]`).
    When:    type_program, building each INIT's and method's parameter scope.
    Expects: p: a parameter declaration.
    Returns: a copy of the type with is_array set, for a variadic parameter whose type
             is not already an array; the declared type otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A variadic parameter's declared `type` is the element type, which is what each
    caller's argument is checked against.
    """
    if getattr(p, "variadic", False) and p.type is not None and not p.type.is_array:
        return dataclasses.replace(p.type, is_array=True)
    return p.type


def type_expr(
    expr,
    scope: Scope,
    tables: SymbolTables,
    expr_types: dict[int, TypeRef],
    ctx: TypeRef | None = None,
) -> TypeRef:
    """Does:    computes and caches the type of one expression; a node types ONCE,
             memoised on its nid.
    When:    the typing walk only: type_program, _walk_stmt, and the typing core's own
             recursion (_compute_type, _compute_literal, _type_lambda_arg, ...); it has
             no caller outside this module.
    Expects: expr: an expression node. scope: the Scope at that point. tables: the
             symbol tables. expr_types: the side table. ctx: the EXPECTED TYPE (the
             declared type of the slot this expression is computed FOR), or None.
    Returns: the cached type when the node already has one; else the computed type,
             UNKNOWN_TYPE when it cannot be resolved.
    Mutates: expr_types[expr.nid], and the side records _compute_type writes on
             `tables`.
    Fails:   gives UNKNOWN_TYPE for an unresolvable expression; caches nothing for a
             node without a nid.
    Errors:  never; unresolved names are recorded, not reported.

    `ctx` comes from a declaration, an assignment, a RETURN or an argument slot. It
    flows only through arithmetic, and it decides the width the arithmetic is performed
    AT. Without it the width would come from the operands alone, which is wrong in both
    directions: `int8 a = 100  int8 c = a + a` would compute in C++-promoted `int` and
    truncate the 200 back to -56 with NO panic, while `int8 a = 2  int16 c = a ^ 10` would
    compute in int8 and PANIC even though the int16 receiver has room for 1024.

    MEMOISATION is safe only because `type_expr` is private to this module and
    `_walk_stmt` is the single place a slot's RHS is typed, so the context-bearing call
    is always the first one. Do not call `type_expr` on a sub-expression before its
    statement walks it. The side table is keyed by node.nid.
    """
    cached = type_by_nid(expr_types, expr)
    if cached is not None:
        return cached
    t = _compute_type(expr, scope, tables, expr_types, ctx)
    # The side-table is keyed by node.nid; reads go through type_by_nid().
    _nid = getattr(expr, "nid", None)
    if _nid is not None:
        expr_types[_nid] = t
    return t


_LITERAL_NODE_TYPES = (
    *INTEGER_LITERALS,
    FloatLit,
    BoolLit,
    CharLit,
    StringLit,
    StatusLit,
    NoneLit,
    EmptyLit,
    ArrayLit,
    ComplexLit,
)


def _compute_literal(
    expr,
    scope: Scope,
    tables: SymbolTables,
    expr_types: dict[int, TypeRef],
    ctx: TypeRef | None = None,
) -> TypeRef | None:
    """Does:    types a literal node: the literal arms of `_compute_type`.
    When:    _compute_type, first in its routing chain.
    Expects: expr: any expression node. scope: the current Scope. tables: the symbol
             tables. expr_types: the side table. ctx: the slot's type, or None.
    Returns: None when `expr` is not a literal (the router continues its chain). An
             integer, float or char literal takes its SLOT when the value fits it, else
             the context-free default (`literal_types` via `_literal_ctx_type`; a float
             literal takes any float slot). boolean, String and STATUS are fixed; NONE and EMPTY are
             UNKNOWN_TYPE (consumers propagate the slot); a complex literal is
             `complex`; an array literal is an array of the slot's element type when
             the slot is a 1-D array, else of its first element's type.
    Mutates: expr_types, for the sub-expressions it types: a STATUS literal's message
             and code, a complex literal's parts, every array element.
    Fails:   never.
    Errors:  never.

    Each array element is typed AGAINST THE SLOT'S ELEMENT TYPE: `binary[] bytes =
    [1, 2, 255]` hands every element a `binary` context, so a literal adopts the octet
    as it would in `binary b = 1`. An element that fails to adopt it
    (`binary[] bytes = [0x1FF]`) keeps its own stamp, so a per-element validator such
    as E2022's uniformity check sees the disagreement. A complex literal's parts take
    their context-free default.
    """
    if not isinstance(expr, _LITERAL_NODE_TYPES):
        return None
    if isinstance(expr, (*INTEGER_LITERALS, FloatLit, CharLit)):
        return _literal_ctx_type(expr, ctx)
    if isinstance(expr, BoolLit):
        return _T_BOOLEAN
    if isinstance(expr, StringLit):
        return _T_STRING
    if isinstance(expr, StatusLit):
        # EvIR completeness: type-walk the message + optional code so every
        # sub-expression carries a resolved type (build_ir's total guard needs
        # them). The C++ emitter never reads these entries, so emit stays
        # byte-identical; they exist for the EvIR boundary.
        if expr.msg is not None:
            type_expr(expr.msg, scope, tables, expr_types)
        if expr.code is not None:
            type_expr(expr.code, scope, tables, expr_types)
        return _T_STATUS
    if isinstance(expr, (NoneLit, EmptyLit)):
        return UNKNOWN_TYPE
    if isinstance(expr, ComplexLit):
        # `real + coeff im`: each part is its own numeric literal and takes its
        # context-free default (build_ir lowers both into `number`, which is
        # not a slot a literal adopts). Untyped, `RETURN (r + 0im)` would leave
        # its `0` as a literal.default_type fallback.
        if expr.real is not None:
            type_expr(expr.real, scope, tables, expr_types)
        type_expr(expr.imag, scope, tables, expr_types)
        return TypeRef("complex")
    # ArrayLit — type every element: the per-element entries feed E2022's
    # cross-element uniformity check and any future per-element validators.
    # Each element is typed AGAINST THE SLOT'S ELEMENT TYPE, when there is one:
    # `binary[] bytes = [1, 2, 255]` hands every element a `binary` context, so
    # a literal adopts the octet exactly as it would in `binary b = 1`, and is
    # stamped that way for build_ir. Without it the elements would default (int64),
    # the analyzer would never see a decimal in an octet slot, and the emitted
    # `EvArray<binary> = {1, 2, 255}` would be clang's to refuse.
    element_ctx = None
    if (
        ctx is not None
        and getattr(ctx, "is_array", False)
        and not getattr(ctx, "is_ndarray", False)
    ):
        element_ctx = TypeRef(ctx.name, params=ctx.params, namespace=ctx.namespace)
    element_type: TypeRef = UNKNOWN_TYPE
    for index, element in enumerate(expr.elements or []):
        typed = type_expr(element, scope, tables, expr_types, element_ctx)
        if index == 0:
            element_type = typed
    # The literal's own type is the SLOT's when it has one — an element that
    # failed to adopt it (`binary[] bytes = [0x1FF]`) keeps its own stamp, so a
    # per-element validator can see the disagreement instead of the whole
    # literal quietly re-typing itself to the misfit.
    if element_ctx is not None:
        element_type = element_ctx
    return TypeRef(
        element_type.name,
        params=element_type.params,
        namespace=element_type.namespace,
        is_array=True,
    )


def _compute_type(
    expr,
    scope: Scope,
    tables: SymbolTables,
    expr_types: dict[int, TypeRef],
    ctx: TypeRef | None = None,
) -> TypeRef:
    """Does:    computes the TypeRef of one expression node, typing its sub-expressions on
             the way: a router over one `isinstance` chain of node kinds.
    When:    type_expr, on a node's first typing (a cache miss in `expr_types`).
    Expects: expr: an AST expression node. scope: the lexical Scope at the node.
             tables: the module's SymbolTables. expr_types: the nid-keyed side table.
             ctx: the slot's declared type when one is known (a declaration, argument,
             return), else None; it flows to literals and through arithmetic only.
    Returns: the node's type; UNKNOWN_TYPE for anything it cannot type (NONE/EMPTY, a
             FOREIGN block, `$=`/`$RETURNED`, an unresolved name or call).
    Mutates: expr_types, through type_expr on every sub-expression and by direct writes
             for a literal that adopts its partner's type, a literal under a unary sign,
             and a decimal literal re-typed to its smallest fit before `INTO`/`AS` a
             primitive. tables: `type_name_varrefs` (a VarRef naming a class),
             `unresolved_varrefs` (an unknown bare name or a bare field read),
             `identity_good_subjects` / `identity_bad_subjects`; and the identity_facts
             side table (one record per IDENTITY expression).
    Fails:   returns UNKNOWN_TYPE.
    Errors:  none of its own: it reports nothing. An unknown name is recorded for E2051
             (diagnose_expr_types) and a bad IDENTITY subject for E2141
             (identity_diagnostics); an exception from a callee propagates.

    The literal arms live in `_compute_literal` (split out so the literal rule
    is one visible function rather than the first forty lines of a four-hundred-line
    chain); everything else (names, operators, calls, fields, conversions) stays here in
    reading order.
    """
    literal_type = _compute_literal(expr, scope, tables, expr_types, ctx)
    if literal_type is not None:
        return literal_type

    if isinstance(expr, (IsValidExpr, IsStatusExpr)):
        type_expr(expr.expr, scope, tables, expr_types)  # recurse for child
        return _T_BOOLEAN

    if isinstance(expr, PipeResultExpr):
        # TWO of the three tokens have a FIXED type and one does not.
        #
        # `$=` / `$RETURNED` is the populated success slot, whose type is the
        # PRODUCER's — unknowable here, resolved by the analyzer pass where the
        # call site is known. UNKNOWN_TYPE is correct for it.
        #
        # `$!` and `$#` are not like that. I.M.i(c) fixes them: "`$!` reads the
        # failure `STATUS`'s message (a `String`) and `$#` reads its `int32`
        # error code." Neither depends on the producer, so neither needs the
        # call site. Typed UNKNOWN, `$#` would be invisible to every LHS/RHS
        # check — the narrowing check that rejects `i8 x = someInt32` (E2007)
        # would have nothing to compare against, so `i8 errc = $#` would pass.
        if expr.kind == "status":
            return TypeRef("String")
        if expr.kind == "errcode":
            return TypeRef("int32")
        return UNKNOWN_TYPE

    if isinstance(expr, LambdaExpr):
        # LAMBDA pseudo-type. The block-form body's expressions still
        # need typing — recurse for side-table population.
        if expr.is_block and isinstance(expr.body, list):
            _walk_block(expr.body, scope, tables, expr_types)
        elif not expr.is_block:
            type_expr(expr.body, scope, tables, expr_types)
        return TypeRef("LAMBDA")

    if isinstance(expr, ForeignBlockExpr):
        # Opaque C++ block. Type comes from the surrounding declared
        # context (which this pass doesn't propagate).
        return UNKNOWN_TYPE

    if isinstance(expr, VarRef):
        if expr.qualifier is not None:
            # A qualified reference (`Json::Codec`) names a module's class — never a
            # local binding — and is resolved in that module. A
            # qualifier that is no module (`Agg::COUNT`, an enum's case) is
            # resolved where its member access is typed, as before.
            declaration = tables.declaration("classes", expr.name, expr.qualifier)
            if declaration is None:
                return UNKNOWN_TYPE
            _nid = getattr(expr, "nid", None)
            if _nid is not None:
                tables.type_name_varrefs.add(_nid)
            return TypeRef(expr.name, namespace=expr.qualifier)
        t = scope.lookup(expr.name)
        if t is not None:
            if _is_bare_field_read(expr, scope):
                _record_bare_field(expr.name, scope, tables, expr)
            return t
        # Kernel-singleton VarRef pattern: a bare name that refers to a
        # class itself (`Convert.toString(x)`, `Math.sqrt(...)`, `System.log(...)`).
        # The emitter recognises this via `_implementing_classes` lookup
        # in `_maybe_wrap_iface_class_return`; mirror that here so the
        # method-call return-type resolution downstream finds the
        # singleton's methods. Without this, `Convert.toString(x)` types
        # as UNKNOWN, and BinaryExpr `String + UNKNOWN` skips the special
        # `String->__op_plus__` lowering and falls through to E2060.
        if expr.name in tables.classes:
            _nid = getattr(expr, "nid", None)
            if _nid is not None:
                tables.type_name_varrefs.add(_nid)
            return TypeRef(expr.name)
        # A FOREIGN BIND CONSTANT is typed as it is declared;
        # it is still recorded below, where E2051 lets it through as a known name.
        constant = tables.foreign_constants.get(expr.name)
        # A bare identifier that resolves to no in-scope binding and
        # is not a class/singleton. Record it for the undefined-variable check
        # (E2051) in diagnose_expr_types, which filters against the full
        # known-name universe (enum members / CONSTANTs / FOREIGN constants /
        # type params) before reporting. Skip synthetic VarRefs (line 0, built
        # by the compiler) and namespace-qualified names (resolved elsewhere).
        line = getattr(expr, "line", 0)
        if line:  # a qualified reference returned above
            sf = getattr(scope.enclosing_class, "source_file", "") if scope.enclosing_class else ""
            # Carry the NODE, not just its line. A fatal reported with
            # `at=` reads column and end from `span_of`, and a tuple that has already
            # thrown the node away cannot supply either: E2051 rendered as
            # `file:line:0` with no caret under the name it was complaining
            # about. The node is what makes the span possible.
            tables.unresolved_varrefs.append((expr.name, sf or "", line, expr))
        if constant is not None:
            return constant
        return UNKNOWN_TYPE

    if isinstance(expr, SelfRef):
        if scope.enclosing_class is None:
            return UNKNOWN_TYPE
        c = scope.enclosing_class
        # Carry type-params through (so SELF in a parametric class is
        # `Foo<T>` not bare `Foo`).
        params = [TypeRef(p) for p in (c.type_params or [])]
        return TypeRef(c.name, params=params)

    if isinstance(expr, FieldAccess):
        recv_t = type_expr(expr.obj, scope, tables, expr_types)
        member = _enum_member_type(expr, scope, tables)
        if member is not None:
            return member
        via_class = getattr(scope.enclosing_class, "name", None)
        enum_decl = _names_an_enum(recv_t, tables, via_class) if expr.field == "value" else None
        if enum_decl is not None:
            # An enum's backing integer, read through `.value` (I.K.viii(a)): the
            # narrowest signed width holding every case (I.K.viii(b)).
            from compiler.common.primitives import enum_backing

            raw = getattr(enum_decl, "raw_values", None) or {}
            values = [raw[c] for c in enum_decl.cases if c in raw] or range(
                1, len(enum_decl.cases) + 1
            )
            return TypeRef(enum_backing(values) or "int64")
        return _resolve_field_type(recv_t, expr.field, tables, via_class=via_class)

    if isinstance(expr, MethodCallExpr):
        # `SUPER->method(args)` — the receiver is the SUPER pseudo-var (VarRef
        # "__super__"), which resolves to no value. Type the call against the
        # enclosing class's DIRECT parent (walking the parent's own EXTENDS chain),
        # so build_ir gets a concrete return type and the receiver-existence pass
        # (E6065) can reject a non-existent parent method. The `__super__` node
        # itself is left untyped so var-centric passes keep skipping it.
        # `isinstance`, not `type(x).__name__ == "VarRef"`: the string form
        # cannot narrow for mypy, so `expr.obj.name` read as an attribute on
        # `object`. VarRef is already imported here.
        if isinstance(expr.obj, VarRef) and expr.obj.name == "__super__":
            for a in expr.args or []:
                type_expr(a, scope, tables, expr_types)
            enclosing = getattr(scope, "enclosing_class", None)
            parent = class_parent_ref(enclosing) if enclosing is not None else None
            if parent is not None:
                # The parent with its qualifier apart and its arguments as written
                # (never a joined name in a TypeRef).
                return _resolve_method_return_type(
                    TypeRef(
                        parent.name, namespace=parent.namespace, params=list(parent.params or [])
                    ),
                    expr.method,
                    tables,
                    call_type_args=expr.type_args,
                )
            return UNKNOWN_TYPE
        # Recurse into args and receiver for side-table population.
        recv_t = type_expr(expr.obj, scope, tables, expr_types)
        # A FOREIGN call is typed as the caller receives it from its bind.
        if (
            isinstance(expr.obj, VarRef)
            and expr.obj.name == "FOREIGN"
            and expr.obj.qualifier is None
        ):
            bound = _foreign_call_type(expr, scope, tables, expr_types)
            if bound is not None:
                return bound
        # §D: a LAMBDA-param INVOKE — `func(x)` where `func` is a LAMBDA
        # param of the enclosing method — resolves to no class method; type it to
        # the lambda's return, inferred from how the enclosing method uses the
        # result (the same context inference that drives signature inference).
        _encl = scope.enclosing_method
        if (
            type(expr.obj).__name__ == "SelfRef"
            and _encl is not None
            and expr.method in _lambda_param_names(_encl)
        ):
            for a in expr.args or []:
                type_expr(a, scope, tables, expr_types)
            rt = _infer_invoke_return_context(_encl, expr, scope, tables, expr_types)
            return rt if rt is not None else UNKNOWN_TYPE
        # §D: a LambdaExpr arg landing on a `LAMBDA` param is typed with
        # its parameters BOUND to the inferred signature — otherwise the body's
        # param refs (`x` in `LAMBDA x: x + 1`) are unresolved and build_ir fails.
        recv_t0 = type_by_nid(expr_types, expr.obj, UNKNOWN_TYPE)
        target = _lookup_method_decl(recv_t0, expr.method, tables)
        tparams = (getattr(target, "params", []) or []) if target is not None else []
        _cands = _method_candidates(recv_t0, expr.method, tables)
        _nargs = len(expr.args or [])
        for i, a in enumerate(expr.args or []):
            tp = tparams[i] if i < len(tparams) else None
            if (
                type(a).__name__ == "LambdaExpr"
                and tp is not None
                and getattr(getattr(tp, "type", None), "name", None) == "LAMBDA"
            ):
                _type_lambda_arg(a, target, tp.name, scope, tables, expr_types, recv_t=recv_t0)
            else:
                # AN ARGUMENT IS A SLOT TOO. Every other slot passes its declared
                # type as `ctx` so a literal can adopt it; without it here,
                # `HexCodec.toHex(0xAB)` types as uint8 rather than `binary`,
                # name-matching fails, and overload resolution GUESSES
                # `candidates[0]` — recording toHex(ByteBuffer) for a binary
                # argument.
                type_expr(a, scope, tables, expr_types, ctx=_arg_slot_ctx(_cands, i, _nargs, a))
        recv_t = type_by_nid(expr_types, expr.obj, UNKNOWN_TYPE)
        rt = _resolve_method_return_type(recv_t, expr.method, tables, call_type_args=expr.type_args)
        if rt is UNKNOWN_TYPE:
            via = _resolve_via_constraint(recv_t, expr.method, scope, tables, expr.type_args)
            type_params = {
                *(getattr(scope.enclosing_class, "type_params", None) or ()),
                *(getattr(scope.enclosing_method, "type_params", None) or ()),
            }
            if (
                expr.method == "clone"
                and not expr.args
                and getattr(recv_t, "name", None) in type_params
                and not recv_t.is_array
            ):
                # `clone()` returns its receiver's own type, a type parameter's too:
                # the copy of a T is a T, not the lens
                # Cloneable declares. Whether `clone` exists on T is the call rule's.
                # An OWNED T, whatever the receiver's shape: `v->clone()` on a
                # `REFERENCE T` is a fresh copy, never the borrow (#751, which read it
                # as a move out of a reference, E6040, and as a returned borrow).
                via = dataclasses.replace(recv_t, is_reference=False, is_mutable_reference=False)
            rt = via or rt
        return rt

    if isinstance(expr, OpaqueReceiver):
        # `opaque[T]` in expression position. Sentinel TypeRef carries T
        # in params[0] so `_resolve_method_return_type` can dispatch
        # `wrap` (-> opaque) and `unwrap` (-> T?) on it.
        return TypeRef("__opaque_dispatch__", params=[expr.type_arg])

    if isinstance(expr, CreateExpr):
        # `CREATE Foo[args](ctorArgs)` → TypeRef("Foo", params=type_args).
        # `CREATE(args)` (was_shortcut) — class_name is filled in by the
        # parser when the LHS type is known; otherwise unknown.
        # The args are typed BEFORE the shortcut early-return below: a value
        # array's capacity `T[] xs = CREATE(n)` has no class_name, and its `n`
        # must still be stamped.
        for a in expr.args or []:
            type_expr(a, scope, tables, expr_types)
        if not expr.class_name:
            return UNKNOWN_TYPE
        # Strip namespace prefix when present in the declared name.
        cname = expr.class_name
        ns = expr.class_namespace
        return TypeRef(cname, namespace=ns, params=list(expr.type_args or []))

    if isinstance(expr, IndexExpr):
        recv_t = type_expr(expr.obj, scope, tables, expr_types)
        type_expr(expr.index, scope, tables, expr_types)
        return _resolve_index_type(recv_t, tables)

    if isinstance(expr, MultiIndexExpr):
        # N-D subscript `a[i, j]`. E5025 (object-cell relocation) needs the
        # receiver's type to decide; without it the check silently no-ops and
        # `a[i,j] = a[k,l]` reaches clang as a deleted copy-assign.
        #
        # The CELL type is the array's element type and is independent of the
        # coordinates, so: type the receiver (recording it for the diagnostics that
        # ask), type each coordinate, and hand back the element.
        recv_t = type_expr(expr.obj, scope, tables, expr_types)
        for ix in getattr(expr, "indices", None) or []:
            type_expr(ix, scope, tables, expr_types)
        if recv_t is not None and getattr(recv_t, "is_ndarray", False):
            return TypeRef(recv_t.name, namespace=recv_t.namespace)
        return UNKNOWN_TYPE

    if isinstance(expr, BinaryExpr):
        # The context flows through ARITHMETIC only. A comparison yields boolean
        # and its operands answer to each other, not to the slot; a bitwise
        # operator derives its own width from the operand algebra
        # (`_bitwise_type`) and a context would override the mask that is the
        # whole point of writing it.
        _sub = ctx if expr.op in _ARITH_OPS else None
        lt = type_expr(expr.left, scope, tables, expr_types, _sub)
        rt = type_expr(expr.right, scope, tables, expr_types, _sub)
        if expr.op == "^":
            return _widen_to_ctx(_power_type(lt, rt, expr.right), ctx)
        # A literal beside a typed operand adopts that operand's type
        # (I.F.ii(b.i)), and the keyword-bitwise operators take that rule as far
        # as their own width algebra (`_bitwise_type`) allows:
        #   BOR / BXOR  always. The result is the WIDER operand, so a literal
        #               that fits its partner changes nothing but its own type:
        #               in `m BOR 1` with `int32 m` the `1` is an `int32`, and
        #               the operation is `int32`. Left at its `int64` default it
        #               would make every `BOR`/`BXOR` beside a narrower operand an
        #               `int64` operation, reaching its slot through a coerce
        #               that narrowed.
        #   BAND        only when the literal's own type is WIDER than its
        #               partner's. The result is the NARROWER operand, and a hex
        #               mask is typed by its written width (`0xFF` is an octet),
        #               so adopting `uint32` would widen `v BAND 0xFF` back and
        #               lose the narrowing the mask exists to state. A decimal
        #               `255` beside an `int32` is the other case: its `int64`
        #               default is wider, and adopting gives `x BAND 255` one
        #               type on both sides.
        #   shifts      never. The right side is a COUNT, not a value in the left
        #               side's domain, and a literal on the left (`1 LSHIFT n`)
        #               must not take the type of the count beside it.
        if expr.op not in _SHIFT_OPS and (
            expr.op != "BAND" or _band_literal_is_wider(expr, lt, rt)
        ):
            _lt0, _rt0 = lt, rt
            lt, rt = _literal_adopts(expr.left, lt, expr.right, rt)
            # An adopted literal is RECORDED, not just used. `_literal_adopts`
            # returns the adjusted pair for this operator's own typing; without a
            # write-back the literal's cached type stays the default, build_ir
            # stamps that onto the IR node, and the emitter — which picks the C++
            # char-literal prefix and the `binary` cast from it — writes what the
            # analyzer never decided. Analyzer and emitter agree only by both
            # reading `expr_types`. This holds for char, integer and float literals
            # and a literal under a unary sign — build_ir does not type a literal by
            # itself, so the analyzer's answer must be the whole answer.
            for _e, _t0, _t in ((expr.left, _lt0, lt), (expr.right, _rt0, rt)):
                if getattr(_t, "name", None) == getattr(_t0, "name", None):
                    continue
                if isinstance(_e, (CharLit, *INTEGER_LITERALS, FloatLit)):
                    expr_types[_e.nid] = _t
                elif isinstance(_e, UnaryExpr) and isinstance(
                    _e.expr, (*INTEGER_LITERALS, FloatLit)
                ):
                    signed_literal = _e.expr  # `-5`: the sign and the literal agree
                    expr_types[_e.nid] = _t
                    expr_types[signed_literal.nid] = _t
        _cls_result = _class_operator_result(expr.op, lt, rt, tables)
        if _cls_result is not None:
            return _cls_result
        _nat = _binop_type(expr.op, lt, rt)
        return _widen_to_ctx(_nat, ctx) if expr.op in _ARITH_OPS else _nat

    if isinstance(expr, UnaryExpr):
        if expr.op in ("-", "+") and isinstance(expr.expr, (*INTEGER_LITERALS, FloatLit)):
            # `-128` is a minus over IntLit(128). The slot reaches the literal
            # through the sign, and the fit is tested on the value the developer
            # wrote: 128 does not fit int8, -128 does. Stamped on the literal
            # (build_ir transports it) and returned as the sign's own type.
            signed_literal_type = _literal_ctx_type(expr.expr, ctx, negated=(expr.op == "-"))
            expr_types[expr.expr.nid] = signed_literal_type
            return signed_literal_type
        et = type_expr(expr.expr, scope, tables, expr_types)
        return _unop_type(expr.op, et)

    if isinstance(expr, ConvertExpr):
        # `value AS T` / `value INTO T` — type the source value (records its
        # sub-expression), then the conversion result is its target type. For
        # a fallible conversion the target is the success-slot type, surfaced
        # by the IF/WHILE pipe-context machinery (`$RETURNED` types to T).
        type_expr(expr.value, scope, tables, expr_types)
        # A LITERAL source re-types to its smallest fit before the conversion is
        # resolved. `200 INTO char32` must find an operator, and the registry is
        # keyed on the (source, target) PAIR — with a decimal literal defaulting
        # to int64 the pair becomes `int64 -> char32`, which is a NARROWING and so
        # is only ever declared as `AS`. The developer wrote `INTO` and was told
        # to use `AS` (E2087) for a conversion that loses nothing, because the
        # compiler had invented a 64-bit width for a value of 200.
        #
        # Re-typing here rather than admitting it in the diagnostic is deliberate:
        # `x INTO T` ALWAYS lowers to a `<ns>::<fn>(value)` operator call — the
        # emitter has no intrinsic widening path — so analyzer and emitter must
        # agree on WHICH operator, and they agree by both reading `expr_types`.
        # `0x41 INTO char32` works for exactly this reason: a hex literal is
        # smallest-fit, so the pair is `uint8 -> char32`, which is registered.
        # This gives decimal literals the same footing.
        # PRIMITIVE targets only. `42 INTO String` must keep the default width:
        # the number->text operators are declared from int32/int64/int128 and the
        # uint32-and-wider forms, NOT from uint8, so re-typing 42 to uint8 turns a
        # working conversion into E2086. The width-invention problem this fixes is
        # a NUMERIC one; text, classes and STATUS have no width to get wrong.
        _lit = getattr(expr, "value", None)
        _tgt_prim = primitives.get(
            primitives.canonical(getattr(expr.target, "name", "") or "")
            or (getattr(expr.target, "name", "") or "")
        )
        if (
            _tgt_prim is not None
            and isinstance(_lit, IntLit)  # bare IntLit: written in DECIMAL
            and _lit.value >= 0
        ):
            _fit = TypeRef(primitives.smallest_unsigned_for(max(_lit.value.bit_length(), 1)))
            expr_types[_lit.nid] = _fit
        return expr.target

    if isinstance(expr, DuplicateExpr):
        # `DUPLICATE x` — a deep copy preserves the operand's type (T -> T),
        # but NOT its borrow: what DUPLICATE yields is a fresh OWNED value, so
        # `REFERENCE`/`MUTABLE REFERENCE` is peeled. Carrying the flag
        # made `ci := DUPLICATE ri` read as a move from a reference (E6040) —
        # and it must not, because DUPLICATE is exactly the explicit copy that
        # E6040 tells the developer to write. build_ir's `_lower_DuplicateExpr`
        # already peels the reference; the two now agree.
        t = type_expr(expr.value, scope, tables, expr_types)
        if t is not None and (t.is_reference or t.is_mutable_reference):
            import dataclasses as _dc

            return _dc.replace(t, is_reference=False, is_mutable_reference=False)
        return t

    if isinstance(expr, LayoutOfExpr):
        # `SIZE OF T` / `ALIGNMENT OF T`: a C-ABI size, for the C array floor.
        return TypeRef("C.size_t")

    if isinstance(expr, ArrayCellExpr):
        # A slot of a native array's store, as the array's element type (the
        # enclosing class's one type argument; its parameter in the generic body).
        type_expr(expr.store, scope, tables, expr_types)
        type_expr(expr.index, scope, tables, expr_types)
        elem = getattr(scope.enclosing_method, "member_elem", None) or array_cell_element(
            scope.enclosing_class
        )
        if expr.op == "set":
            if expr.value is not None:
                type_expr(expr.value, scope, tables, expr_types, ctx=elem)
            return TypeRef("void")
        if expr.op == "get" and elem is not None and not primitives.is_primitive(elem.name):
            import dataclasses as _dc

            return _dc.replace(
                elem, is_reference=True
            )  # a borrow of the slot; a primitive reads by value
        return elem if elem is not None else UNKNOWN_TYPE

    if isinstance(expr, IdentityExpr):
        # `IDENTITY(subject)` — the compile-time reflection intrinsic always
        # yields the kernel `STRUCT Identity`, whatever the subject is. Resolve
        # the subject here (this is the only phase with both lexical `scope` and
        # `SymbolTables`), compute the ten Identity fields, and record them in the
        # identity_facts side-table for build_ir to synthesize into literals.
        from compiler.common import identity_facts as _idf

        if expr.subject_expr is not None and _identity_method_subject(
            expr.subject_expr, scope, tables
        ):
            # A METHOD is not a subject: IDENTITY always yields an Identity, and a
            # method is reached through `IDENTITY(T).methods`.
            # E2141, fired by identity_diagnostics like any other bad subject.
            tables.identity_bad_subjects.append(
                (
                    getattr(expr.subject_expr, "field", "") or "",
                    getattr(expr, "source_file", "") or "",
                    getattr(expr, "line", 0) or 0,
                )
            )
            concrete = UNKNOWN_TYPE
            modifier = ""
        elif expr.subject_expr is not None:
            # A value / data-field path (`person.spouse`) — type it (records it
            # in the side-table and surfaces an undefined var / bad field).
            st = type_expr(expr.subject_expr, scope, tables, expr_types)
            concrete = st if st is not None else UNKNOWN_TYPE
            modifier = _idf.modifier_of(concrete)
            if st is not None and getattr(st, "name", "?") != "?":
                tables.identity_good_subjects.add(expr.nid)  # a typed value path
        else:
            name = expr.subject_name or ""
            namespace = expr.subject_namespace  # a module qualifier, stored apart
            # A qualified subject names a module's type, never a local value.
            v = scope.lookup(name) if namespace is None else None
            if v is not None:
                # A value variable — its declared type carries the modifier flags.
                concrete = v
                modifier = _idf.modifier_of(v)
                tables.identity_good_subjects.add(expr.nid)  # a value in scope
            else:
                # A type / type-parameter subject — no binding, blank modifier.
                concrete = TypeRef(name, params=list(expr.type_args or []), namespace=namespace)
                modifier = ""
                # Validity: a bare subject must name a value (handled above), a
                # known type, or a type parameter. Anything else is an undefined
                # name (a typo) — record it for identity_diagnostics to fire E2141,
                # so the intrinsic never fabricates a bogus Identity. (Class-level
                # type params are accepted via `parametric`; method-level type-param
                # subjects — the deferred IDENTITY(T)-in-generic case — will need
                # the method's type_params folded in when that lands.)
                is_type_param = any(name in ps for ps in (tables.parametric or {}).values())
                if _names_a_type(name, tables, namespace) or is_type_param:
                    tables.identity_good_subjects.add(expr.nid)  # a type or type parameter
                else:
                    tables.identity_bad_subjects.append(
                        (
                            expr.qualified_subject_name or name,
                            getattr(expr, "source_file", "") or "",
                            getattr(expr, "line", 0) or 0,
                        )
                    )
        facts = _idf.compute_fields(concrete, concrete, modifier, tables)
        # Q20: a value held through an object-class lens reports its own class.
        # An array of objects reads "Class" too, but an array carries no tag.
        is_array = isinstance(concrete, TypeRef) and bool(
            concrete.is_array or concrete.fixed_dims or concrete.is_ndarray
        )
        is_value = expr.subject_expr is not None or (
            expr.subject_namespace is None and scope.lookup(expr.subject_name or "") is not None
        )
        if is_value and facts.kind in _idf.RUNTIME_LENS_KINDS and not is_array:
            facts.runtime_lens = True
        _idf.record(expr.nid, facts)
        return TypeRef("Identity")

    return UNKNOWN_TYPE


# ── Type-inference helpers ────────────────────────────────────────────────


def _foreign_call_type(expr, scope: Scope, tables: SymbolTables, expr_types) -> "TypeRef | None":
    """Does:    types a `FOREIGN::name(args)` call as the caller receives it from its bind.
    When:    _compute_type, for a MethodCallExpr whose receiver is the unqualified
             `FOREIGN` name, before the ordinary method-call paths.
    Expects: expr: the MethodCallExpr. scope, tables, expr_types: as for type_expr.
    Returns: TypeRef("void") for a bind with no return. Otherwise a copy of the returned
             type (every adjective it carries, such as `UNSAFE.HANDLE`, survives) with
             the bind's REFERENCE / MUTABLE REFERENCE mode stamped on it. A generic
             bind's type parameter in the return is the call's own type argument at that
             position (`ev_ndarr_at[T](...)` returns the caller's T). A `C.*` the bind
             itself returns by value becomes the fixed-width Envzn integer the boundary
             converts it to (I.D.x, `primitives.C_ABI_ENVZN_TYPE`); a type argument or a
             referent keeps its type.
    Mutates: expr_types, by typing each argument (only once a usable bind is found).
    Fails:   returns None (leaving the call to the paths below) when no bind has this
             name, the bind has several returns, or the call gives no type argument at
             the returned parameter's position.
    Errors:  none of its own; an exception from typing an argument propagates.

    The copy takes a fresh nid (TypeRef's nid is not an init field), so nothing keyed by
    node id aliases the declaration's TypeRef.
    """
    from compiler.common.primitives import C_ABI_ENVZN_TYPE

    bind = tables.foreign_binds.get(expr.method)
    if bind is None or getattr(bind, "extra_returns", None):
        return None
    for argument in expr.args or []:
        type_expr(argument, scope, tables, expr_types)
    returned = getattr(bind, "return_type", None)
    if returned is None:
        return TypeRef("void")
    # The mode is on the declaration (a bind rebuilt from a dependency's EvIR)
    # or on the return TypeRef (as parsed); either says it.
    reference = bool(getattr(bind, "returns_is_reference", False) or returned.is_reference)
    mutable = bool(
        getattr(bind, "returns_is_mutable_reference", False) or returned.is_mutable_reference
    )
    parameters = [
        p if isinstance(p, str) else getattr(p, "name", "")
        for p in (getattr(bind, "type_params", None) or [])
    ]
    source = returned
    if returned.name in parameters:
        arguments = list(getattr(expr, "type_args", None) or [])
        position = parameters.index(returned.name)
        if position >= len(arguments):
            return None
        source = arguments[position]
    # The boundary converts a C.* the BIND itself returns by value. A type argument
    # that is a C.* (`T := C.size_t` in a native array of them) is the element moving
    # within Envzn storage, and a REFERENCE points at a C-width cell: neither converts.
    converts = source is returned and not (reference or mutable)
    # A copy of the source whole, so every adjective it carries (`UNSAFE.HANDLE`)
    # survives; only the mode changes, and the name where the boundary converts. The
    # copy takes a fresh nid (TypeRef's nid is not an init field), so nothing keyed
    # by node id aliases the declaration's TypeRef.
    import dataclasses

    changes: dict = dict(is_reference=reference, is_mutable_reference=mutable)
    if converts and source.name in C_ABI_ENVZN_TYPE:
        changes.update(name=C_ABI_ENVZN_TYPE[source.name], namespace=None)
    return dataclasses.replace(source, **changes)


def _names_an_enum(recv_t, tables: SymbolTables, via_class: "str | None"):
    """Does:    finds the enum declaration `recv_t` is the type of (not an array of one).
    When:    _compute_type, typing a `.value` field read, to see whether the receiver is
             an enum whose backing integer is being read.
    Expects: recv_t: the receiver's TypeRef, or None. tables: the SymbolTables.
             via_class: the enclosing class's name, or None.
    Returns: the enum declaration: a qualified one through its module, otherwise one
             nested in the enclosing class, then a module or kernel enum.
    Mutates: nothing.
    Fails:   returns None for None, UNKNOWN_TYPE, a nameless type, any array form, or a
             type that names no enum.
    Errors:  never.
    """
    if recv_t is None or recv_t is UNKNOWN_TYPE or not getattr(recv_t, "name", None):
        return None
    if recv_t.is_array or recv_t.fixed_dims or getattr(recv_t, "is_ndarray", False):
        return None
    namespace = getattr(recv_t, "namespace", None)
    if namespace:
        return tables.declaration("enums", recv_t.name, namespace)
    return (tables.class_nested_enums.get(via_class or "", {}) or {}).get(
        recv_t.name
    ) or tables.enums.get(recv_t.name)


def _enum_member_type(expr, scope: Scope, tables: SymbolTables) -> "TypeRef | None":
    """Does:    types `Enum.CASE`, an enum's member, as the enum itself.
    When:    _compute_type, first thing for every FieldAccess once its receiver is typed.
    Expects: expr: a FieldAccess. scope: the lexical Scope. tables: the SymbolTables.
    Returns: TypeRef of the enum's name, carrying the receiver's module qualifier.
    Mutates: nothing.
    Fails:   returns None when the receiver is not a bare or qualified VarRef, the name is
             bound in scope, no enum of that name is found (qualified, nested in the
             enclosing class, or module-level), or the enum declares no such case.
    Errors:  never.

    The receiver is the enum's NAME, a type and not a value: the typer leaves it untyped
    (E2051's known-name filter accepts it), and every rule reading the receiver keeps
    treating it as one it cannot judge. The member is a value, and it is the enum's: the
    fact a declaration `State s = State.BEGIN` needs, which went unrecorded for every
    enum, top-level or nested in the enclosing class.
    """
    obj = expr.obj
    if not isinstance(obj, VarRef) or scope.lookup(obj.name) is not None:
        return None
    if obj.qualifier is not None:
        declaration = tables.declaration("enums", obj.name, obj.qualifier)
    else:
        enclosing = getattr(scope.enclosing_class, "name", None)
        declaration = (tables.class_nested_enums.get(enclosing or "", {}) or {}).get(
            obj.name
        ) or tables.enums.get(obj.name)
    if declaration is None or expr.field not in (getattr(declaration, "cases", None) or ()):
        return None
    return TypeRef(obj.name, namespace=obj.qualifier)


def _resolve_field_type(
    recv_t: TypeRef, field_name: str, tables: SymbolTables, via_class: "str | None" = None
) -> TypeRef:
    """Does:    resolves the type of field `field_name` read on a receiver of type `recv_t`.
    When:    _compute_type, for a FieldAccess that is not an enum member or `.value`;
             _record_chained_target, walking each field of a chained assignment target.
    Expects: recv_t: the receiver's TypeRef. field_name: the field read. tables: the
             SymbolTables. via_class: the ENCLOSING class's name, or None.
    Returns: int64 for `.length`/`.capacity` on any built-in array spelling (`T[]`,
             `T[N]`, `T[N+]`) and for an N-D array's `.rank`/`.count`; `char8[]` for a
             STATUS `.message` and int32 for its `.kind`. A value-class-backed primitive
             reads its backing class's fields. A class or interface field is searched
             on the class, then up every EXTENDS ancestor, with the type parameters
             substituted per hop. With no class or interface of that name: a struct
             (file-level, then nested in `via_class`), a UNION arm, or a
             `FOREIGN_TYPE BIND` field.
    Mutates: nothing.
    Fails:   returns UNKNOWN_TYPE for an unknown or nameless receiver, an undeclared
             field, or a primitive (no fields); an EXTENDS cycle ends the walk.
    Errors:  never.

    `via_class` lets a class-nested `PRIVATE STRUCT` (kept in
    `tables.class_nested_structs`, never hoisted into `tables.structs`) resolve its fields
    too: without it `info.firstOctet` on a nested struct types `?`, and
    `info.firstOctet INTO char32` is refused as E2086 (no conversion for `? -> char32`)
    while the same read hoisted into a local converts fine.
    """
    if recv_t is UNKNOWN_TYPE or not recv_t.name:
        return UNKNOWN_TYPE
    # Built-in `.length` on a BUILTIN array (T[] / T[N] / SSO) — value type is
    # int32. The array type genuinely carries its length as data (`_ValueArray`'s
    # `length_` field), so `.length` is a real builtin-array field read, not a
    # phantom. The text CLASSES (String/ByteBuffer/DynamicString/DynamicByteBuffer)
    # expose length/size as METHODS — `->length()` / `->size()` — and per I.C.c.i
    # have NO `.length`/`.size` data field: a `.length` read on them resolves to
    # UNKNOWN here and is rejected by the field-existence check (no phantom
    # computed fields). The former String/DynamicString special-case was the
    # "sugar" that let field-syntax dispatch to a method; removed.
    # A value array's element COUNT is int64, matching the substrate and
    # matching N-D's `.count` just below.
    #
    # AND IT MUST TEST ALL THREE SPELLINGS. Only the dynamic `T[]` sets
    # `is_array`; `T[N]` and `T[N+]` set `fixed_dims` and leave it FALSE. Testing
    # `is_array` alone typed `.length` on a `T[N+]` as nothing at all — which is
    # why `DynamicString.length()` looked unaffected by this change while
    # `String.length()` narrowed. Since SSO was removed (item 2) `T[N+]` IS `T[]`
    # at the storage level, so the two must answer identically here too.
    if field_name in ("length", "capacity") and (
        recv_t.is_array or getattr(recv_t, "fixed_dims", None)
    ):
        return _T_INT64
    # Dense N-D array shape-inquiry fields: `.rank` and `.count`, both
    # int64 — the whole N-D extent family is int64 (the substrate's `dim()`
    # returns int64 too).
    if getattr(recv_t, "is_ndarray", False):
        if field_name == "rank":
            return _T_INT64
        if field_name == "count":
            return TypeRef("int64")
    # STATUS fields: `.kind` (enum-shaped) and `.message`.
    # `.message` is `char8[]` (UTF-8 byte
    # transport, matching `_EvStatus::message`'s `_ValueArray<char8_t>`
    # C++ shape). Callers that want a String must decode explicitly via
    # `Convert->toString(bytes, Encoding.UTF8)` or use `$!` which
    # bridges the bytes through `_string_from_utf8` to a fresh String.
    if recv_t.name == "STATUS":
        if field_name == "message":
            return TypeRef("char8", is_array=True)
        if field_name == "kind":
            return _T_INT32  # MVP: enum-as-int
    # A value-class-backed primitive (number -> Number) exposes the backing
    # class's fields; resolve through it.
    if recv_t.name and primitives.is_value_class_backed(recv_t.name):
        _backing = primitives.lower(recv_t.name)
        if _backing:
            recv_t = TypeRef(_backing)
    # Regular class / interface field lookup.
    # A field lookup resolves against a CLASS or an INTERFACE, so the binding
    # is the union — mypy pinned it to `ClassDecl | None` from the first
    # assignment and rejected the second. Every use below is `getattr`, so
    # nothing is lost by naming both.
    decl: ClassDecl | InterfaceDecl | None = tables.lookup_class(recv_t.name)
    if decl is None:
        decl = tables.lookup_interface(recv_t.name)
    if decl is None:
        # Could be a struct — a file-level one, or one nested in the enclosing
        # class (`receiver_diagnostics._struct_or_class_decl` walks the same
        # two tables in the same order).
        struct = tables.structs.get(recv_t.name)
        if struct is None and via_class:
            nested = getattr(tables, "class_nested_structs", None) or {}
            struct = (nested.get(via_class) or {}).get(recv_t.name)
        if struct is not None:
            for f in struct.fields or []:
                if f.name == field_name:
                    return _substitute_type_params(f.type, recv_t, [])
        # Or a UNION (kernel-internal storage) — its arms are typed fields, so a
        # `recv.union_field.arm` read (e.g. Number's `.store.i`) resolves here.
        union = tables.unions.get(recv_t.name)
        if union is not None:
            for f in union.fields or []:
                if f.name == field_name:
                    return _substitute_type_params(f.type, recv_t, [])
        # A `FOREIGN_TYPE BIND (struct X) Name { fields }`
        # typed handle. The Envzn field name IS the bound C member; its declared
        # type comes straight off the bind's field-list. Without this the read
        # types UNKNOWN and build_ir's total-type contract trips (E9039). A field
        # may itself be a foreign type (`AddrInfo.ai_addr: SockAddr`) — returning
        # the declared TypeRef resolves the next read through this same path.
        foreign = tables.foreign_types.get(recv_t.name)
        if foreign is not None:
            ft = foreign.get(field_name)
            if ft is not None:
                return ft
        return UNKNOWN_TYPE
    # OWN FIELDS, THEN EVERY EXTENDS ANCESTOR.
    #
    # This walk used to stop at `decl.fields`, so an INHERITED field resolved to
    # UNKNOWN_TYPE — `.length` inside `OrderedArray[T] EXTENDS Array[T]` typed as
    # `?` even though `Array` declares `PROTECTED int64 length`.
    #
    # It stayed latent for a long time because most inherited-field reads never
    # CONSULT the type: `FOR i = 0 UNTIL .length` and `.length = .length + 1`
    # lower to `this->length` whatever the analyzer thinks, so an unresolved type
    # costs nothing. It only bites where something actually reads it — a
    # conversion. `.length INTO String` could not find a `? -> String` operator,
    # build_ir stamped an empty conversion, and the developer met the defect as
    # clang's `expected unqualified-id` on `::(this->length)`.
    #
    # SUBSTITUTION IS PER HOP, not once at the bottom. `Child[T] EXTENDS
    # Parent[T]` re-binds the parent's parameters through the child's, and a
    # field declared `T` on the parent must come back as whatever the RECEIVER
    # bound at the child. So each hop rewrites the parent's argument list in the
    # current level's terms before descending.
    _cur_decl: "ClassDecl | InterfaceDecl | None" = decl
    _cur_recv = recv_t
    _seen: set = set()
    while _cur_decl is not None:
        _nm = getattr(_cur_decl, "name", None)
        if _nm in _seen:  # cycle guard — a malformed EXTENDS loop is
            break  # someone else's diagnostic, not ours to hang on
        _seen.add(_nm)
        _tp = list(getattr(_cur_decl, "type_params", None) or [])
        for f in getattr(_cur_decl, "fields", None) or []:
            if f.name == field_name:
                return _substitute_type_params(f.type, _cur_recv, _tp)
        # Hop to the EXTENDS parent of a CLASS. An interface declares no fields,
        # so there is nothing to inherit down that branch and the walk ends.
        _ref = class_parent_ref(_cur_decl) if isinstance(_cur_decl, ClassDecl) else None
        if _ref is None:
            break
        # The parent's ref keeps its name and its arguments apart; the arguments
        # are rebound in the child's terms (an instance is its own declaration).
        _parent_t = _edge_type_in_child_terms(_ref, _cur_recv, _tp)
        _nxt = tables.lookup_class(_parent_t.name)
        if _nxt is None:
            break
        _cur_recv = _parent_t
        _cur_decl = _nxt
    return UNKNOWN_TYPE


def _receiver_mutability_is_const(recv_t: TypeRef) -> bool:
    """Does:    the unified mutability predicate: tells whether a receiver is
             CONST, which it is iff it is a `REFERENCE T` borrow.
    When:    _stamp_mirror_kind, choosing a mirror accessor's result kind.
    Expects: recv_t: the receiver's TypeRef.
    Returns: the receiver's `is_reference` flag (False when absent). A `MUTABLE
             REFERENCE`, a value parameter (shallow-const handle, mutable pointee,
             constitution I.I.b) and an owned value are all MUTABLE.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Only the ref flag is consulted, not SELF/MODIFY or the value-param vs owned
    distinction: that is all the mirror form-selection and the loosening check need.
    """
    return getattr(recv_t, "is_reference", False)


def _stamp_mirror_kind(result: TypeRef, m, recv_t: TypeRef) -> TypeRef:
    """Does:    stamps the borrow kind on a mirror accessor's result: the declared MUTABLE
             REFERENCE is the ceiling, the receiver's mutability the floor, and the
             result is the lesser of the two.
    When:    _resolve_method_return_type, on the substituted return type of the method
             it resolved.
    Expects: result: the substituted return type. m: the method declaration. recv_t:
             the receiver's TypeRef.
    Returns: `result` unchanged unless `m` is a non-MODIFY method declaring a MUTABLE
             REFERENCE return; then a copy marked REFERENCE for a const receiver (the
             tightening that makes `MUTABLE REFERENCE r =@ constReceiver->mirror()` a
             loosening error), or MUTABLE REFERENCE for a mutable one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `_substitute_type_params` drops the ref flags of a type it rebuilds, which is why the
    kind is stamped explicitly here.
    """
    if not (
        getattr(m, "returns_is_mutable_reference", False) and not getattr(m, "is_modify", False)
    ):
        return result
    import dataclasses as _dc

    if _receiver_mutability_is_const(recv_t):
        return _dc.replace(result, is_reference=True, is_mutable_reference=False)
    return _dc.replace(result, is_reference=False, is_mutable_reference=True)


def _generic_type_params(scope) -> frozenset:
    """Does:    collects the type parameters a generic body may name: the enclosing class's
             and the enclosing method's.
    When:    _walk_stmt, deciding whether a `WHEN T IMPLEMENTS I` sits in a generic body.
    Expects: scope: the lexical Scope.
    Returns: the parameter names as a frozenset; empty in an instance, whose parameters
             are bound.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    names: set = set()
    for owner in (
        getattr(scope, "enclosing_class", None),
        getattr(scope, "enclosing_method", None),
    ):
        for tp in getattr(owner, "type_params", None) or ():
            names.add(tp if isinstance(tp, str) else getattr(tp, "name", ""))
    names.discard("")
    return frozenset(names)


def _resolve_via_constraint(
    recv_t: TypeRef, method_name: str, scope, tables: SymbolTables, call_type_args=None
):
    """Does:    types a method call on a TYPE-PARAMETER receiver through the TEMPLATE
             constraint that declares what `T` is.
    When:    _compute_type, for a MethodCallExpr whose ordinary resolution gave
             UNKNOWN_TYPE.
    Expects: recv_t: the receiver's TypeRef. method_name: the method called. scope: the
             lexical Scope (its `narrowed` map and enclosing class/method). tables: the
             SymbolTables. call_type_args: explicit call-site type arguments, or None.
    Returns: inside a `WHEN T IMPLEMENTS I` arm, the method's return type on I when I
             declares it. Otherwise the return type found in every alternative of the
             constraint (each alternative's first class or interface atom that declares
             the method), when all alternatives agree on name and array-ness.
    Mutates: nothing.
    Fails:   returns None when it cannot decide: an unknown, nameless or array receiver,
             no enclosing qualifier lists T, the constraint has no alternatives, an
             alternative does not declare the method, or the alternatives disagree.
    Errors:  never.

    `T` names no class, so the ordinary lookup finds nothing and the call stayed untyped:
    a value-returning call survived only when build_ir could borrow a type from its
    context (`RETURN (v->count())` takes the method's return type), and a VOID statement
    call (`v->bump()`) had none to borrow and died in build_ir as E9039.

    The constraint is an OR of conjunctions. The method is known only when EVERY
    alternative names a class or interface that declares it, with one return type across
    them all. `T IS Bumpable` resolves; `T IS Cloneable, PRIMITIVE` does not (a primitive
    has no `bump`), and stays for a `WHEN T IMPLEMENTS` narrowing to type, as before.
    """
    name = getattr(recv_t, "name", None)
    if (
        not name
        or recv_t is UNKNOWN_TYPE
        or getattr(recv_t, "is_array", False)
        or getattr(recv_t, "is_ndarray", False)
    ):
        return None
    # Inside `WHEN T IMPLEMENTS I`, T is an I: the arm's own narrowing decides first.
    interface = scope.narrowed.get(name)
    if interface is not None:
        r = _resolve_method_return_type(
            interface, method_name, tables, call_type_args=call_type_args
        )
        if r is not UNKNOWN_TYPE:
            return r
    qual = None
    for owner in (
        getattr(scope, "enclosing_method", None),
        getattr(scope, "enclosing_class", None),
    ):
        q = getattr(owner, "qualifier", None)
        if q is not None and name in (getattr(q, "type_params", None) or []):
            qual = q
            break
    if qual is None:
        return None
    from compiler.analyze.template_qualifier_diagnostics import _constraint_for

    tc = _constraint_for(qual, name)
    if tc is None or not getattr(tc, "alternatives", None):
        return None
    found = None
    for conj in tc.alternatives:
        hit = None
        for atom in getattr(conj, "atoms", None) or []:
            aname = getattr(atom, "name", None)
            if not aname or (
                tables.lookup_interface(aname) is None and tables.lookup_class(aname) is None
            ):
                continue
            r = _resolve_method_return_type(
                TypeRef(
                    aname, params=[TypeRef(a) for a in (getattr(atom, "type_args", None) or [])]
                ),
                method_name,
                tables,
                call_type_args=call_type_args,
            )
            if r is not UNKNOWN_TYPE:
                hit = r
                break
        if hit is None:
            return None
        if found is not None and (found.name, found.is_array) != (hit.name, hit.is_array):
            return None
        found = hit
    return found


def _resolve_method_return_type(
    recv_t: TypeRef, method_name: str, tables: SymbolTables, call_type_args=None
) -> TypeRef:
    """Does:    resolves the return type of `method_name` called on a receiver of type
             `recv_t`.
    When:    _compute_type, for every method call and for a `SUPER->method(...)` call
             (against the direct parent); _resolve_via_constraint, per constraint atom;
             and itself, recursively, up the parent chain.
    Expects: recv_t: the receiver's TypeRef. method_name: the method called. tables: the
             SymbolTables. call_type_args: explicit call-site type arguments from
             `recv->method[T](args)` (AST TypeRefs), or None.
    Returns: for the `opaque[T]` dispatch sentinel, `wrap` -> opaque and `unwrap` -> T;
             for an `opaque` value, `loaded` -> boolean and `clone` -> opaque. An N-D
             array answers through _ndarray_method_return, a `T[]` through
             NativeArray.ev's declaration. A value-class-backed primitive reads
             its backing class. On a class or interface (looked up by its `(name,
             module)` key first, then by bare name) the FIRST method of that
             name decides: an AUTO `clone()` with no RETURNS returns the receiver's own
             type; no RETURNS is `void`; otherwise the declared type with the
             class's type parameters, then the method's own (when `call_type_args`
             match their arity), substituted, and the mirror kind stamped. Not declared
             there: each parent in declaration order, rebound in the child's terms.
    Mutates: nothing.
    Fails:   returns UNKNOWN_TYPE for an unknown or nameless receiver, an unknown
             opaque method, an array method NativeArray does not declare, or a method
             no class in the chain declares.
    Errors:  never.

    `call_type_args` bind the resolved method's own type parameters for return-type
    substitution; they are inert for ordinary calls and are not passed up the parent
    chain. A void method resolves to `void`, a KNOWN type, never UNKNOWN: build_ir treats
    an unresolved type as a hard error ("unresolved type for MethodCallExpr"). An
    interface's EXTENDS is a LIST (I.K.ii(a)), so the parents are tried
    one by one rather than wrapped as one name.
    """
    if recv_t is UNKNOWN_TYPE or not recv_t.name:
        return UNKNOWN_TYPE
    # V1 Part G — opaque[T] static dispatch (sentinel set by
    # `_compute_type` for OpaqueReceiver). Two methods only:
    #   wrap(T)         → opaque
    #   unwrap(opaque) → T
    if recv_t.name == "__opaque_dispatch__":
        T = recv_t.params[0] if recv_t.params else UNKNOWN_TYPE
        if method_name == "wrap":
            return TypeRef("opaque")
        if method_name == "unwrap":
            # Symmetrical with wrap: `unwrap(opaque) → T` (plain T —
            # optionals were removed from the language).
            return TypeRef(
                T.name, params=list(T.params or []), namespace=T.namespace, is_array=T.is_array
            )
        return UNKNOWN_TYPE
    # V1 Part G — instance methods on a `opaque` value:
    #   loaded()   → boolean
    #   clone()    → opaque   (a deep copy through the cloner captured at
    #                          wrap time; opaque itself stays move-only)
    if recv_t.name == "opaque" and not recv_t.is_array:
        if method_name == "loaded":
            return _T_BOOLEAN
        if method_name == "clone":
            return TypeRef("opaque")
        return UNKNOWN_TYPE
    # Built-in receivers: String / Array methods. The common shapes are
    # covered here.
    # ORDER IS LOAD-BEARING: the N-D check must come BEFORE the String check.
    # A `String[m,n]` receiver has `name == "String"` with `is_ndarray=True`, so
    # testing String first reads the ARRAY as a scalar String — `a->dim(0)` then
    # resolves to UNKNOWN_TYPE and the construct reaches IR build with no type
    # (E9039). `is_array` was already excluded below for the same reason; object
    # elements made the N-D case reachable, so it needs the same precedence.
    if getattr(recv_t, "is_ndarray", False):
        return _ndarray_method_return(method_name, recv_t)
    if recv_t.is_array:
        # The surface is NativeArray.ev's declaration.
        from compiler.analyze.native_array_surface import native_array_decl, native_array_return

        _na = native_array_decl(tables.classes.values())
        _rt = native_array_return(_na, method_name, recv_t) if _na is not None else None
        return _rt if _rt is not None else UNKNOWN_TYPE
    # A value-class-backed primitive (number -> Number) carries the backing
    # class's methods (kind/equals/arithmetic/isClose); resolve through it.
    if primitives.is_value_class_backed(recv_t.name):
        _backing = primitives.lower(recv_t.name)
        if _backing:
            recv_t = TypeRef(_backing)
    # Resolve the receiver class by its `(name, module)` key when it carries
    # a namespace (`mda::TextColumn`), so a same-named local class does not win the
    # bare lookup and hand back the wrong method's return type. Fall back to the
    # bare name (the common, un-namespaced case).
    _recv_key = (
        (recv_t.name, recv_t.namespace) if getattr(recv_t, "namespace", None) else recv_t.name
    )
    decl = (
        tables.lookup_class(_recv_key)
        or tables.lookup_interface(_recv_key)
        or tables.lookup_class(recv_t.name)
        or tables.lookup_interface(recv_t.name)
    )
    if decl is None:
        return UNKNOWN_TYPE
    type_param_names = list(getattr(decl, "type_params", None) or [])
    methods = getattr(decl, "methods", None) or []
    for m in methods:
        if getattr(m, "name", None) != method_name:
            continue
        rt = getattr(m, "return_type", None)
        if (
            (rt is None or rt.name == "void")
            and getattr(m, "is_auto", False)
            and method_name == "clone"
        ):
            # An AUTO clone() declares no RETURNS (E7029; the parser writes `void`): it
            # returns a copy of its
            # receiver, the receiver's own class — what the emitter lowers it to.
            return recv_t
        if rt is None:
            # The method RESOLVED — the name matched a real declaration on this
            # class — it simply has no RETURNS clause. That is `void`, a KNOWN
            # type, not "unknown". Returning UNKNOWN here throws away what the
            # lookup just established, and build_ir treats an unresolved type as a
            # hard error ("unresolved type for MethodCallExpr").
            #
            # It stayed hidden because the only place a void call appeared was a
            # bare STATEMENT, which the analyzer never typed at all — the old
            # `_lower_CallStmt` hard-coded VOID on its way past. Anything that
            # makes such a call an ordinary expression trips over this.
            return TypeRef("void")
        result = _substitute_type_params(rt, recv_t, type_param_names)
        # Method-level generics: bind explicit call-site type arguments
        # (`recv->m[T](args)`) to the method's own type params, reusing the
        # substitution machinery with a synthetic receiver carrying the args.
        # Inert unless both are present and arity matches — existing calls carry
        # no type args, so this never fires on today's corpus (golden-stable).
        m_type_params = list(getattr(m, "type_params", None) or [])
        if call_type_args and m_type_params and len(call_type_args) == len(m_type_params):
            result = _substitute_type_params(
                result, TypeRef("", params=list(call_type_args)), m_type_params
            )
        return _stamp_mirror_kind(result, m, recv_t)
    # Inherited from a parent, if any. `decl` may be a CLASS (one `str` parent)
    # or an INTERFACE (a LIST of them, I.K.ii(a)) — try each in
    # declaration order and take the first parent that resolves the method.
    # Wrapping a list in a TypeRef made `TypeRef.name` a list, which then
    # reached `primitives._BY_NAME.get(name)` as a dict key: `TypeError:
    # unhashable type: 'list'`, three smokes deep and nowhere near the cause.
    for parent_ref in parent_refs(decl):
        # BARE NAME. `extends` keeps a generic parent's argument list attached,
        # so this built `TypeRef("Array<T>")`, `lookup_class` missed, and the walk
        # returned UNKNOWN_TYPE for every method inherited through a templated
        # parent. `Stack[T] EXTENDS Array[T]` calling `remove` — declared
        # `RETURNS (T removed | STATUS status)` — lost its PIPE-XOR shape, so
        # `value := remove(…)` emitted `value = this->remove(…)`, assigning the
        # whole tuple to the element slot.
        # SPLIT, then RE-BIND. Stripping the tail alone makes the lookup succeed
        # and then hands back the PARENT's own vocabulary: `Array[T].iterator()`
        # returns `ArrayIterator[T]`, and with `parent_t` carrying no arguments
        # the substitution below has nothing to bind, so `T` reached emit
        # literally — `_ev_unique<ArrayIterator<T>>`, "use of undeclared
        # identifier 'T'".
        #
        # So rewrite the parent's argument list in the CHILD's terms first:
        # `Stack[T] EXTENDS Array[T]` with receiver `Stack<DataValueFrame>` asks
        # `Array<DataValueFrame>`, and the answer comes back already concrete.
        parent_t = _edge_type_in_child_terms(parent_ref, recv_t, type_param_names)
        _rt = _resolve_method_return_type(parent_t, method_name, tables)
        if _rt is not UNKNOWN_TYPE:
            return _rt
    return UNKNOWN_TYPE


def _ndarray_method_return(method_name: str, recv_t: TypeRef) -> TypeRef:
    """Does:    gives the return type of a dense N-D array container-API method.
    When:    _resolve_method_return_type, for an N-D receiver; tests/test_int64_counts.py.
    Expects: method_name: the method called. recv_t: the N-D array's TypeRef.
    Returns: int64 for `rank`, `count`, `dim` and `stride`; void for `fill`
             and `swap`; boolean for `reshapeTo`, `isContiguous` and `equals`; for
             `clone`, the receiver's own N-D type (name, rank, dims, namespace).
    Mutates: nothing.
    Fails:   returns UNKNOWN_TYPE for any other method.
    Errors:  never.
    """
    table: dict[str, TypeRef] = {
        "rank": _T_INT64,  # the N-D extent family is int64
        "count": TypeRef("int64"),
        "dim": _T_INT64,
        # int64, matching `count`: a stride is the PRODUCT of the extents below it,
        # so it inherits count's range rather than a single dimension's. `dim` is
        # int64 too (the kernel's `NativeNdArray.dim` RETURNS int64).
        "stride": TypeRef("int64"),
        "fill": TypeRef("void"),
        # Exchange two CELLS: `grid->swap(i0, j0,  i1, j1)` — the one way to move
        # an element within an N-D array (`a[i,j] := a[k,l]` is E6040).
        "swap": TypeRef("void"),
        "reshapeTo": _T_BOOLEAN,
        "isContiguous": _T_BOOLEAN,
        # value equality, cell by cell over one shape (NativeNdArray[T].equals)
        "equals": _T_BOOLEAN,
        "clone": TypeRef(
            recv_t.name,
            is_ndarray=True,
            nd_rank=recv_t.nd_rank,
            nd_dims=list(getattr(recv_t, "nd_dims", []) or []),
            namespace=recv_t.namespace,
        ),
    }
    return table.get(method_name, UNKNOWN_TYPE)


# DEAD-CANDIDATE 2026-12-03 — no caller in compiler/: T[] methods resolve through NativeArray.ev's
# declaration; only tests/test_int64_counts.py called it. Remove after a clean full run:
# def _array_method_return(method_name: str, recv_t: TypeRef) -> TypeRef:
#     """Does:    gives the return type of a built-in `T[]` method from a hand-written table.
#     When:    no live caller: T[] methods resolve through NativeArray.ev's declaration.
#              tests/test_int64_counts.py still calls it.
#     Expects: method_name: the method called. recv_t: the array's TypeRef.
#     Returns: int64 for `length`, `capacity`, `size`; boolean for `equals`,
#              `isEmpty`, `reserveExact`; the element T for `remove`, and an optional T
#              for `first`/`last`; void for `append`, `appendCopy`, `clear`, `reserve`,
#              `copyTo`, `convertFrom`, `swap`; a `T[]` for `clone`.
#     Mutates: nothing.
#     Fails:   returns UNKNOWN_TYPE for any other method.
#     Errors:  never.
#     """
#     inner = TypeRef(
#         recv_t.name, params=recv_t.params, origin=recv_t.origin, namespace=recv_t.namespace
#     )
#     table: dict[str, TypeRef] = {
#         # A value array's element COUNT is int64, matching the substrate
#         # (`_ValueArray::length()` / `capacity()` return int64_t) and N-D's
#         # `.count`; an int32 surface over an int64 substrate would make every
#         # `int32 n = a.length` a silent narrowing in the emitted C++.
#         "length": _T_INT64,
#         "capacity": _T_INT64,
#         "equals": _T_BOOLEAN,  # §I.J.i(e): value-equality (value-array = memcmp for
#         # uniquely-represented T / element-wise == for float;
#         # object-array = element-wise ->equals(), Equatable-gated)
#         "isEmpty": _T_BOOLEAN,
#         "size": _T_INT64,  # a count, like `length`
#         "first": TypeRef(
#             inner.name, params=inner.params, namespace=inner.namespace, is_optional=True
#         ),
#         "last": TypeRef(
#             inner.name, params=inner.params, namespace=inner.namespace, is_optional=True
#         ),
#         "append": TypeRef("void"),
#         "appendCopy": TypeRef("void"),
#         "clear": TypeRef("void"),  # empties the value-array, returns nothing
#         # The two reservation contracts of I.J.i(g), which share a word and
#         # nothing else. `reserve(n)` is the INCREMENTAL hint: a builder calls it
#         # with the running total on every append, so it must leave headroom and
#         # the 79% trigger stays in force. `reserveExact(n)` is the STATED size:
#         # the caller already knows the final length, so capacity becomes n+1 and
#         # the trigger becomes the whole capacity — writes to 0..n never
#         # reallocate. Collapsing them made DynamicString.append quadratic
#         # (JSON serialize 289 ms -> 3+ min), which is what appendGrowthSmoke
#         # now exists to catch.
#         "reserve": TypeRef("void"),  # ensure capacity (no zero-fill)
#         "reserveExact": _T_BOOLEAN,  # stated size; FALSE on allocation failure
#         "copyTo": TypeRef("void"),  # bulk copy-out; sets dest length
#         "convertFrom": TypeRef("void"),  # width-convert fill; sets dest length
#         "remove": inner,
#         # Exchange two elements in place — the one way to move an element WITHIN
#         # an array, now that `arr[k] := arr[j]` is E6040 (it left an empty slot).
#         "swap": TypeRef("void"),
#         "clone": TypeRef(
#             recv_t.name,
#             params=recv_t.params,
#             origin=recv_t.origin,
#             namespace=recv_t.namespace,
#             is_array=True,
#         ),
#     }
#     return table.get(method_name, UNKNOWN_TYPE)


def _resolve_index_type(recv_t: TypeRef, tables: SymbolTables) -> TypeRef:
    """Does:    gives the element type a subscript `recv[i]` reads.
    When:    _compute_type, for an IndexExpr; tests/test_templates_m2_sites.py and
             tests/test_templates_instance_index_type.py.
    Expects: recv_t: the receiver's TypeRef. tables: the SymbolTables, or None.
    Returns: fixed array `T[N1][N2]...` -> `T[N2]...` while dims remain, else the leaf
             T, marked optional only for a heap class (a value class, primitive or
             struct element is not nullable). An array of arrays -> the inner
             array type, borrow flags peeled. `T[]` -> T, with a `C.*` element as its
             fixed-width Envzn integer (I.D.x). String -> char.
             Dictionary[K, V] (or an instance of it) -> V. A class -> its
             `__op_index__` return type, substituted; a non-generic class without its
             own operator inherits one up its EXTENDS chain (B2, monoOrderedArraySmoke).
             The declared ref flags are peeled, then REFERENCE re-added when the
             operator returns by reference.
    Mutates: nothing.
    Fails:   returns UNKNOWN_TYPE for an unknown receiver or one with no subscript.
    Errors:  never.
    """
    if recv_t is UNKNOWN_TYPE:
        return UNKNOWN_TYPE
    # Fixed-array receiver: pop one dim from the chain.
    if recv_t.fixed_dims:
        remaining = recv_t.fixed_dims[1:]
        if remaining:
            # Still a fixed-array — same element type, fewer dims.
            return TypeRef(
                recv_t.name,
                params=recv_t.params,
                origin=recv_t.origin,
                namespace=recv_t.namespace,
                fixed_dims=remaining,
            )
        # Leaf access — class slots are NONE-defaulted, so the result
        # type carries `is_optional=True` for class element types.
        # Primitive and struct elements are not nullable.
        is_class = tables.is_class(recv_t.name) if tables else False
        # A VALUE CLASS array element is an inline value (default-constructed, never
        # EMPTY), so it is NOT optional — only heap-class slots are nullable. Marking
        # it optional mistypes an SSO/fixed value-class element as OPTIONAL, which the
        # value-move emit path (cxx_emit indexed `:=`) then misses → wrong clone form.
        _decl = tables.lookup_class(recv_t.name) if tables else None
        is_vc = bool(getattr(_decl, "is_value_class", False))
        return TypeRef(
            recv_t.name,
            params=recv_t.params,
            origin=recv_t.origin,
            namespace=recv_t.namespace,
            is_optional=(is_class and not is_vc),
        )
    if recv_t.is_array and (element := getattr(recv_t, "element", None)) is not None:
        # An array of arrays: the element is a whole array type.
        return dataclasses.replace(element, is_reference=False, is_mutable_reference=False)
    if recv_t.is_array:
        # A `C.*` element enters Envzn as a fixed-width integer (I.D.x): the C
        # width never becomes an Envzn value's type.
        if recv_t.name in primitives.C_ABI_ENVZN_TYPE:
            return TypeRef(primitives.C_ABI_ENVZN_TYPE[recv_t.name])
        return TypeRef(
            recv_t.name, params=recv_t.params, origin=recv_t.origin, namespace=recv_t.namespace
        )
    if recv_t.name == "String":
        return _T_CHAR
    # An instance answers through its origin (`template_uses`).
    _dict_args = template_uses.type_args(recv_t, tables)
    if template_uses.head(recv_t) == "Dictionary" and len(_dict_args) == 2:
        return _dict_args[1]
    if tables is not None:
        decl = tables.lookup_class(recv_t.name)
        # An instance inherits `[]` like any class: `OrderedArray[binary]` EXTENDS
        # `Array[binary]`, whose operator is already concrete (no params to
        # substitute). The generic receiver reached it through the template's own
        # parameters, which an instance does not have (B2, monoOrderedArraySmoke).
        seen: set = set()
        while (
            decl is not None
            and not getattr(decl, "type_params", None)
            and not any(
                getattr(m, "name", None) == "__op_index__"
                for m in (getattr(decl, "methods", None) or [])
            )
            and class_parent_ref(decl) is not None
            and decl.name not in seen
        ):
            seen.add(decl.name)
            decl = parent_declaration(decl, tables)
        if decl is not None:
            for m in getattr(decl, "methods", None) or []:
                if getattr(m, "name", None) != "__op_index__":
                    continue
                rt = getattr(m, "return_type", None)
                if rt is None:
                    break
                elem = _substitute_type_params(
                    rt, recv_t, list(getattr(decl, "type_params", None) or [])
                )
                # Substitution rebuilds the type and drops the declaration's ref
                # flags; an INSTANCE's operator is already concrete, so nothing is
                # substituted and the declared TypeRef itself came back, flags and
                # all (`MUTABLE REFERENCE JsonValue` where the generic read
                # `JsonValue`). Both paths answer the same element type.
                if getattr(elem, "is_reference", False) or getattr(
                    elem, "is_mutable_reference", False
                ):
                    import dataclasses as _dc

                    elem = _dc.replace(elem, is_reference=False, is_mutable_reference=False)
                if getattr(m, "returns_is_reference", False):
                    elem = TypeRef(
                        elem.name,
                        params=elem.params,
                        namespace=elem.namespace,
                        is_array=elem.is_array,
                        is_optional=elem.is_optional,
                        is_reference=True,
                    )
                return elem
    return UNKNOWN_TYPE


# Float / unsigned-integer primitive name sets — used by `^` result typing.
# Derived from the primitive registry — `kind == float`.
_FLOAT_TYPE_NAMES: frozenset = primitives.names_of_kind("float")
# Derived — `kind == unsigned_int`.
_UNSIGNED_INT_TYPE_NAMES: frozenset = primitives.names_of_kind("unsigned_int")


def _power_type(lt: TypeRef, rt: TypeRef, exp_node) -> TypeRef:
    """Does:    gives the type of `base ^ exp`.
    When:    _compute_type, for a BinaryExpr with `^`, before widening to the slot.
    Expects: lt, rt: the base's and the exponent's types. exp_node: the exponent node
             (no longer read).
    Returns: `complex` when either side is a complex, else `number` when either is a
             number (a value-class operand is the domain, as for `+`); float64 when
             either operand is a float; otherwise the base's own integer type.
    Mutates: nothing.
    Fails:   returns UNKNOWN_TYPE for a non-numeric operand, a value class beside a
             non-numeric partner, or `decimal128` (which declares no `OPERATOR ^`, so
             E2084 refuses it).
    Errors:  never.

    INTEGER ^ INTEGER IS INTEGER, always: it never becomes a float. Promoting by how the
    exponent is spelled would make `a ^ 10` and `a ^ b` (b = 10) DIFFERENT ARITHMETIC:
    integer power in the base's type versus `_ev_pow` in float64. A negative exponent
    has no integer result; it is not silently rerouted to float: `ev_ipow` raises
    MathError, the same contract every other integer overflow
    answers to (I.F.ii(a.iii)).
    """
    # A `number` or `complex` operand is the domain the power is computed in, as
    # for `+` (the value-class arm of `_arith_result`): `complex` when either side is
    # one (ℝ ⊂ ℂ), else `number`. Both backing classes declare `OPERATOR ^`
    # (`__op_power__`); `decimal128` does not, so it stays UNKNOWN and E2084 refuses it.
    _lvc, _rvc = _value_class_of(lt), _value_class_of(rt)
    if "decimal128" not in (_lvc, _rvc) and (_lvc or _rvc):
        other = rt if _lvc else lt
        if _value_class_of(other) is None and other.name not in _NUMERIC_TYPES:
            return UNKNOWN_TYPE
        return TypeRef("complex" if "complex" in (_lvc, _rvc) else "number")
    if lt.name not in _NUMERIC_TYPES or rt.name not in _NUMERIC_TYPES:
        return UNKNOWN_TYPE
    if lt.name in _FLOAT_TYPE_NAMES or rt.name in _FLOAT_TYPE_NAMES:
        return _T_FLOAT64
    # INTEGER ^ INTEGER IS INTEGER — always; it never becomes a float. Promoting
    # by how the exponent is spelled would make `a ^ 10` and `a ^ b` (b = 10)
    # DIFFERENT ARITHMETIC: integer power in the base's type versus `_ev_pow` in
    # float64. One operator, two semantics.
    #
    # A negative exponent has no integer result. It is not silently rerouted to
    # float any more — `ev_ipow` raises MathError, the same contract every other
    # integer overflow answers to (I.F.ii(a.iii)).
    return lt


_ARITH_OPS: frozenset[str] = frozenset({"+", "-", "*", "/", "~/", "%", "^"})


def _widen_to_ctx(natural: TypeRef, ctx: TypeRef | None) -> TypeRef:
    """Does:    gives the width an arithmetic expression is COMPUTED at: the wider of its
             natural type and the slot it is computed for.
    When:    _compute_type, on the result of `^` and of every other arithmetic operator.
    Expects: natural: the expression's own type, or None. ctx: the slot's type, or None.
    Returns: `ctx` when it widens `natural` within its family (float to wider float,
             integer to wider integer of the same sign family, integer to any float);
             otherwise `natural` unchanged.
    Mutates: nothing.
    Fails:   returns `natural` when either side is None, an array, or not a sized
             primitive.
    Errors:  never.

    Widen only: a context NEVER narrows a computation. `int8 c = <int64 expr>` keeps the
    int64 width and then answers to the ordinary conversion rules; if the context could
    narrow, it would silently change what the expression means. A sign-crossing context
    does not widen; that is a conversion, and conversions are explicit.
    """
    if ctx is None or natural is None:
        return natural
    if getattr(ctx, "is_array", False) or getattr(ctx, "is_ndarray", False):
        return natural
    np = primitives.get(primitives.canonical(natural.name or "") or (natural.name or ""))
    cp = primitives.get(primitives.canonical(ctx.name or "") or (ctx.name or ""))
    if np is None or cp is None or np.bit_width is None or cp.bit_width is None:
        return natural
    _INTISH = ("signed_int", "unsigned_int", "binary")
    if np.kind == "float" and cp.kind == "float":
        return ctx if cp.bit_width > np.bit_width else natural
    if np.kind in _INTISH and cp.kind == "float":
        return ctx  # an integer computed for a float slot
    if np.kind in _INTISH and cp.kind in _INTISH:
        # Same sign family only. Crossing the sign is a conversion, never a widen.
        _uns = ("unsigned_int", "binary")
        same = np.kind == cp.kind or (np.kind in _uns and cp.kind in _uns)
        if same and cp.bit_width > np.bit_width:
            return ctx
    return natural


# ── literal typing: the rule lives in `compiler/common/literal_types.py` ─────────────
#
# The rule — what type a literal takes with no context, in a slot, beside an
# operand — has ONE home in the shared root, so the analyzer and build_ir
# cannot drift apart; both consult it, and the two functions below are thin
# adapters: TypeRef in, TypeRef out, nothing decided here.
# `tests/test_literal_types.py` pins the rule; the adapters own only the
# conversion between a `TypeRef` and the primitive NAME the rule speaks in.


# DEAD-CANDIDATE 2026-12-03 — no caller in compiler/ or tests/: the literal arms reach the rule
# through _literal_ctx_type. Remove after a clean full run:
# def _literal_default_type(expr) -> TypeRef:
#     """Does:    gives the type a literal takes with NO surrounding context, as a TypeRef.
#     When:    no caller in the compiler or tests; the literal arms reach the rule through
#              _literal_ctx_type instead.
#     Expects: expr: a literal node.
#     Returns: TypeRef of `literal_types.default_type(expr)`: decimal is the default
#              integer (int64, climbing by magnitude only past what int64 holds); a hex or
#              binary spelling is `binary` when it fits an octet and its written unsigned
#              width otherwise; a char literal is char32 until a slot or operand narrows it.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  none of its own; whatever literal_types raises propagates.
#     """
#     return TypeRef(literal_types.default_type(expr))


def _literal_ctx_type(expr, ctx: TypeRef | None, *, negated: bool = False) -> TypeRef:
    """Does:    gives a literal's type in a slot of known type: the slot's type when the
             VALUE fits it, else the context-free default (`literal_types.ctx_type`).
    When:    _compute_literal, for an integer, float or char literal; _compute_type, for
             a literal under a unary sign.
    Expects: expr: a literal node. ctx: the slot's type, or None. negated: True when the
             literal sits under a unary minus, so the fit is tested on the negated value.
    Returns: `ctx` itself when the slot won, so a slot carrying namespace/params survives
             unchanged; otherwise a new TypeRef of the chosen name.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; whatever literal_types raises propagates.

    The slot form of `_literal_adopts`, which is what lets it reach positions that have no
    neighbour (`int8 x = 5`, `RETURN (5)`).
    """
    slot_name = getattr(ctx, "name", None) if ctx is not None else None
    chosen = literal_types.ctx_type(expr, slot_name, negated=negated)
    # Hand back the caller's own TypeRef when the slot won, so a slot carrying
    # namespace/params survives the round trip unchanged.
    if ctx is not None and chosen == slot_name:
        return ctx
    return TypeRef(chosen)


def _is_signed_literal(expr) -> bool:
    """Does:    tests whether `expr` is a unary sign over a numeric literal (`-5`, `+5`,
             `-0.5`), which the parser keeps as UnaryExpr(sign, literal).
    When:    _is_literal_operand and _operand_adopts.
    Expects: expr: any expression node.
    Returns: True for `-` or `+` over an integer or float literal.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    For typing purposes a signed literal IS a literal, one whose fit is tested on the
    signed value.
    """
    return (
        isinstance(expr, UnaryExpr)
        and expr.op in ("-", "+")
        and isinstance(expr.expr, (*INTEGER_LITERALS, FloatLit))
    )


def _is_literal_operand(expr) -> bool:
    """Does:    tests whether an operand is a literal for adoption: an integer, float or
             char literal, or a signed numeric literal.
    When:    _literal_adopts and _band_literal_is_wider.
    Expects: expr: an operand node.
    Returns: True for such a literal.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return isinstance(expr, (*INTEGER_LITERALS, FloatLit, CharLit)) or _is_signed_literal(expr)


def _operand_adopts(expr, other_type_name: str | None) -> str | None:
    """Does:    applies `literal_types.adopts` to an operand that may be a signed literal.
    When:    _literal_adopts, once per side.
    Expects: expr: the operand node. other_type_name: the partner operand's type name,
             or None.
    Returns: the type name the literal adopts, testing the fit on the negated value
             under a unary minus.
    Mutates: nothing.
    Fails:   returns None when the operand does not adopt.
    Errors:  none of its own; whatever literal_types raises propagates.
    """
    if _is_signed_literal(expr):
        return literal_types.adopts(expr.expr, other_type_name, negated=(expr.op == "-"))
    return literal_types.adopts(expr, other_type_name)


def _literal_adopts(lexpr, lt: TypeRef, rexpr, rt: TypeRef):
    """Does:    lets an untyped LITERAL operand adopt the other operand's type when its value
             fits (`literal_types.adopts`).
    When:    _compute_type, for a BinaryExpr other than a shift, and for BAND only when
             _band_literal_is_wider says so.
    Expects: lexpr, rexpr: the operand nodes. lt, rt: their current types.
    Returns: the (possibly adjusted) `(lt, rt)`: `(rt, rt)` when the left adopts,
             `(lt, lt)` when the right does.
    Mutates: nothing; the caller writes an adopted literal's type back to expr_types.
    Fails:   returns `(lt, rt)` unchanged when both operands are literals or neither
             adopts.
    Errors:  none of its own; whatever literal_types raises propagates.

    Only ONE side may adopt: two literals have no context to take, and the default is the
    right answer for both. A typed variable never adopts. A literal under a unary sign
    counts as a literal (`_is_signed_literal`).
    """
    if _is_literal_operand(lexpr) and _is_literal_operand(rexpr):
        return lt, rt
    if _operand_adopts(lexpr, getattr(rt, "name", None)) is not None:
        return rt, rt
    if _operand_adopts(rexpr, getattr(lt, "name", None)) is not None:
        return lt, lt
    return lt, rt


def _band_literal_is_wider(expr, lt: TypeRef, rt: TypeRef) -> bool:
    """Does:    tests, for a `BAND` with exactly one literal operand, whether the literal's
             own type is wider than its typed partner's.
    When:    _compute_type, for a BAND BinaryExpr, deciding whether the literal adopts.
    Expects: expr: the BinaryExpr. lt, rt: the left and right operand types.
    Returns: True only when both are sized primitives and the literal's bit width is the
             greater.
    Mutates: nothing.
    Fails:   returns False for no literal or two, a non-primitive side, or an unsized one.
    Errors:  never.

    Only a wider literal adopts: a mask narrower than its partner is the narrowing BAND
    exists to state, and adopting would widen it back.
    """
    if _is_literal_operand(expr.left) == _is_literal_operand(expr.right):
        return False  # no literal, or two: nothing adopts
    literal_type, partner_type = (lt, rt) if _is_literal_operand(expr.left) else (rt, lt)
    literal = (
        primitives.get(primitives.canonical(literal_type.name) or "") if literal_type else None
    )
    partner = (
        primitives.get(primitives.canonical(partner_type.name) or "") if partner_type else None
    )
    if literal is None or partner is None:
        return False
    if literal.bit_width is None or partner.bit_width is None:
        return False
    return literal.bit_width > partner.bit_width


_SHIFT_OPS: frozenset[str] = frozenset({"LSHIFT", "RSHIFT", "ASHIFT", "LROTATE", "RROTATE"})


def _bitwise_type(op: str, lt: TypeRef, rt: TypeRef) -> TypeRef:
    """Does:    gives the result type of a keyword-bitwise operator from the operator's own
             width algebra.
    When:    _binop_type, for every bitwise operator; tests/test_octet_rules.py.
    Expects: op: the operator (BAND, BOR, BXOR, or a shift/rotate). lt, rt: the operand
             types.
    Returns: a shift or rotate: int32 for a char LHS, else `lt`. Otherwise int32 when
             either operand is a char; BAND: the NARROWER operand, the unsigned one at
             equal width; BOR / BXOR: the WIDER operand.
    Mutates: nothing.
    Fails:   returns `lt` whenever either side is not a sized integer primitive (a type
             parameter, an enum, `number`): unknown widths make "narrower" meaningless,
             and the old behaviour is the safe answer there.
    Errors:  never.

    Not "bitwise preserves the LHS operand type", which is order-dependent. BAND takes the
    narrower operand because an AND cannot set a bit neither side has, so `cp BAND 0x3F` is
    six bits wide whatever `cp` is. BOR / BXOR take the wider because either can set any bit
    either side has. A shift takes the LHS because the RHS is a COUNT, not a value in the
    same domain: taking the narrower of `cp RSHIFT 6` would type the result by the width of
    the number 6, which is nonsense.

    Signedness: when the two differ, the UNSIGNED side wins for BAND. `x BAND 0xFF` lands
    in [0, 255] no matter how `x` is signed, so the unsigned reading is the accurate one.
    (Consequence worth knowing: the result then needs an explicit conversion to go back
    into a signed slot, because unsigned -> signed is a sign-mix in the widening lattice.)

    A CHAR operand short-circuits all of the above to `int32`.
    I.D.i(b.ii) and (e) both say the keyword-bitwise result on a code point is
    INTEGER-typed and not a code point ("each operand contributes its storage bits to an
    integer-typed result"), so the result lands in an integer slot with no door, and
    landing it in a `char` slot is the crossing that owes one (E10096). The width is
    `int32` regardless of the char width: a bitwise result is a number over bits, and
    `int32` is the same count type the char DISTANCE of (c.ii) already yields. For a
    SHIFT only the LHS counts, so `word LSHIFT c` stays `word`'s type rather than being
    narrowed to int32 by its count.
    """
    lp = primitives.get(primitives.canonical(lt.name) or lt.name) if lt and lt.name else None
    rp = primitives.get(primitives.canonical(rt.name) or rt.name) if rt and rt.name else None
    # I.D.i(b.ii)/(e): a code-point operand yields an INTEGER result, never a char.
    if op in _SHIFT_OPS:
        if lp is not None and lp.kind == "char":
            return _T_INT32
        return lt
    if (lp is not None and lp.kind == "char") or (rp is not None and rp.kind == "char"):
        return _T_INT32
    if lp is None or rp is None or lp.bit_width is None or rp.bit_width is None:
        return lt
    _INTISH = ("signed_int", "unsigned_int", "binary")
    if lp.kind not in _INTISH or rp.kind not in _INTISH:
        return lt
    if op == "BAND":
        pick = lp if lp.bit_width <= rp.bit_width else rp
        other = rp if pick is lp else lp
        # Same width, different signedness -> the unsigned reading is the true one.
        if (
            pick.bit_width == other.bit_width
            and pick.kind == "signed_int"
            and other.kind != "signed_int"
        ):
            pick = other
    else:  # BOR / BXOR
        pick = lp if lp.bit_width >= rp.bit_width else rp
    return TypeRef(pick.name)


def _spelled(t: TypeRef) -> tuple:
    """Does:    reduces a TypeRef to how it is written (name, namespace and arguments,
             recursively), without its position.
    When:    _binop_type, comparing the two Set operands of a set-algebra operator.
    Expects: t: a TypeRef.
    Returns: a nested tuple `(name, namespace, (args...))`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (t.name, t.namespace, tuple(_spelled(p) for p in (t.params or [])))


def _is_set_type(t: TypeRef) -> bool:
    """Does:    tests whether a type is `Set[...]`, or the instance a Set use is retargeted
             to (`ENVZN:Set[int32,...]`).
    When:    _binop_type, for the set-algebra operators.
    Expects: t: a TypeRef.
    Returns: True for a Set or a Set instance.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    name = t.name or ""
    if template_names.is_instance_name(name):
        return template_names.origin(name)[1] == "Set"
    return name == "Set"


_CLASS_ARITH_METHOD = {
    "+": "__op_plus__",
    "-": "__op_minus__",
    "*": "__op_times__",
    "/": "__op_divide__",
}


def _class_operator_result(op: str, lt, rt, tables) -> "TypeRef | None":
    """Does:    gives the declared result of a class's own arithmetic OPERATOR (`DateTime -
             DateTime` is a TimeDuration), choosing among the class's overloads by the
             right operand's type.
    When:    _compute_type, for every BinaryExpr, before _binop_type.
    Expects: op: the operator. lt, rt: the operand types. tables: the SymbolTables.
    Returns: the one matching overload's declared return type (None when it declares no
             RETURNS).
    Mutates: nothing.
    Fails:   returns None for an operator other than `+ - * /`, a missing or primitive
             left operand, a left type that names no class, a generic class (left to
             the instance), or no single one-parameter overload matching the right
             operand's type name.
    Errors:  never.

    `_binop_type` sees no class, so typed there every `later - base` would have no type
    and every claim built on it would stay owed.
    """
    name = _CLASS_ARITH_METHOD.get(op)
    if (
        name is None
        or lt is None
        or rt is None
        or not getattr(lt, "name", None)
        or primitives.is_primitive(lt.name)
    ):
        return None
    cls = tables.declaration("classes", lt.name, getattr(lt, "namespace", None))
    if cls is None or getattr(cls, "type_params", None):
        return None
    overloads = [
        m
        for m in (getattr(cls, "methods", None) or [])
        if m.name == name and len(m.params or []) == 1
    ]
    if len(overloads) > 1:
        overloads = [
            m
            for m in overloads
            if getattr(m.params[0].type, "name", None) == getattr(rt, "name", None)
        ]
    if len(overloads) != 1:
        return None
    return overloads[0].return_type


def _binop_type(op: str, lt: TypeRef, rt: TypeRef) -> TypeRef:
    """Does:    gives the type of a binary expression from its operator kind and operand
             types.
    When:    _compute_type, for a BinaryExpr no class operator answers.
    Expects: op: the operator. lt, rt: the operand types (after literal adoption).
    Returns: boolean for a comparison or logical operator; _bitwise_type's answer for a
             bitwise one; uint64 for hash-combine `#` (I.F.ii(a)); the operands' own
             Set type for `|+|`, `|&|`, `|-|` when both are the same Set. For wrapping
             `&+ &- &*` (I.F.ii(a.iv)), integer operands only: an octet offset, else the
             common integer type. For `+ - * / ~/ %`: an N-D operand (left preferred)
             for `+ - *`; String for `+` with a String; the wider value class
             when an operand is number, complex or decimal128 and the class defines
             the operator; a char offset or distance (_char_arith_type); an octet
             offset; else the common numeric type, with `~/` floored to int64 when that
             type is not an integer (I.F.ii).
    Mutates: nothing.
    Fails:   returns UNKNOWN_TYPE for anything else: two different Set types (E2035
             refuses them), a non-integer wrapping operand (E2127), an operator a value
             class does not define (E2019), a non-numeric pair.
    Errors:  never.

    `/` yields float ONLY when an operand is already a float: integer / integer stays
    integer division. The value-class arm covers all three value classes: `number` and
    `complex` are absent from `_NUMERIC_TYPES`, so the numeric arm would answer UNKNOWN
    for `float32 + number`, and every slot-conformance arm returns early on that. When
    two value classes meet the wider one (ℝ ⊂ ℂ) wins, so `n + c` types `complex`; the
    LEFT one winning would admit `number r = n + c`, which has no lowering.
    """
    if op in _COMPARISON_OPS or op in _LOGICAL_OPS:
        return _T_BOOLEAN
    if op in _BITWISE_OPS:
        return _bitwise_type(op, lt, rt)
    if op == "#":
        # Hash-combine (I.F.ii(a)): a hash word, whatever the operands' widths.
        return TypeRef("uint64")
    if op in ("|+|", "|&|", "|-|"):
        # Set algebra (union, intersection, difference) yields a Set of the operands'
        # own type; two different Set types are E2035's refusal, not a type here.
        if lt is not None and rt is not None and _is_set_type(lt) and _spelled(lt) == _spelled(rt):
            return lt
        return UNKNOWN_TYPE
    # Wrapping/modular arithmetic (&+ &- &*, I.F.ii(a.iv)): integer operands only
    # (float has no wrap — IEEE ±inf; `number` promotes; `decimal128` rounds). The
    # result is the common integer type, exactly like the non-wrapping + - *; the
    # only difference is the lowering (to the ev_wrap*_<t> intrinsics vs the checked
    # default). A non-integer operand is rejected by expr_diagnostics (E2127).
    if op in ("&+", "&-", "&*"):
        lp = primitives.get(lt.name) if lt is not None and lt.name else None
        rp = primitives.get(rt.name) if rt is not None and rt.name else None
        _int_kinds = ("signed_int", "unsigned_int", "binary")
        if lp is not None and rp is not None and lp.kind in _int_kinds and rp.kind in _int_kinds:
            offset = _octet_offset_type(op, lp, rp, lt, rt)
            if offset is not None:
                return offset
            common = primitives.common_numeric(lt.name, rt.name) or lt.name
            return TypeRef(common)
        return UNKNOWN_TYPE

    # Arithmetic ops (+, -, *, /, ~/, %). The result is the common numeric type
    # the operands widen to (so `int32 * int64` is int64, not the LHS int32),
    # falling back to the LHS for sign-mixed / incompatible pairs.
    if op in ("+", "-", "*", "/", "~/", "%"):
        # Whole-array element-wise arithmetic: `b + c` / `b - c` / `b * c`
        # where an operand is a dense N-D array → an ND result of the same shape
        # (the ND operand's type — left preferred). Checked BEFORE the numeric-
        # scalar arm, since the ND element name (`float64`) is itself numeric.
        # Shape conformance (equal rank; equal dims for fixed forms) is enforced
        # by expr_diagnostics (E2125), so by emit the program is known-legal.
        if op in ("+", "-", "*") and (
            getattr(lt, "is_ndarray", False) or getattr(rt, "is_ndarray", False)
        ):
            return lt if getattr(lt, "is_ndarray", False) else rt
        # String concatenation via `+` returns String.
        if op == "+" and (lt.name == "String" or rt.name == "String"):
            return _T_STRING
        # A VALUE-CLASS-BACKED operand (`number`, `complex`, `decimal128`) is the
        # DOMAIN the expression is computed in, so the result is that value class
        # — cohort-preserving for decimal128, ℝ ⊂ ℂ for complex, subtype-recording
        # for number. A mixed int/float operand widens in (I.D.i(g)).
        #
        # All three value classes, not decimal128 alone. `number` and `complex`
        # are absent from `_NUMERIC_TYPES`, so the numeric arm below would answer
        # UNKNOWN for `float32 + number` and `float32 * complex` — and EVERY
        # slot-conformance arm returns early on an UNKNOWN type, so the crossing
        # would be admitted into every slot and then refused by clang.
        #
        # An operator the class does not define stays UNKNOWN here and is REFUSED
        # by `expr_diagnostics` (E2019) — typing `f % n` as `number` would admit
        # `number r = f % n`, for which no lowering exists at all.
        # Two value classes meet: the WIDER one is the domain. `number` widens
        # into `complex` (ℝ ⊂ ℂ, `primitives.widens_to`), so `n + c` is complex
        # in either operand order. The LEFT operand winning would type `n + c`
        # `number` — admitting `number r = n + c`, which has no lowering.
        # decimal128 against either of the other two is refused by E2121, so it
        # never needs a winner here.
        _lvc, _rvc = _value_class_of(lt), _value_class_of(rt)
        _vc = "complex" if "complex" in (_lvc, _rvc) else _lvc or _rvc
        if _vc is not None:
            if op in VALUE_CLASS_ARITH_OPS[_vc]:
                return TypeRef(_vc)
            return UNKNOWN_TYPE
        # I.D.i(b.ii) — the code point's two admitted shapes, asked BEFORE the
        # numeric arm because a char is not in `_NUMERIC_TYPES` and the arm
        # would answer UNKNOWN for both of them.
        chararith = _char_arith_type(op, lt, rt)
        if chararith is not None:
            return chararith
        if lt.name in _NUMERIC_TYPES and rt.name in _NUMERIC_TYPES:
            offset = _octet_offset_type(
                op, primitives.get(lt.name), primitives.get(rt.name), lt, rt
            )
            if offset is not None:
                return offset
            common = primitives.common_numeric(lt.name, rt.name) or lt.name
            if op == "~/":
                # I.F.ii: `~/` floor-division yields an integer-shaped value;
                # a float operand floors to int64.
                cp = primitives.get(common)
                is_int = cp is not None and cp.kind in ("signed_int", "unsigned_int")
                return TypeRef(common) if is_int else TypeRef("int64")
            # `+ - * / %`: widen to the common type. `/` yields float ONLY when
            # an operand is already a float (I.F.ii) — integer/integer `/`
            # stays integer division.
            return TypeRef(common)
        return UNKNOWN_TYPE
    return UNKNOWN_TYPE


def _char_arith_type(op: str, lt: TypeRef, rt: TypeRef) -> "TypeRef | None":
    """Does:    gives the type of one of the two arithmetic shapes a CODE POINT admits
             (I.D.i(b.ii)).
    When:    _binop_type, before the numeric arm (a char is not in `_NUMERIC_TYPES`);
             octet_diagnostics and operator_proofs, asking whether a pair is admitted.
    Expects: op: the operator. lt, rt: the operand types.
    Returns: OFFSET `c + n`, `n + c`, `c - n` (an integer partner, a hex literal's
             `binary` included) -> the CHAR operand's own type; DISTANCE `c1 - c2` at
             one width -> int32.
    Mutates: nothing.
    Fails:   returns None when the pair is neither shape (the ordinary arms then answer
             and `char_diagnostics` refuses with E2150): an operator other than `+`/`-`,
             no char operand, `c + c`, a mixed-width distance, a float / decimal /
             boolean partner, or `n - c`.
    Errors:  never.

    The offset yields the char type, not the partner's as the octet's does, because a code
    point moved by an integer is still a code point; the result is range-checked at
    RUNTIME against that width's code-unit range (`ev_check_char32_add_*`), never widened
    into the partner's domain. The distance is a count of code points and is signed, so
    `int32` carries it whatever the char width. `int - char` is deliberately absent:
    subtracting a code point from a number names nothing, and is E2150. `binary` is
    admitted as a partner for the LITERAL (`c - 0x20`, the case-shift idiom); a genuine
    octet VALUE beside a char is E2139.
    """
    if op not in ("+", "-"):
        return None
    lp = (
        primitives.get(primitives.canonical(lt.name) or lt.name)
        if lt is not None and lt.name
        else None
    )
    rp = (
        primitives.get(primitives.canonical(rt.name) or rt.name)
        if rt is not None and rt.name
        else None
    )
    if lp is None or rp is None:
        return None
    l_char, r_char = lp.kind == "char", rp.kind == "char"
    if not (l_char or r_char):
        return None
    if l_char and r_char:
        if op == "-" and lp.bit_width == rp.bit_width:
            return TypeRef("int32")
        return None  # `c + c`, or a mixed-width distance
    partner = rp if l_char else lp
    # `binary` is here for the LITERAL: a hex partner beside a char (`c - 0x20`,
    # the case-shift idiom every text routine is written in) types `binary` by
    # the fit rules, and I.D says a literal beside a typed operand adopts that
    # operand — so it is an integer offset, not an octet meeting a code point.
    # A genuine octet VALUE beside a char is not admitted by silence here: it is
    # E2139, fired by the same pass a few lines later (an octet's partner may
    # not be a char), which is the sentence that case deserves.
    if partner.kind not in ("signed_int", "unsigned_int", "binary"):
        return None  # a float / decimal / boolean partner
    if op == "-" and not l_char:
        return None  # `n - c` is not an offset
    return TypeRef(lp.name if l_char else rp.name)


def _octet_offset_type(op: str, lp, rp, lt: TypeRef, rt: TypeRef) -> "TypeRef | None":
    """Does:    gives the natural type of an OFFSET between an octet and an integer (`b + n`,
             `n - b`, `b &+ n`).
    When:    _binop_type, in the wrapping arm and the numeric arithmetic arm.
    Expects: op: the operator. lp, rp: the operands' primitive records, or None. lt, rt:
             the operand types (not read).
    Returns: the integer partner's own type, or int16 when that partner is an 8-bit
             SIGNED integer (it cannot hold the octet's 0..255, so `0xFF - n` would read
             as -1 - n).
    Mutates: nothing.
    Fails:   returns None when the pair is not that shape: an operator other than
             `+ - &+ &-` (a product with an octet is E2135 whatever its partner), a
             missing record, two octets or none, or a float / decimal partner (E2139's).
    Errors:  never.

    An octet joins nothing in `widens_to`, so `common_numeric` answers None, and falling
    back to the LEFT operand would type `b + n` `binary` and `n + b` `int32`, admitting
    one into an octet slot and refusing the other. THE RULE: the offset conforms to
    whatever the LHS expects, so `int32 i = b + n` and `binary b = b + n` are both
    legal, the second checked at runtime for the 0x00..0xFF range. The natural type is
    therefore the NUMBER's, since that is the domain the sum is computed in; the octet
    slot takes it through the `_octet_offset_into_octet` carve-out in `expr_diagnostics`.
    """
    if op not in ("+", "-", "&+", "&-") or lp is None or rp is None:
        return None
    if (lp.kind == "binary") == (rp.kind == "binary"):
        return None  # both octets, or neither: not this rule
    partner = rp if lp.kind == "binary" else lp
    if partner.kind not in ("signed_int", "unsigned_int"):
        return None  # a float / decimal partner is E2139's
    if partner.kind == "signed_int" and partner.bit_width == 8:
        return TypeRef("int16")
    return TypeRef(partner.name)


def _unop_type(op: str, t: TypeRef) -> TypeRef:
    """Does:    gives the type of a unary expression from its operator kind.
    When:    _compute_type, for a UnaryExpr that is not a signed literal;
             tests/test_octet_rules.py.
    Expects: op: the operator as the parser spells it. t: the operand's type.
    Returns: the operand type for postfix factorial `!post`, the signs, `~`, and every
             increment / decrement spelling (`++`, `++pre`, `++post`, and the `--`
             forms); boolean for `NOT` / `!` / `not`; uint64 for the hash `#`
             (I.F.ii(a)); int32 for `BNOT` on a char.
    Mutates: nothing.
    Fails:   returns UNKNOWN_TYPE for any other operator, `BNOT` on a non-char included
             (a pre-existing gap).
    Errors:  never.
    """
    if op == "!post":
        # Postfix factorial — integer operand, result is the operand type.
        # A non-integer operand is rejected at emit time (factorial is
        # integer-only in V1); the type passes through so downstream stays sane.
        return t
    if op in ("NOT", "!", "not"):
        return _T_BOOLEAN
    if op == "#":
        # The hash word (I.F.ii(a)): the operand's value mod 2^64, always uint64.
        return TypeRef("uint64")
    if op == "BNOT":
        # I.D.i(b.ii)/(e): the keyword-bitwise family on a code point yields an
        # INTEGER result, not a code point — so `BNOT c` is int32 and landing it
        # back in a char slot is the crossing that owes a door (E10096). Same
        # width rule as the binary family in `_bitwise_type`.
        # NOTE: `BNOT` on a non-char operand still falls through to UNKNOWN_TYPE
        # below, as it always has — a separate, pre-existing gap, untouched here.
        p = primitives.get(primitives.canonical(t.name) or t.name) if t and t.name else None
        if p is not None and p.kind == "char":
            return _T_INT32
    # The parser spells an increment `++pre` / `++post` (and `--pre` / `--post`);
    # only the bare `++` / `--` were listed, so every `index++` typed `?`.
    if op in ("-", "+", "~", "++", "--", "++pre", "++post", "--pre", "--post"):
        return t
    return UNKNOWN_TYPE


# Iterator interfaces whose single `OF T` type-arg is the element type a
# FOR-IN yields. Used to read the element off a class's `iterator()` return
# (directly, or one hop through the concrete iterator class it names). This
# is DISTINCT from iterator_diagnostics._ITERATOR_INTERFACES (the E1112/E1113
# structural set) — ObjectIterator deliberately sits here but NOT there, so an
# object-iterator may own its materialized element slot.
_ITER_ELEMENT_IFACES = frozenset(
    {
        "Iterator",
        "ReferenceIterator",
        "ValueIterator",
        "BidirectionalIterator",
        "RandomAccessIterator",
        "ObjectIterator",
    }
)


def _iter_iface_element_arg(reference) -> TypeRef | None:
    """Does:    reads the element type argument off an EXTENDS / IMPLEMENTS edge that names
             an iterator interface: `ObjectIterator[Row]` -> `Row`,
             `ns::ReferenceIterator[K]` -> `K`.
    When:    _class_iterator_element, for each edge of a concrete iterator class (build_ir's
             type_inference keeps its own copy).
    Expects: reference: an edge TypeRef.
    Returns: the first of the edge's `params`.
    Mutates: nothing.
    Fails:   returns None when the edge names no iterator interface, carries no
             argument, or names an instance (whose argument its `origin` keeps).
    Errors:  never.
    """
    if getattr(reference, "origin", None) is not None or reference.name not in _ITER_ELEMENT_IFACES:
        return None
    params = list(getattr(reference, "params", None) or [])
    return params[0] if params else None


def _class_iterator_element(class_name, tables) -> TypeRef | None:
    """Does:    derives the element type a class or interface yields under FOR-IN from its
             `iterator()` method's return type.
    When:    _element_type_of, when no built-in iterable shape matched.
    Expects: class_name: the iterable's type name, or None. tables: the SymbolTables.
    Returns: when `iterator()` returns an iterator interface (or an instance of one,
             answered through its origin), that interface's `OF T`. When it returns a
             concrete iterator class, the element from that class's IMPLEMENTS /
             EXTENDS edges: a retargeted edge's argument first, then each edge in turn,
             a bare type parameter bound to the return type's argument.
    Mutates: nothing.
    Fails:   returns None when there are no tables, no class or interface of that name,
             no `iterator()` or no return type, or the element cannot be resolved; the
             FOR-IN then falls back to UNKNOWN, exactly as before.
    Errors:  never.

    This is what makes a user/heap class (e.g. a `DataFrame` yielding `Row` via an
    ObjectIterator) FOR-IN-typeable. An INTERFACE declares `iterator()` too:
    a `Dictionary[K, V, H]` local is typed by the interface, whose `iterator()`
    RETURNS `ReferenceIterator OF K`; without the interface lookup the loop variable would
    be UNKNOWN and every read of the key would die at IR build as E9039.
    """
    classes = getattr(tables, "classes", None) if tables else None
    if not classes:
        return None
    cls = classes.get(class_name)
    if cls is None:
        # An INTERFACE declares `iterator()` too: a `Dictionary[K, V, H]`
        # local is typed by the interface, whose `iterator()` RETURNS
        # `ReferenceIterator OF K`. Without this the loop variable was UNKNOWN and
        # every read of the key died at IR build as E9039.
        cls = (getattr(tables, "interfaces", None) or {}).get(class_name)
    if cls is None:
        return None
    itm = next(
        (
            m
            for m in (getattr(cls, "methods", None) or [])
            if getattr(m, "name", None) == "iterator"
        ),
        None,
    )
    if itm is None:
        return None
    rt = getattr(itm, "return_type", None)
    if rt is None:
        return None
    rtname = getattr(rt, "name", None)
    # Case 1: iterator() returns an iterator interface directly — or an instance
    # of one, answered through its origin.
    if template_uses.head(rt) in _ITER_ELEMENT_IFACES:
        params = template_uses.type_args(rt, tables)
        if not params:
            return None
        p0 = params[0]
        return p0 if not isinstance(p0, str) else TypeRef(p0)
    # Case 2: iterator() returns a concrete iterator class — read the
    # iterator interface it implements/extends, substituting the iterator
    # class's type params with the concrete args from the return type.
    itcls = classes.get(rtname) if rtname else None
    if itcls is None:
        return None
    tparams = list(getattr(itcls, "type_params", None) or [])
    rargs = list(getattr(rt, "params", None) or [])
    # IMPLEMENTS then EXTENDS, as refs. `itcls` is looked up in `classes` but the
    # same helper is reached for interface-shaped decls, whose EXTENDS is a list.
    entries = class_interface_refs(itcls) + parent_refs(itcls)
    # An edge RETARGET renamed is read off its ref, whose origin keeps the
    # argument as a TypeRef; the string mirror holds only the mangled name (M4).
    for ref in getattr(itcls, "implements_refs", None) or []:
        if (
            getattr(ref, "origin", None) is not None
            and template_uses.head(ref) in _ITER_ELEMENT_IFACES
        ):
            ref_args = template_uses.type_args(ref, tables)
            if ref_args:
                return ref_args[0]
    for entry in entries:
        elem = _iter_iface_element_arg(entry)
        if elem is None:
            continue
        # A bare type-parameter argument binds to the return type's argument.
        if (
            not elem.params
            and not elem.namespace
            and elem.name in tparams
            and len(tparams) == len(rargs)
        ):
            sub = rargs[tparams.index(elem.name)]
            return sub if not isinstance(sub, str) else TypeRef(sub)
        return elem
    return None


def _element_type_of(
    iterable_expr, scope: Scope, tables: SymbolTables, expr_types: dict[int, TypeRef]
) -> TypeRef | None:
    """Does:    gives the element type a FOR-IN / FOR-EACH loop variable takes from its
             iterable.
    When:    _walk_stmt, building the body scope of a ForInStmt or ForEachStmt.
    Expects: iterable_expr: the iterable node. scope: the lexical Scope. tables: the
             SymbolTables. expr_types: the side table.
    Returns: `T[]` -> T; Iterator / BidirectionalIterator / RandomAccessIterator / Set /
             LinkedList / Stack / Queue / Deque / SortedList (or an instance of one) ->
             its first type argument; String -> char; any other class or interface ->
             what its `iterator()` yields, with the collection's type
             parameters substituted by the receiver's arguments.
             A Dictionary takes this last path, so it yields what its `iterator()`
             yields.
    Mutates: expr_types, through type_expr when the iterable is not yet typed.
    Fails:   returns None for an UNKNOWN_TYPE iterable or an element it cannot resolve.
    Errors:  none of its own; an exception from type_expr propagates.

    Left unsubstituted, a loop over `Array[int32]` typed its variable as `T`, and the
    int32 overflow check on arithmetic over it was dropped.
    """
    t = type_expr(iterable_expr, scope, tables, expr_types)
    if t is UNKNOWN_TYPE:
        return None
    if t.is_array:
        return TypeRef(t.name, params=t.params, namespace=t.namespace)
    _elem_args = template_uses.type_args(t, tables)
    if _elem_args and template_uses.head(t) in (
        "Iterator",
        "BidirectionalIterator",
        "RandomAccessIterator",
        "Set",
        "LinkedList",
        "Stack",
        "Queue",
        "Deque",
        "SortedList",
    ):
        return _elem_args[0]
    if t.name == "String":
        return _T_CHAR
    # Fallback: a class that exposes iterator() — derive from its iterator's
    # element type. Additive (only reached when nothing above matched), so
    # existing iterables are untouched.
    element = _class_iterator_element(getattr(t, "name", None), tables)
    # The element comes back in terms of the COLLECTION's own type parameters
    # (`Array[T]`'s iterator yields `T`); the receiver's arguments say what `T`
    # is here. Left unsubstituted, a loop over `Array[int32]` would type its
    # variable as `T`, and the int32 overflow check on arithmetic over it would
    # be dropped.
    if element is not None and getattr(t, "params", None):
        collection_class = (getattr(tables, "classes", None) or {}).get(t.name)
        collection_type_params = list(getattr(collection_class, "type_params", None) or [])
        element = _substitute_type_params(element, t, collection_type_params)
    return element


def _edge_type_in_child_terms(
    reference: TypeRef, recv_t: TypeRef, type_param_names: list[str]
) -> TypeRef:
    """Does:    rebuilds a supertype edge as the type the child's receiver sees: the parent's
             name and module qualifier (an instance keeps its own name), each argument
             rebound in the CHILD's terms.
    When:    _resolve_field_type and _resolve_method_return_type, at each hop up an
             EXTENDS chain.
    Expects: reference: the edge's TypeRef. recv_t: the child receiver's TypeRef.
             type_param_names: the child declaration's type parameters.
    Returns: a new TypeRef. `Stack[T] EXTENDS Array[T]` with receiver
             `Stack<DataValueFrame>` is `Array<DataValueFrame>`, so the parent's own
             vocabulary (`ArrayIterator[T]`) comes back already concrete.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    # The parent's name with its qualifier apart.
    return TypeRef(
        reference.name,
        namespace=reference.namespace,
        params=[
            _substitute_type_params(argument, recv_t, type_param_names)
            for argument in (reference.params or [])
        ],
    )


def _substitute_type_params(t: TypeRef, recv_t: TypeRef, type_param_names: list[str]) -> TypeRef:
    """Does:    replaces type-parameter names in `t` with the receiver's instantiation
             arguments.
    When:    reading a parametric declaration from outside: _resolve_field_type,
             _resolve_method_return_type, _resolve_index_type, _element_type_of and
             _edge_type_in_child_terms.
    Expects: t: the declared TypeRef. recv_t: the receiver, whose `params` are the
             arguments. type_param_names: the declaration's parameter names, in order.
    Returns: `t` with every parameter name replaced, at any depth of its argument tree.
             Example: `LinkedList[T].head` declared `LinkedListNode[T]`, read on
             `LinkedList<int32>`, gives `LinkedListNode<int32>`.
    Mutates: nothing.
    Fails:   returns `t` unchanged when there are no parameter names, the receiver has
             no arguments, or the two counts differ.
    Errors:  never.

    A node it rebuilds keeps the array, optional, fixed-dims and SSO flags but not the
    REFERENCE / MUTABLE REFERENCE flags (hence `_stamp_mirror_kind`); a leaf that is no
    parameter comes back as the same object.
    """
    if not type_param_names or not recv_t.params:
        return t
    if len(recv_t.params) != len(type_param_names):
        return t
    sub_map = dict(zip(type_param_names, recv_t.params))

    def sub(tref: TypeRef) -> TypeRef:
        """Does:    rewrites one TypeRef, replacing a type-parameter name with its bound
                 TypeRef in `sub_map` and recursing into its arguments.
        When:    _substitute_type_params, on the declared type, then on each argument.
        Expects: tref: a TypeRef.
        Returns: for a parameter, the bound type, the array / optional / fixed-dims / SSO
                 flags merged from both sides; for a type with arguments, a rebuilt type
                 keeping its storage-wrapper flags (SSO `T[N+]` / fixed `T[N]`); otherwise
                 `tref` itself.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Dropping the storage-wrapper flags rebuilt a parametric SSO field type (e.g.
        `CollisionNode[K,V,HASH][2+]`) as the bare element, mistyping the field reference as
        the value class instead of the array.
        """
        if tref.name in sub_map:
            replacement = sub_map[tref.name]
            return TypeRef(
                replacement.name,
                params=replacement.params,
                namespace=replacement.namespace,
                is_array=tref.is_array or replacement.is_array,
                is_optional=tref.is_optional or replacement.is_optional,
                fixed_dims=(tref.fixed_dims or getattr(replacement, "fixed_dims", None) or []),
                is_sso=(getattr(tref, "is_sso", False) or getattr(replacement, "is_sso", False)),
            )
        if tref.params:
            return TypeRef(
                tref.name,
                params=[sub(p) for p in tref.params],
                namespace=tref.namespace,
                is_array=tref.is_array,
                is_optional=tref.is_optional,
                # Preserve the storage-wrapper flags (SSO `T[N+]` / fixed `T[N]`) —
                # dropping them rebuilt a parametric SSO field type (e.g.
                # `CollisionNode[K,V,HASH][2+]`) as the bare element, mistyping the
                # field reference as the value class instead of the array.
                fixed_dims=(tref.fixed_dims or []),
                is_sso=getattr(tref, "is_sso", False),
            )
        return tref

    return sub(t)
