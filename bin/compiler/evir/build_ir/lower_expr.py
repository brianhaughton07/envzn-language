# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/lower_expr.py — ExprLoweringMixin: expression lowering
# (literals, refs, calls, indexing, operators, conversions).
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import dataclasses
from typing import ClassVar

from compiler.common import literal_types
from compiler.common import primitives
from compiler.common import operator_plan as oplan
from compiler.common.ces import CompilerInvariantError
from compiler.common.ast_nodes import TypeRef as _AstTypeRef
from compiler.common.ast_nodes import VarRef as _AstVarRef
from compiler.common.type_reading import head_name, head_of, is_dynamic_array
from compiler.evir.build_ir import literal_counters

from .. import nodes as ir
from ..ir_walker import iter_nodes
from compiler.common.resolved_type import (
    TEMPLATE_MODULE,
    Dim,
    RefShape,
    TypeId,
    TypeKind,
    ValueShape,
    array_of,
    ndarray_of,
    reference_to,
)
from .errors import IrBuildError
from .index_guards import guard, guarded_array
from .lambda_captures import lambda_captures
from .support import _PIPE_SLOT_KIND, _STATUS_KIND, _container_kind, _span
from compiler.common.type_resolution import resolve_typeref
from compiler.common.supertype_edges import class_parent_ref, qualified_edge_name


def _authored_zero(src=None):
    """Does:    builds the `IntLit(0)` build_ir writes for itself: the real or imaginary part a
             complex literal left out.
    When:    _lower_ComplexLit, for a missing real part; builder._widen_into_complex, for the
             imaginary 0 of a widened real.
    Expects: src: the expression whose missing part the zero fills; the zero takes its
             position.
    Returns: a new IntLit of value 0, positioned like `src`, marked `authored_after_typing`.
    Mutates: nothing; only the new node is marked.
    Fails:   never.
    Errors:  never.

    Marked `authored_after_typing` so `_literal_type` counts it as AUTHORED (the author
    decided its type) rather than as a fallback (nobody decided).
    `hotloop_diagnostics._affine_offset` marks its own synthesized zero the same way.
    """
    from compiler.common.ast_nodes import IntLit as _IntLit
    from compiler.common.spans import stamp_like

    node = stamp_like(_IntLit(value=0), src)
    node.authored_after_typing = True
    return node


# The value-class-backed primitives whose literals decompose/widen into a
# backing VALUE_CLASS ctor at every widen-in site (var init, assignment, arg,
# return). The arg path opts into this funnel explicitly.
# Derived — the VALUE-CLASS-BACKED primitives, which is exactly what the
# hand-written `{number, complex, decimal128}` enumerated. `primitives`
# already answers this per type via `is_value_class_backed`.
_WIDEN_IN_PRIMS: frozenset = frozenset(
    p.name for p in primitives.all_active() if primitives.is_value_class_backed(p.name)
)


class ExprLoweringMixin:
    # operators --------------------------------------------------------------
    _CMP_OPS = frozenset(
        {"==", "!=", "<", ">", "<=", ">=", "AND", "OR", "BEQUALS", "BNEQUALS", "≈", "≉"}
    )
    # ≈/≉ operator-default tolerance (Number.isClose). rtol ≈ √machine-eps
    # (Julia isapprox convention); a small absolute floor so compare-to-zero
    # works. Tunable before ship.
    _APPROX_RTOL = 1.5e-8
    _APPROX_ATOL = 1.0e-12
    # number operator → backing Number value-class method. Equality (1d) →
    # equals() (`!=` negated); arithmetic (1e) → the operator-mangled methods the
    # parser emits for `operator +/-/*/~//^` on Number. `≈`/`≉` (1f) join later.
    _NUMBER_OP_METHOD: ClassVar[dict[str, str]] = {
        "==": "equals",
        "!=": "equals",
        "<": "isLessThan",
        ">": "isLessThan",
        "<=": "isLessThanOrEqual",
        ">=": "isLessThanOrEqual",
        "+": "__op_plus__",
        "-": "__op_minus__",
        "*": "__op_times__",
        "/": "__op_divide__",
        "~/": "__op_floordiv__",
        "^": "__op_power__",
    }
    # Ordering ops whose operands SWAP: `a > b` is `b.isLessThan(a)` and
    # `a >= b` is `b.isLessThanOrEqual(a)`. Two canonical methods cover four
    # operators this way.
    #
    # SWAP, NEVER NEGATE — and that is a correctness rule, not a style one. The
    # obvious derivation `a >= b` == `NOT a.isLessThan(b)` is WRONG on the float
    # arm: against a NaN every comparison must answer FALSE (what `float64`
    # itself answers), and negating turns that into TRUE. Swapping is symmetric
    # in NaN's falsity, so it stays correct. See Number.isLessThan's header.
    _NUMBER_OP_SWAP = frozenset({">", ">="})
    # The number ops yielding a boolean rather than another `number`.
    _NUMBER_BOOL_OPS = frozenset({"==", "!=", "<", ">", "<=", ">="})
    # decimal128 operator → backing Decimal128 value-class method. Arithmetic
    # routes to the op-mangled methods; `==`/`!=` are NOT here — they use the
    # synthesized C++ `operator==` (delegates to equals()). Ordering is not built yet.
    _DECIMAL_OP_METHOD: ClassVar[dict[str, str]] = {
        "+": "__op_plus__",
        "-": "__op_minus__",
        "*": "__op_times__",
        "/": "__op_divide__",
    }
    # decimal128 comparison → (method, swap operands, negate result).
    _DECIMAL_COMPARE: ClassVar[dict[str, tuple[str, bool, bool]]] = {
        "==": ("equals", False, False),
        "!=": ("equals", False, True),
        "<": ("isLessThan", False, False),
        ">": ("isLessThan", True, False),
        "<=": ("isLessThan", True, True),
        ">=": ("isLessThan", False, True),
    }
    # complex operator → backing Complex value-class method. Arithmetic (2c) →
    # the operator-mangled methods; `==`/`!=` → equals(). NO ordering: `< > <= >=`
    # are absent here on purpose — complex has no order and the analyzer rejects
    # them. A real/number operand widens into complex first (mixed `complex + 3`).
    _COMPLEX_OP_METHOD: ClassVar[dict[str, str]] = {
        "==": "equals",
        "!=": "equals",
        "+": "__op_plus__",
        "-": "__op_minus__",
        "*": "__op_times__",
        "/": "__op_divide__",
        "^": "__op_power__",
    }

    # ── literals: STAMP ONCE ────────────────────────────────────────────────
    # The analyzer decides a literal's type; this phase TRANSPORTS it. Re-deriving
    # a type from the value's magnitude (`42` → int32 while the analyzer said int64)
    # would make two authorities, and the later one would land in the IR and the
    # `.evir` sidecar. So every literal lowerer asks the same three questions in the
    # same order:
    #   1. an explicit slot handed down by the caller (`ctx`) wins WHEN THE
    #      VALUE FITS IT — it is the developer's own statement of width, and
    #      `literal_types.ctx_type` is the one fit test (the analyzer asks it
    #      the same question). A slot the value cannot fit never wins: `char8
    #      bad = 'ç'` stamped char8 emitted `u8'ç'`, which clang refuses —
    #      the same "narrower than itself" failure as an over-wide int32
    #      literal, pinned by negatives/charLiteralOverflowsUnit;
    #   2. else the analyzer's stamp in `expr_types` is transported as-is;
    #   3. else the node is a HOLE — synthesized after analysis, or under a
    #      node the analyzer never recursed into (StatusLit.msg) — and it takes
    #      `literal_types.default_type`, COUNTED in `literal_counters`. A hole
    #      is "nobody decided", never "the ladder's turn".
    def _lit(self, name):
        """Does:    resolves a type name, as written in source, to its ResolvedType in the current
                 scope.
        When:    wherever build_ir stamps a fixed type (`String`, `boolean`, `int64`, `Complex`):
                 the lowerers in this file, builder, lower_stmt, type_inference, debug_dump, and
                 tests.
        Expects: name: a type name: a primitive, a class, or a type parameter in scope.
        Returns: resolve_typeref's ResolvedType, read with the current type parameters and
                 constant owner.
        Mutates: nothing.
        Fails:   a name no table classifies resolves as a type parameter (resolve_typeref's
                 non-strict rule).
        Errors:  never.
        """
        return resolve_typeref(
            _AstTypeRef(name), self.u, type_params=self._type_params, const_owner=self._const_owner
        )

    def _literal_type(self, e, ctx):
        """Does:    picks one literal node's type by the stamp-once rule: the slot, else the
                 analyzer's stamp, else the literal's default.
        When:    _lower_IntLit, _lower_BinaryLit, _lower_FloatLit and _lower_CharLit.
        Expects: e: the literal AST node. ctx: the slot type the caller hands down, or None.
        Returns: `ctx`, when it is a primitive the value fits (literal_types.ctx_type); else the
                 analyzer's stamp, read by its head, when it is known and has no type arguments;
                 else the type literal_types.default_type names for the literal.
        Mutates: literal_counters (count_stamped, count_authored or count_fallback); on a
                 fallback, also self._literal_fallbacks.
        Fails:   never; a node with no stamp takes its default type, counted as AUTHORED when it
                 is marked `authored_after_typing` and as a fallback otherwise.
        Errors:  never.
        """
        if ctx is not None and ctx.kind is TypeKind.PRIMITIVE:
            slot_name = getattr(getattr(ctx, "decl", None), "name", None)
            if slot_name and literal_types.ctx_type(e, slot_name) == slot_name:
                return ctx
        # The analyzer's stamp names the literal's type by its HEAD: a literal that
        # adopted a partner typed `MUTABLE REFERENCE float64` is a float64, as the
        # stamp's name reads.
        stamped = head_of(self.resolved_type_of(e))
        if stamped is not None and stamped.kind is not TypeKind.UNKNOWN and not stamped.args:
            literal_counters.count_stamped()
            return stamped
        if getattr(e, "authored_after_typing", False):
            # A node written AFTER expr_typing ran — by this phase (the `0` a
            # complex literal's missing part stands for) or by a later analyzer
            # pass (`hotloop_diagnostics`' affine offset for a bare `i`) — was
            # never the analyzer's walk's to stamp: its author decided, and
            # `default_type` is that decision spelled once. Counted as AUTHORED,
            # not as a fallback: a fallback is "nobody decided".
            literal_counters.count_authored()
            return self._lit(literal_types.default_type(e))
        literal_counters.count_fallback(e)
        self._literal_fallbacks += 1
        return self._lit(literal_types.default_type(e))

    def _lower_StringLit(self, e, ctx=None):
        """Does:    lowers a string literal.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a StringLit. ctx: unused.
        Returns: an IrStringLit typed `String`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return ir.IrStringLit(value=e.value, type=self._lit("String"), span=_span(e))

    # The widest integer the C++ backend can spell: an IrIntLit past these is
    # `integer literal is too large to be represented in any integer type`.
    _INT128_MIN: ClassVar[int] = -(1 << 127)
    _UINT128_MAX: ClassVar[int] = (1 << 128) - 1

    def _lower_IntLit(self, e, ctx=None):
        """Does:    lowers an integer literal, with the type _literal_type picks.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: an IntLit. ctx: the slot type, or None.
        Returns: an IrIntLit keeping the literal's spelling (`fmt`, `digits`, `bits`); an
                 IrFloatLit instead when the type is a float primitive and the value lies outside
                 `_INT128_MIN`..`_UINT128_MAX`, which no C++ integer type can spell.
        Mutates: literal_counters, through _literal_type.
        Fails:   never.
        Errors:  never.
        """
        t = self._literal_type(e, ctx)
        # An integer literal the analyzer stamped FLOAT (a float slot, or the
        # float64 arm `number` gives a value past uint64) and too wide for any
        # integer type is transported as the float it is to become. Spelled as an
        # integer, `2^128` reached clang as a literal no integer type can hold.
        # The analyzer has already refused one past the float's finite range
        # (E1027), so `float()` here cannot overflow. Only the out-of-128-bit
        # values move: everything narrower keeps its integer spelling and its
        # emit is byte-identical.
        tp = (
            primitives.get(t.decl.name)
            if t is not None and t.kind is TypeKind.PRIMITIVE and t.decl is not None
            else None
        )
        if (
            tp is not None
            and tp.kind == "float"
            and not (self._INT128_MIN <= int(e.value) <= self._UINT128_MAX)
        ):
            return ir.IrFloatLit(value=float(e.value), type=t, span=_span(e))
        return ir.IrIntLit(
            value=e.value,
            type=t,
            span=_span(e),
            fmt=getattr(e, "fmt", ""),
            digits=getattr(e, "digits", ""),
            bits=getattr(e, "bits", 0),
        )

    def _lower_BinaryLit(self, e, ctx=None):
        """Does:    lowers a binary literal, keeping its spelling as the node kind.
        When:    lower_expr, through _EXPR_DISPATCH (BinaryLit has its own row).
        Expects: e: a BinaryLit. ctx: the slot type, or None.
        Returns: an IrBinaryLit with `fmt`, `digits` and `bits`, typed by _literal_type.
        Mutates: literal_counters, through _literal_type.
        Fails:   never.
        Errors:  never.
        """
        # Same rule, its own node: the spelling survives into the IR as the node
        # kind, and the type is whatever the analyzer decided.
        return ir.IrBinaryLit(
            value=e.value,
            type=self._literal_type(e, ctx),
            span=_span(e),
            fmt=e.fmt,
            digits=e.digits,
            bits=e.bits,
        )

    def _lower_FloatLit(self, e, ctx=None):
        """Does:    lowers a float literal.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a FloatLit. ctx: the slot type, or None.
        Returns: an IrFloatLit typed by _literal_type.
        Mutates: literal_counters, through _literal_type.
        Fails:   never.
        Errors:  never.
        """
        return ir.IrFloatLit(value=e.value, type=self._literal_type(e, ctx), span=_span(e))

    def _lower_BoolLit(self, e, ctx=None):
        """Does:    lowers TRUE or FALSE.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a BoolLit. ctx: unused.
        Returns: an IrBoolLit typed `boolean`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return ir.IrBoolLit(value=e.value, type=self._lit("boolean"), span=_span(e))

    def _lower_CharLit(self, e, ctx=None):
        """Does:    lowers a character literal at the width the analyzer resolved.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a CharLit. ctx: the slot type, or None.
        Returns: an IrCharLit typed by _literal_type (char8 in a char8 slot, char32 against a
                 char32 parameter); the emitter picks the C++ literal prefix from that type.
        Mutates: literal_counters, through _literal_type.
        Fails:   never.
        Errors:  never.
        """
        # The width the analyzer resolved (char8 in a char8 slot, char32 against
        # a char32 param) — the emitter picks the C++ literal prefix from it, so
        # a flat char32 would mean `U'a'` written into a `char8_t`.
        return ir.IrCharLit(value=e.value, type=self._literal_type(e, ctx), span=_span(e))

    def _lower_ComplexLit(self, e, ctx=None):
        """Does:    lowers a complex literal `real +|- coeff im` to
                 `CREATE Complex(number(real or 0), number(+-coeff))`.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a ComplexLit; its real part may be None. ctx: unused.
        Returns: an IrCreate of `Complex` whose two arguments are the parts lowered in a `number`
                 context, and whose init_params name Complex's INIT. A missing real part is an
                 _authored_zero; a `-` before the imaginary term negates a literal coefficient.
        Mutates: nothing; the negated coefficient is a copy that keeps the node kind and `nid`.
        Fails:   never.
        Errors:  none of its own; an error lowering a part propagates.
        """
        # `real +|- coeff im` → `Complex(number(real or 0), number(±coeff))`. Each
        # component widens into a `number` via the Stage-1 widen-into-number path
        # (number ctx), so the int/float subtype of each is recorded. A `-` before
        # the imaginary term negates its (literal) coefficient.
        from dataclasses import replace as _replace
        from compiler.common.ast_nodes import INTEGER_LITERALS as _INTEGER_LITERALS
        from compiler.common.ast_nodes import FloatLit as _FloatLit

        num_ctx = self._lit("number")
        real_ast = e.real if e.real is not None else _authored_zero(e)
        imag_ast = e.imag
        if e.imag_negated and isinstance(imag_ast, (*_INTEGER_LITERALS, _FloatLit)):
            # `replace`, not a fresh node: the coefficient keeps its node KIND (a
            # `0x10im` stays a BinaryLit) and its `nid`, so the analyzer's stamp
            # still reaches `_literal_type` instead of counting as a fallback.
            imag_ast = _replace(imag_ast, value=-imag_ast.value)
        re = self.lower_expr(real_ast, num_ctx)
        im = self.lower_expr(imag_ast, num_ctx)
        ccls = self._lit("Complex")
        return ir.IrCreate(
            cls=ccls.decl,
            type_args=(),
            args=(re, im),
            type=ccls,
            span=_span(e),
            init_params=self._complex_init_params(),
        )

    def _lower_EmptyLit(self, e, ctx=None):
        """Does:    lowers EMPTY, which takes its type from the slot it fills.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: an EmptyLit. ctx: the slot type, or None.
        Returns: an IrEmpty typed `ctx`.
        Mutates: nothing.
        Fails:   with no slot (`ctx` None) the node has no type; lower_expr's total guard then
                 raises IrBuildError.
        Errors:  never.
        """
        # EMPTY zero-inits the contextual slot — its type is `ctx`, never its own
        # (the analyzer leaves `?`). A bare EMPTY with no slot context is an
        # IrBuildError (the total guard), as it must be.
        return ir.IrEmpty(type=ctx, span=_span(e))

    def _lower_NoneLit(self, e, ctx=None):
        """Does:    lowers a NoneLit, which takes its type from the slot it fills.
        When:    lower_expr, which dispatches a NoneLit before any widen-in.
        Expects: e: a NoneLit. ctx: the slot type, or None.
        Returns: an IrNone typed `ctx`.
        Mutates: nothing.
        Fails:   with no slot (`ctx` None) the node has no type; lower_expr's total guard then
                 raises IrBuildError.
        Errors:  never.
        """
        return ir.IrNone(type=ctx, span=_span(e))

    # references / access ----------------------------------------------------
    def _lower_VarRef(self, e, ctx=None):
        """Does:    lowers a name read to an IrVarRef with its binding, owner and type.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a VarRef. ctx: the slot type, used when the analyzer left the read unknown.
        Returns: an IrVarRef named by the joined spelling (`Json::Codec`). A FOREIGN BIND
                 constant no local or parameter shadows is bound CONSTANT, names its module,
                 carries the symbol `_ev_fbc_<name>`, and takes its declared type when nothing
                 else types it. `flipped_handle` is set for a local read after its `=@` (the L-8
                 mode flip).
        Mutates: nothing.
        Fails:   the type is None when _resolve_varref, the analyzer, `ctx` and the foreign
                 constants all leave it open; lower_expr then raises IrBuildError.
        Errors:  none of its own; an error in _resolve_varref propagates.
        """
        # The reference as written — `Json::Codec` for a qualified one, whose
        # qualifier the parser stores apart; the IR keeps the joined spelling.
        name = e.qualified_name
        binding, owner, t = self._resolve_varref(name)
        # FOREIGN BIND CONSTANT (`INT64_MIN`, `O_RDONLY`, …) — a bare VarRef naming
        # a top-of-file foreign constant that no local or parameter shadows. Its
        # binding is CONSTANT whether or not the analyzer typed the read: it used
        # to be decided only when the type was missing, so the same name came out
        # LOCAL wherever expr_types happened to carry it.
        fct = (
            self._foreign_constants.get(name)
            if (
                binding is ir.Binding.LOCAL and name not in self._scope and name not in self._params
            )
            else None
        )
        if fct is not None:
            binding = ir.Binding.CONSTANT
        if t is None:  # class-name / unseeded ref
            t = self._etype(e, ctx)
        if t is None and fct is not None:
            t = fct  # its declared type
        # A file-scope constant has no owner class, so it names its module.
        module = (
            self._foreign_constant_modules.get(name)
            if binding is ir.Binding.CONSTANT and owner is None
            else None
        )
        # L-8 mode flip: a read after the `=@` reads the borrowed handle.
        flipped = name in getattr(self, "_flipped_locals", ())
        # An owner-less CONSTANT is a FOREIGN BIND constant: reached by its symbol.
        symbol = f"_ev_fbc_{name}" if binding is ir.Binding.CONSTANT and owner is None else None
        return ir.IrVarRef(
            name=name,
            binding=binding,
            owner=owner,
            module=module,
            type=t,
            flipped_handle=flipped,
            symbol=symbol,
            span=_span(e),
        )

    def _lower_SelfRef(self, e, ctx=None):
        """Does:    lowers a read of the receiver.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a SelfRef. ctx: unused.
        Returns: an IrSelf typed as the current class, or as the analyzer typed the node when no
                 class is being lowered.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return ir.IrSelf(type=self._self_type or self._etype(e), span=_span(e))

    def _constant_in_chain(self, cls_name, name):
        """Does:    finds the class CONSTANT `name` on `cls_name` or the nearest ancestor that
                 declares it, walking the EXTENDS chain as _field_type_in_chain does.
        When:    _lower_FieldAccess, for a CONSTANT read through an instance.
        Expects: cls_name: a class name. name: the member name.
        Returns: (the declaring class's TypeId, the constant's ResolvedType); None when no
                 class on the chain declares a CONSTANT of that name.
        Mutates: nothing.
        Fails:   returns None for an unknown class; an EXTENDS cycle ends the walk.
        Errors:  never.
        """
        seen = set()
        current = cls_name
        while current and current not in seen:
            seen.add(current)
            consts = self._class_constants.get(current)
            if consts is not None and name in consts:
                return self.u.type_id(current), consts[name]
            ci = self.u.class_of(current)
            current = ci.extends.name if (ci is not None and ci.extends is not None) else None
        return None

    def _lower_FieldAccess(self, e, ctx=None):
        """Does:    lowers `obj.field`, deciding first whether it is a field read at all.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a FieldAccess. ctx: unused.
        Returns: `Class.CONST`: an IrVarRef CONSTANT owned by the class (symbol `_ev_fbc_<NAME>`
                 for a FOREIGN BIND CONSTANT member). `Enum.CASE`: an IrVarRef ENUM_CASE named
                 `Enum::CASE`. `FOREIGN::CONST`: an IrVarRef CONSTANT with no owner and symbol
                 `_ev_fbc_<CONST>`. `.K`, a CONSTANT of the current class, and `h.K`, one of
                 the receiver's class or an ancestor when reaching the receiver is a pure read:
                 an IrVarRef CONSTANT owned by the declaring class, never a field read. `.value` on an enum: an IrCoerce
                 ENUM_TO_INT (I.K.viii). A shape query on a fixed array: its constant
                 (_fixed_shape). `.rank` / `.count` on a runtime `T[,]`: an IrCall of
                 NativeNdArray's method. Otherwise an IrFieldRead: typed as the
                 declared REFERENCE for a REFERENCE field; else as the analyzer typed it; else
                 int64 for `.length` / `.capacity` on an array, the C member's type on a
                 FOREIGN_TYPE, or the field's type found up the EXTENDS chain.
        Mutates: nothing.
        Fails:   the IrFieldRead's type is None when nothing types it; lower_expr then raises
                 IrBuildError.
        Errors:  none of its own; an error lowering the receiver propagates.
        """
        # `ClassName.CONST` → a CONSTANT reference (`Class::CONST`), NOT a field
        # read: the obj is a class NAME (not a value), so it can't be lowered as
        # an expression. Detect by (obj is a VarRef naming a class) + (field is a
        # CONSTANT on it). Covers regular classes AND singletons (Math.PI).
        if type(e.obj).__name__ == "VarRef":
            # the universe is keyed by BARE name; a qualified `Logger::LogLevel`
            # receiver resolves on its bare tail.
            bare = e.obj.qualified_name.split("::")[-1]
            consts = self._class_constants.get(e.obj.qualified_name) or self._class_constants.get(
                bare
            )
            if consts is not None and e.field in consts:
                bound_here = (
                    self._class_foreign_constants.get(e.obj.qualified_name)
                    or self._class_foreign_constants.get(bare)
                    or ()
                )
                # A `FOREIGN BIND CONSTANT` member is owned by its namespace like
                # any other constant; only its C++ spelling differs, because the
                # Envzn name is a C macro the preprocessor would rewrite. The
                # member was emitted as `_ev_fbc_<NAME>` inside the namespace
                # (`lower_field`), so the read carries that name as its `symbol`.
                symbol = f"_ev_fbc_{e.field}" if e.field in bound_here else None
                return ir.IrVarRef(
                    name=e.field,
                    binding=ir.Binding.CONSTANT,
                    owner=self.u.type_id(bare),
                    symbol=symbol,
                    type=consts[e.field],
                    span=_span(e),
                )
            # `EnumName.CASE` → an enum-case reference (`Enum::CASE`).
            ei = self.u.enum_of(e.obj.qualified_name) or self.u.enum_of(bare)
            if ei is not None and e.field in (ei.cases or ()):
                return ir.IrVarRef(
                    name=f"{bare}::{e.field}",
                    binding=ir.Binding.ENUM_CASE,
                    owner=self.u.type_id(bare),
                    type=self._lit(bare),
                    span=_span(e),
                )
            # `FOREIGN::CONST` → a FOREIGN BIND CONSTANT through the FOREIGN
            # pseudo-namespace (parsed FieldAccess(VarRef "FOREIGN", CONST)). NOT a
            # value access: classify CONSTANT with no owner so emit lowers it to the
            # generated `_ev_fbc_<CONST>` symbol — symmetric to the `FOREIGN::call(…)`
            # case in _lower_MethodCallExpr and to a bare foreign-constant VarRef.
            # The analyzer leaves the synthesized "FOREIGN" receiver untyped, so
            # lowering it as a value would trip the total-type guard.
            if e.obj.qualified_name == "FOREIGN":
                fct = self._foreign_constants.get(e.field)
                if fct is not None:
                    return ir.IrVarRef(
                        name=e.field,
                        binding=ir.Binding.CONSTANT,
                        owner=None,
                        type=fct,
                        span=_span(e),
                        module=self._foreign_constant_modules.get(e.field),
                        symbol=f"_ev_fbc_{e.field}",
                    )
        # `.K` — a CONSTANT of the current class read through self — is the same
        # binding as the bare `K` (`_resolve_varref`): a CONSTANT reference, not a
        # field read. A class CONSTANT is emitted as an `inline static const` VALUE,
        # never an owning handle, so reading it as a field (`_ev_lazy(this->K)`)
        # reached clang, and at an owning parameter it must be the copy
        # `normalize_constant_args` makes for a CONSTANT binding.
        if (
            type(e.obj).__name__ == "SelfRef"
            and e.field in getattr(self, "_const_field_names", ())
            and e.field in self._fields
        ):
            owner = self._self_type.decl if self._self_type else None
            return ir.IrVarRef(
                name=e.field,
                binding=ir.Binding.CONSTANT,
                owner=owner,
                type=self._fields.get(e.field),
                span=_span(e),
            )
        obj = self.lower_expr(e.obj)
        # `h.NAME` — a CONSTANT read through an instance is the constant of the class
        # that declares it (the receiver's class or an ancestor), the same binding as
        # `Holder.NAME`: a class CONSTANT is a static value, never an owning field, so a
        # field read of it (`_ev_lazy(h->NAME)`) reached clang. Only when reaching the
        # receiver is a pure read (names and field reads, nothing that can call or
        # panic), so dropping its evaluation changes nothing.
        _owner_head = obj.type.head if obj.type is not None else None
        _owner_decl = _owner_head.decl if _owner_head is not None else None
        _declared = self._constant_in_chain(_owner_decl.name, e.field) if _owner_decl else None
        if _declared is not None and all(
            isinstance(n, (ir.IrVarRef, ir.IrSelf, ir.IrFieldRead))
            for n in iter_nodes(obj)
            if isinstance(n, ir.IrExpr)
        ):
            _const_owner, _const_type = _declared
            return ir.IrVarRef(
                name=e.field,
                binding=ir.Binding.CONSTANT,
                owner=_const_owner,
                type=_const_type,
                span=_span(e),
            )
        # `e.value` — an enum's backing integer (I.K.viii(a)): the enum's own
        # integer as an `int32`, the ENUM_TO_INT crossing stated by the reader.
        _et = (
            obj.type.inner
            if obj.type is not None and obj.type.kind is TypeKind.REFERENCE and obj.type.args
            else obj.type
        )
        if e.field == "value" and _et is not None and _et.kind is TypeKind.ENUM:
            from compiler.common import coercion
            from compiler.evir.value_shape import classify_value_shape

            # The typer gave the read the enum's backing (I.K.viii(b)).
            node = ir.IrCoerce(
                value=obj, kind=coercion.CoerceKind.ENUM_TO_INT, type=self._etype(e), span=_span(e)
            )
            return dataclasses.replace(node, value_shape=classify_value_shape(node, self.u))
        # `.rank` / `.count` on a runtime-extent `T[,]` read NativeNdArray[T]'s own
        # `rank()` / `count()`: an instance call, so the instance carries them.
        _fft = self._fixed_array_type(obj.type)
        if _fft is not None and e.field in ("rank", "count", "length", "capacity"):
            _folded = self._fixed_shape(_fft, e.field, (), _span(e))
            if _folded is not None:
                return _folded
        if e.field in ("rank", "count"):
            _nd = self._native_array_owner(obj.type)
            _ot = (
                obj.type.inner
                if obj.type is not None and obj.type.kind is TypeKind.REFERENCE and obj.type.args
                else obj.type
            )
            if _nd is not None and _ot is not None and _ot.kind is TypeKind.NDARRAY:
                return ir.IrCall(
                    recv=obj,
                    kind=ir.CallKind.INSTANCE,
                    callee=self.method_id(_nd, e.field, ()),
                    args=(),
                    type=self._etype(e) or self._lit("int64"),
                    span=_span(e),
                )
        # REFERENCE field read: preserve the REFERENCE wrapper on the node so the
        # emitter derefs the raw pointer at the use site (`(*this->source).length()`,
        # `(*this->source)[i]`), even though the analyzer types the read as the
        # REFERENT (user code typechecks against the array). The field is a
        # `const T*`/`T*` at the C++ ABI — pointer-ness is load-bearing for emit.
        decl_t = None
        if obj.type is not None and obj.type.head is not None and obj.type.head.decl is not None:
            decl_t = self._field_type_in_chain(obj.type.head.decl.name, e.field)
        if decl_t is not None and decl_t.kind is TypeKind.REFERENCE:
            return ir.IrFieldRead(obj=obj, field=e.field, type=decl_t, span=_span(e))
        t = self._etype(e)
        if t is None and obj.type is not None:
            # `.length` / `.capacity` on any array-shaped receiver (T[], fixed
            # `T[N]`, or SSO) is int64 — the analyzer's check only accepts the dynamic
            # `is_array` form + String, so SSO/fixed receivers reach here.
            # Peel a REFERENCE wrapper — `.length` on a `REFERENCE char8[8+]`
            # (a `=@`-bound SSO/array reference) still targets the
            # underlying array accessor.
            ot = obj.type.inner if obj.type.kind is TypeKind.REFERENCE else obj.type
            if (
                e.field in ("length", "capacity")
                and ot is not None
                and ot.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY)
            ):
                t = self._lit("int64")
            elif ot is not None and ot.kind in (TypeKind.FOREIGN_CONCRETE, TypeKind.FOREIGN_OPAQUE):
                # FOREIGN_TYPE handle field read: the bound C-member's
                # declared type, from the foreign-type field index. Robust to a
                # SYNTHESIZED node (FINAL-inline copy) the analyzer never typed —
                # the analyzer's nid stash only covers the original source node.
                head = ot.head
                hn = head.decl.name if (head is not None and head.decl is not None) else None
                t = self._foreign_type_fields.get(hn, {}).get(e.field)
            else:
                # field type from the receiver class — walking the EXTENDS chain
                # so an INHERITED field resolves (e.g. `e.message` on a caught
                # `FileError` finds `INTERNAL char[] message` on the base `Error`).
                head = obj.type.head
                cn = head.decl.name if head.decl is not None else None
                t = self._field_type_in_chain(cn, e.field)
        return ir.IrFieldRead(obj=obj, field=e.field, type=t, span=_span(e))

    # calls ------------------------------------------------------------------
    def _lower_MethodCallExpr(self, e, ctx=None):
        """Does:    lowers a call `recv->m(args)` to an IrCall, deciding its CallKind here, where
                 the reason the receiver looks the way it does is known.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a MethodCallExpr. ctx: the slot type, used when the analyzer left the call
                 unknown.
        Returns: `FOREIGN::f(...)` naming a known bind: a FOREIGN IrCall typed by the bind's
                 RETURNS (`void` when it has none), a generic bind's own `T` read as the call's
                 type argument and borrowed when the bind returns a REFERENCE.
                 `SUPER->m(...)`: a SUPER IrCall on IrSelf against the class's direct parent.
                 `f(...)` on a LAMBDA parameter: a LAMBDA IrCall with no receiver.
                 `arr->clone()` on any array shape: what `DUPLICATE arr` lowers to. Otherwise
                 an IrCall of kind SINGLETON, NAMESPACE or QUALIFIED for a static owner,
                 NAMESPACE inside a CONVERSIONS host, SELF for an IrSelf receiver, else
                 INSTANCE. On that path a value-class-backed primitive's methods resolve on its
                 backing class, an array's on its native-array instance, a `WHEN x IS <Class>`
                 receiver's on <Class>; a fixed array's shape query folds to a
                 constant and its other methods run on a view of its cells; literal arguments
                 into value-class-backed parameters are widened and a `T...` tail is
                 packed; an AUTO clone() is typed as the concrete class.
        Mutates: nothing.
        Fails:   a call the analyzer left untyped keeps type None; lower_expr then raises
                 IrBuildError.
        Errors:  none of its own; an error lowering the receiver or an argument propagates.
        """
        # `FOREIGN::name(...)` — the receiver is the FOREIGN pseudo-namespace
        # (a VarRef "FOREIGN"), not a value. Resolve the call type from the
        # FOREIGN BIND registry (mirrors emitter._foreign_bind_by_name); a bind
        # with no RETURNS is a void call.
        if type(e.obj).__name__ == "VarRef" and e.obj.name == "FOREIGN":
            fd = self._foreign_binds.get(e.method)
            if fd is not None:
                rt = getattr(fd, "return_type", None)
                ftype = (
                    resolve_typeref(
                        rt, self.u, type_params=self._type_params, const_owner=self._const_owner
                    )
                    if rt is not None
                    else self._lit("void")
                )
                args = tuple(self.lower_expr(a) for a in (e.args or []))
                callee = self.method_id(None, e.method, tuple(a.type for a in args))
                # a generic bind's call names its `[T]`: in a template
                # instance's body T is already concrete
                targs = tuple(
                    resolve_typeref(
                        p, self.u, type_params=self._type_params, const_owner=self._const_owner
                    )
                    for p in (e.type_args or [])
                )
                fparams = list(getattr(fd, "type_params", None) or ())
                is_ref = bool(
                    getattr(fd, "returns_is_reference", False)
                    or getattr(fd, "returns_is_mutable_reference", False)
                )
                if rt is not None and rt.name in fparams and fparams.index(rt.name) < len(targs):
                    # the bind's own `T` returns as the call's `[T]`, or a borrow of it
                    ftype = targs[fparams.index(rt.name)]
                    if is_ref:
                        ftype = reference_to(
                            ftype,
                            RefShape.MUTABLE
                            if getattr(fd, "returns_is_mutable_reference", False)
                            else RefShape.IMMUT,
                        )
                return ir.IrCall(
                    recv=None,
                    kind=ir.CallKind.FOREIGN,
                    callee=callee,
                    args=args,
                    is_foreign=True,
                    returns_reference=is_ref,
                    type_args=targs,
                    type=ftype,
                    span=_span(e),
                )
        # `SUPER->method(args)` — the receiver is the SUPER pseudo-var (a
        # VarRef "__super__"), not a value. Lower to a qualified static call on
        # `this` against the enclosing class's DIRECT parent: recv is IrSelf and
        # is_super marks the emit to qualify by the parent class name. The child's
        # override calls its base version (`this->Parent::method(args)`). The
        # analyzer has already typed the call (against the parent chain) and
        # rejected a non-existent parent method (E6065), so this is known-legal.
        if type(e.obj).__name__ == "VarRef" and e.obj.name == "__super__":
            # The parent's id from its edge ref: its name without arguments (an
            # instance whole, a qualifier kept).
            parent_ref = class_parent_ref(self._cur_class) if self._cur_class is not None else None
            parent_tid = (
                self.u.type_id(qualified_edge_name(parent_ref)) if parent_ref is not None else None
            )
            args = tuple(self.lower_expr(a) for a in (e.args or []))
            callee = self.method_id(parent_tid, e.method, tuple(a.type for a in args), call=e)
            rtype = self._etype(e, ctx)
            return ir.IrCall(
                recv=ir.IrSelf(type=self._self_type, span=_span(e)),
                kind=ir.CallKind.SUPER,
                callee=callee,
                args=args,
                is_super=True,
                returns_reference=(
                    self._callee_returns_reference(parent_tid, e.method)
                    if parent_tid is not None
                    else False
                ),
                type=rtype,
                span=_span(e),
            )
        # A bare invoke of a LAMBDA-typed parameter — `f(5)` where `f` is a
        # `LAMBDA` param of the enclosing method (I.F.v). It parses as
        # MethodCallExpr(obj=SelfRef, method="f"), but it is NOT a self-method
        # call: lower it to a recv-None IrCall (owner None) so the emitter's
        # bare-call path emits `f(5)`, invoking the C++20 `auto` parameter direct.
        if type(e.obj).__name__ == "SelfRef":
            _pt = self._scope.get(e.method)
            if _pt is not None and _pt.kind is TypeKind.LAMBDA:
                args = tuple(self.lower_expr(a) for a in (e.args or []))
                callee = self.method_id(None, e.method, tuple(a.type for a in args))
                return ir.IrCall(
                    recv=None,
                    kind=ir.CallKind.LAMBDA,
                    callee=callee,
                    args=args,
                    is_lambda_call=True,
                    returns_reference=False,
                    type=self._etype(e, ctx),
                    span=_span(e),
                )
        # A call whose receiver is a bare class name (singleton / namespace) is a
        # static call: recv is None, the owner is that class.
        static_owner = self.recorded_static_owner(e)
        # KIND is decided HERE, in the branch that knows why the receiver looks
        # the way it does — see nodes.CallKind. After this point `(recv, owner)`
        # nullability is ambiguous and nothing downstream can recover the answer.
        if static_owner is not None:
            recv, owner = None, static_owner
            _bare = self.u.type_id(static_owner.name.rsplit("::", 1)[-1])
            kind = (
                ir.CallKind.SINGLETON
                if self.u.is_singleton(_bare)
                else ir.CallKind.NAMESPACE
                if self.u.is_namespace(_bare)
                else ir.CallKind.QUALIFIED
            )
        elif self._conv_host is not None and type(e.obj).__name__ == "SelfRef":
            # Implicit-self sibling-helper call inside a CONVERSIONS operator/helper
            # body. The host is a free-function namespace, not a class, so there is
            # no self: lower to an unqualified free call (recv None, owner = the
            # CONVERSIONS host).
            recv, owner = None, self._conv_host
            kind = ir.CallKind.NAMESPACE
        else:
            recv = self.lower_expr(e.obj)
            owner = recv.type.head.decl if recv.type is not None else None
            # A value-class-backed primitive (`number` -> `Number`, `complex`,
            # `decimal128`) resolves its methods against the backing class, as field
            # access (`_field_type_in_chain`) and operators already do. Without it the
            # owner was the primitive, which declares no methods, so `method_id` fell
            # back to an undeclared MethodId and the symbol read `number.kind(void)->
            # (void)` instead of `ENVZN:Number.kind(void)->(ENVZN:NumberKind)`
            _h = recv.type.head if recv.type is not None else None
            if _h is not None and _h.kind is TypeKind.PRIMITIVE and _h.backing is not None:
                owner = _h.backing
            _na = self._native_array_owner(recv.type)
            if _na is not None:
                owner = _na
            # A fixed array: its shape query is a constant; any other method is the
            # native array's, called on a view of the cells.
            # (`clone()` is its own route below: DUPLICATE, which views the cells too)
            _ft = self._fixed_array_type(recv.type) if e.method != "clone" else None
            if _ft is not None:
                if e.method in self._SHAPE_QUERIES:
                    _args = tuple(self.lower_expr(a) for a in (e.args or []))
                    _folded = self._fixed_shape(_ft, e.method, _args, _span(e))
                    if _folded is not None:
                        return _folded
                _vo = self._native_array_owner(self._runtime_form(_ft))
                if _vo is not None:
                    owner = _vo
                    recv = self._array_view(recv, mutable=self._method_writes(_vo, e.method))
            # An IrSelf receiver IS an implicit-self call — the same thing the
            # statement form spells as `recv=None`. Both stamp SELF, which is
            # what makes the two spellings one kind.
            kind = ir.CallKind.SELF if isinstance(recv, ir.IrSelf) else ir.CallKind.INSTANCE
            # `WHEN <value> IS <Class>` narrows the receiver to <Class> for
            # method resolution: a Class-specific method called on a value of
            # interface static type (e.g. `Path.toString()` on a Cloneable-typed
            # `c` from `original->clone()`) must resolve against the concrete
            # class, not the interface — otherwise the call is left untyped and
            # build_ir cannot lower it. The emit side narrows the
            # receiver with a runtime dynamic_cast.
            if type(e.obj).__name__ == "VarRef" and e.obj.name in self._tp_is_class:
                nt = resolve_typeref(
                    _AstTypeRef(self._tp_is_class[e.obj.name]),
                    self.u,
                    type_params=self._type_params,
                    const_owner=self._const_owner,
                )
                if nt is not None and nt.head is not None and nt.head.decl is not None:
                    owner = nt.head.decl
        # `arr->clone()` on any array shape is the array's deep copy, which is
        # what `DUPLICATE arr` lowers to. The C++ 1-D substrates have no `clone`
        # member (only the N-D ones do), so the method call reached clang as
        # `xs.clone()` — or, in a template instance over `A := int32[]`, as a
        # `Cloneable` dispatch — and was refused there after the analyzer passed it.
        _rt = getattr(recv, "type", None)
        if (
            e.method == "clone"
            and not e.args
            and _rt is not None
            and _rt.kind
            in (
                TypeKind.ARRAY,
                TypeKind.FIXED_ARRAY,
                TypeKind.SSO_ARRAY,
                TypeKind.NDARRAY,
                TypeKind.FIXED_NDARRAY,
            )
        ):
            from compiler.common.ast_nodes import DuplicateExpr as _Dup

            return self._lower_DuplicateExpr(_Dup(value=e.obj, line=getattr(e, "line", 0)), ctx)
        ast_args = list(e.args or [])
        args = tuple(self.lower_expr(a) for a in ast_args)
        arg_types = tuple(a.type for a in args)
        callee = self.substrate_method_id(
            owner, getattr(recv, "type", None), e.method, arg_types
        ) or self.method_id(owner, e.method, arg_types, call=e)
        # Widen a value-class-backed-primitive LITERAL arg
        # (number/complex/decimal128) into its param type via the decl-site
        # funnel. Args lower with ctx_type=None (for overload resolution), so
        # the funnel never fired on them and e.g. a `decimal128` literal reached
        # its slot as a bare `double` (no double->Decimal128). Post-resolution
        # (callee already picked from natural arg types), so widening can't
        # perturb the overload chosen.
        args = self._widen_call_args(callee, ast_args, args)
        args = self._pack_variadic_tail(owner, e.method, args)
        rtype = self._etype(e, ctx)
        # AUTO clone() returns the concrete class as a raw pointer (`Cls*`) — but
        # the analyzer types the no-RETURNS call as void/the Cloneable interface.
        # Force the concrete-class type so the binding site re-wraps the result
        # into the owning handle (`_ev_unique<Cls>(...)`).
        if owner is not None and e.method == "clone":
            md = (self._class_methods.get(owner.name, {}) or {}).get("clone")
            if md is not None and getattr(md, "is_auto", False):
                rtype = self._method_return_type(owner, e.method) or rtype
        return ir.IrCall(
            recv=recv,
            callee=callee,
            args=args,
            kind=kind,
            returns_reference=self._callee_returns_reference(owner, e.method),
            type_args=tuple(
                resolve_typeref(
                    p, self.u, type_params=self._type_params, const_owner=self._const_owner
                )
                for p in (e.type_args or [])
            ),
            type=rtype,
            span=_span(e),
        )

    # ── a fixed array's view ─────────────────────────────────────────────────────
    # A fixed `T[N]` / `T[M,N]` is C's own cells. What a method or operator on one
    # means is the native array's body, reached through an `IrArrayView` over the
    # cells; what its shape is, its type states, so a shape query is a constant.
    _SHAPE_QUERIES = frozenset(
        {"rank", "count", "length", "capacity", "dim", "stride", "isContiguous"}
    )

    @staticmethod
    def _fixed_array_type(t):
        """Does:    finds the fixed-array type of `t`, looking through a REFERENCE.
        When:    _lower_FieldAccess, _lower_MethodCallExpr, _lower_BinaryExpr, _array_view,
                 _view_call, _duplicate_of, and lower_stmt._copy_into_fixed.
        Expects: t: a ResolvedType, or None.
        Returns: the FIXED_ARRAY or FIXED_NDARRAY type; None for None and for every other kind.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if t is not None and t.kind is TypeKind.REFERENCE and t.args:
            t = t.args[0]
        if t is not None and t.kind in (TypeKind.FIXED_ARRAY, TypeKind.FIXED_NDARRAY):
            return t
        return None

    @staticmethod
    def _runtime_form(ft):
        """Does:    names the runtime array a fixed one is viewed as: `T[N]` is `T[]`, `T[M,N]` is
                 `T[,]`.
        When:    _array_view and _view_call, and wherever a view call's result type is needed
                 (_lower_MethodCallExpr, _lower_BinaryExpr, _duplicate_of,
                 lower_stmt._copy_into_fixed).
        Expects: ft: a FIXED_ARRAY or FIXED_NDARRAY type.
        Returns: an array of the element type for a FIXED_ARRAY; for anything else an N-D array
                 of the element type with one runtime extent per dimension.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if ft.kind is TypeKind.FIXED_ARRAY:
            return array_of(ft.inner)
        return ndarray_of(ft.inner, tuple(Dim() for _ in ft.dims))

    def _array_view(self, cells, mutable: bool = False):
        """Does:    presents a fixed array's cells as its runtime form, by reference.
        When:    _lower_MethodCallExpr, _lower_BinaryExpr, _view_call, and
                 lower_stmt._copy_into_fixed.
        Expects: cells: a lowered expression of fixed-array type (a REFERENCE to one is
                 accepted). mutable: True when the method called through the view writes.
        Returns: an IrArrayView over `cells`, typed `MUTABLE REFERENCE` (or `REFERENCE`) to the
                 runtime form, at the cells' span.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        rt = self._runtime_form(self._fixed_array_type(cells.type))
        return ir.IrArrayView(
            cells=cells,
            type=reference_to(rt, RefShape.MUTABLE if mutable else RefShape.IMMUT),
            span=cells.span,
        )

    def _method_writes(self, owner, name):
        """Does:    tests whether a class's method, found by name, is a MODIFY method.
        When:    _lower_MethodCallExpr and _view_call, choosing a mutable view of a fixed array.
        Expects: owner: the class's TypeId (its `name` keys _class_methods). name: the method's
                 name.
        Returns: True when the method is declared `is_modify`; False when it is not, or when the
                 class or the method is not in _class_methods.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        md = (self._class_methods.get(owner.name, {}) or {}).get(name)
        return bool(getattr(md, "is_modify", False))

    def _view_call(self, view_of, name, args, rtype, span):
        """Does:    builds `name(args)` on the native array a fixed array is viewed as.
        When:    _duplicate_of and builder.lower_expr (a view's `clone()`), and _lower_BinaryExpr
                 (a FIXED_ND_OPERATOR plan).
        Expects: view_of: a lowered expression of fixed-array type. name: the method. args: the
                 lowered arguments. rtype: the call's result type. span: the call's span.
        Returns: an INSTANCE IrCall on an IrArrayView of `view_of`, mutable when the method
                 writes; None when this program carries no instance of that native array.
        Mutates: nothing.
        Fails:   returns None when there is no native-array instance; the caller falls back.
        Errors:  never.
        """
        ft = self._fixed_array_type(view_of.type)
        owner = self._native_array_owner(self._runtime_form(ft))
        if owner is None:
            return None
        recv = self._array_view(view_of, mutable=self._method_writes(owner, name))
        return ir.IrCall(
            recv=recv,
            kind=ir.CallKind.INSTANCE,
            callee=self.method_id(owner, name, tuple(a.type for a in args)),
            args=tuple(args),
            type=rtype,
            span=span,
        )

    def _fixed_shape(self, ft, name, args, span):
        """Does:    folds a fixed array's shape query to the constant its type states.
        When:    _lower_FieldAccess and _lower_MethodCallExpr, for a query on a fixed array.
        Expects: ft: a FIXED_ARRAY or FIXED_NDARRAY type. name: the query. args: the lowered
                 arguments. span: the query's span.
        Returns: an int64 IrIntLit for `rank` and `count` (N-D), `length` and `capacity` (1-D),
                 and `dim(k)` / `stride(k)` for a literal `k` in range (N-D, stride being the
                 product of the extents before `k`); an IrBoolLit TRUE for `isContiguous` (N-D).
                 None for a CONSTANT-named extent, a computed or out-of-range axis, or a query
                 its kind does not answer: those are the instance's to answer.
        Mutates: nothing.
        Fails:   returns None when the shape is not known here.
        Errors:  never.
        """
        ext = [d.value for d in ft.dims]
        if not ext or any(v is None for v in ext):
            return None
        i64 = self._lit("int64")
        count = 1
        for v in ext:
            count *= v
        nd = ft.kind is TypeKind.FIXED_NDARRAY
        if not args:
            if nd and name == "rank":
                return ir.IrIntLit(value=len(ext), type=i64, span=span)
            if (nd and name == "count") or (not nd and name in ("length", "capacity")):
                return ir.IrIntLit(value=count, type=i64, span=span)
            if nd and name == "isContiguous":
                return ir.IrBoolLit(value=True, type=self._lit("boolean"), span=span)
        if (
            nd
            and name in ("dim", "stride")
            and len(args) == 1
            and isinstance(args[0], ir.IrIntLit)
            and 0 <= args[0].value < len(ext)
        ):
            k = args[0].value
            if name == "dim":
                return ir.IrIntLit(value=ext[k], type=i64, span=span)
            stride = 1
            for v in ext[:k]:
                stride *= v
            return ir.IrIntLit(value=stride, type=i64, span=span)
        return None

    def _native_array_owner(self, t):
        """Does:    names the native-array class a call on an array is a call of:
                 `NativeArray[elem]` for a 1-D or SSO array, `NativeNdArray[elem]` for a
                 runtime-extent `T[,]`, so the call's parameters and argument passing are
                 that class's own.
        When:    _lower_FieldAccess, _lower_MethodCallExpr, _lower_BinaryExpr, _view_call, and
                 lower_stmt (_copy_into_fixed, _extent_of).
        Expects: t: a ResolvedType, or None; a REFERENCE is looked through.
        Returns: the TypeId of the instance `ENVZN:<head>[<elem>]` when this program carries it;
                 else of the template `NativeArray` / `NativeNdArray` when the program carries
                 that (a generic body's `T[]`, whose calls are the template's own); else
                 None. None for every other kind: a fixed
                 `T[M,N]` is C cells.
        Mutates: nothing.
        Fails:   returns None when there is no such class in this program.
        Errors:  never.
        """
        if t is None:
            return None
        if t.kind is TypeKind.REFERENCE and t.args:
            t = t.inner
        if t is None:
            return None
        from compiler.common.method_symbol import type_symbol

        if t.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY):
            head = "NativeArray"
        elif t.kind is TypeKind.NDARRAY:
            head = "NativeNdArray"
        else:
            return None
        sym = f"ENVZN:{head}[{type_symbol(t.inner)}]"
        if sym in self._class_methods:
            return self.u.type_id(sym)
        # A generic body's array (`T[]` inside `Array[T]`) has no instance: its calls
        # are the template's own methods, as a call on `Array[T]` there names `Array`
        # (with the element `T` as owner, the call would have no symbol). The
        # instance's own lowering names the instance.
        if head in self._class_methods:
            return self.u.type_id(head)
        return None

    def _pack_variadic_tail(self, owner, method_name, args):
        """Does:    packs a call's trailing arguments into the one array a `T...` parameter
                 receives.
        When:    _lower_MethodCallExpr, after the arguments are widened.
        Expects: owner: the callee's class TypeId, or None. method_name: the method, found by
                 name in _class_methods. args: the lowered arguments.
        Returns: `args` with the tail replaced by one IrArrayLit typed `T[]`. `args` unchanged
                 when there is no owner or method, the last parameter is not variadic or is
                 `opaque...`, there are fewer arguments than fixed parameters, or the one
                 trailing argument is already an array (a forwarded pack).
        Mutates: nothing.
        Fails:   leaves `args` as they are in each case above.
        Errors:  never.

        The callee's body reads the parameter as that array; a backend passes the literal as the
        array parameter, so no backend packs. `opaque...` keeps its own packing until it
        retires.
        """
        if owner is None:
            return args
        m = (self._class_methods.get(owner.name, {}) or {}).get(method_name)
        params = list(getattr(m, "params", None) or []) if m is not None else []
        if not params or not getattr(params[-1], "variadic", False):
            return args
        pt = getattr(params[-1], "type", None)
        if pt is None or getattr(pt, "name", None) == "opaque":
            return args
        fixed = len(params) - 1
        if len(args) < fixed:
            return args
        if len(args) == fixed + 1:
            at = getattr(args[fixed], "type", None)
            at = at.inner if (at is not None and at.kind is TypeKind.REFERENCE) else at
            if at is not None and at.kind is TypeKind.ARRAY:
                return args  # a forwarded pack: already the array
        arr_t = resolve_typeref(
            dataclasses.replace(pt, is_array=True),
            self.u,
            type_params=self._type_params,
            const_owner=self._const_owner,
        )
        pack = ir.IrArrayLit(
            elements=tuple(args[fixed:]),
            type=arr_t,
            span=(args[fixed].span if len(args) > fixed else ir.Span()),
        )
        return tuple(args[:fixed]) + (pack,)

    def _widen_call_args(self, callee, ast_args, args):
        """Does:    re-lowers each argument whose parameter is a value-class-backed primitive
                 (`number`, `complex`, `decimal128`) in that parameter's type, so the widen-in
                 funnel the declaration site uses fires.
        When:    _lower_MethodCallExpr, after the callee is chosen.
        Expects: callee: the chosen overload's MethodId, or None. ast_args: the call's argument
                 AST nodes. args: the same arguments, already lowered with no context.
        Returns: `args` with each such argument replaced by its widened lowering; `args` itself
                 when the callee is None or its parameters were not declared, the arity differs,
                 or nothing changed.
        Mutates: nothing of its own; re-lowering an argument runs lower_expr on it a second
                 time, so a literal there is counted again in literal_counters.
        Fails:   leaves `args` unchanged in the cases above.
        Errors:  none of its own; an error re-lowering an argument propagates.

        Args flow through `lower_expr` with `ctx_type=None` during their first lowering (needed
        for overload resolution), so the number/complex/decimal128 widen-in never fired on them:
        a `decimal128`/`number` literal reached its param slot as a bare scalar (no
        `double`->`Decimal128`, ambiguous `int`->`Number`).

        Params are the CHOSEN overload's (`callee`, from the analyzer's recorded resolution),
        never a by-name lookup: `take(boolean)` beside `take(number)` read the first-declared
        `boolean` and left `take(1)` unwidened. An array or REFERENCE parameter (a borrow, never
        a widen-in target) is not a PRIMITIVE, so its argument is left as it is.
        """
        if callee is None or not callee.params_declared:
            return args
        params = callee.params
        if not params or len(params) != len(ast_args):
            return args
        out = None
        for i, (pt, ast_a) in enumerate(zip(params, ast_args)):
            if (
                pt is None
                or pt.kind is not TypeKind.PRIMITIVE
                or pt.decl is None
                or pt.decl.name not in _WIDEN_IN_PRIMS
            ):
                continue
            widened = self.lower_expr(ast_a, pt)
            if widened is not args[i]:
                if out is None:
                    out = list(args)
                out[i] = widened
        return tuple(out) if out is not None else args

    def _lower_OpaqueReceiver(self, e, ctx=None):
        """Does:    refuses an OpaqueReceiver lowered as a value.
        When:    lower_expr, through _EXPR_DISPATCH; an OpaqueReceiver only ever appears as a
                 call's receiver, so reaching here is a compiler bug.
        Expects: e: an OpaqueReceiver. ctx: unused.
        Returns: nothing; it always raises.
        Mutates: nothing.
        Fails:   never returns.
        Errors:  IrBuildError, always.
        """
        # OpaqueReceiver only ever appears as MethodCallExpr.obj (folded into
        # IrOpaqueOp above); it is never lowered as a standalone value.
        raise IrBuildError("OpaqueReceiver is only valid as a call receiver")

    def _lower_CreateExpr(self, e, ctx=None):
        """Does:    lowers `CREATE Cls(args)`, the `CREATE(args)` shortcut, and the array copy
                 `CREATE(source)`.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a CreateExpr. ctx: the slot type, which names the class of a shortcut.
        Returns: a format object: _lower_format_object's IrFormatObject. `CREATE(source)` from an
                 array: the native array's copy, as `DUPLICATE source`. Otherwise an IrCreate:
                 the class as written (a type parameter in scope gets a `<template>` TypeId) or,
                 for a shortcut, the head of `ctx` in preference to the analyzer's type; each
                 argument lowered in the context slot_ctx picks; a value-class-backed primitive
                 constructed by its backing class (`Number`, `Decimal128`); init_params the
                 analyzer's chosen INIT.
        Mutates: nothing.
        Fails:   a shortcut with no `ctx` and no analyzer type has no class and no type;
                 lower_expr then raises IrBuildError.
        Errors:  none of its own; an error lowering an argument propagates.
        """
        if getattr(e, "format_object", False):
            return self._lower_format_object(e)
        # `CREATE(args)` shortcut: the class identity comes from the declared LHS
        # (ctx) — the LHS-CreateExpr inference. Otherwise from the
        # written class name.
        own_t = self._etype(e, ctx)
        if not e.class_name and len(e.args or []) == 1:
            # `CREATE(source)`, an array from an array: the native array's copy, which
            # DUPLICATEs each element — `DUPLICATE source`.
            source = self.lower_expr(e.args[0])
            st = getattr(source, "type", None)
            if st is not None and st.kind is TypeKind.REFERENCE:
                st = st.inner
            if st is not None and st.kind in (
                TypeKind.ARRAY,
                TypeKind.SSO_ARRAY,
                TypeKind.FIXED_ARRAY,
            ):
                return self._duplicate_of(source, own_t, _span(e))
        if e.class_name:
            name, ns = e.class_name, e.class_namespace
            # `CREATE T()` with `T` a type parameter in scope: the id names the
            # parameter, not a declared class, so it carries `<template>` — a
            # universe lookup by name would find nothing and leave it blank (E9061).
            cls = (
                TypeId(name, None, TEMPLATE_MODULE)
                if ns is None and name in self._type_params
                else self.u.type_id(name, ns)
            )
            type_args = tuple(
                resolve_typeref(
                    p, self.u, type_params=self._type_params, const_owner=self._const_owner
                )
                for p in (e.type_args or [])
            )
        else:
            # was_shortcut — a bare `CREATE(args)` has NO intrinsic type; its
            # identity comes ENTIRELY from the contextual LHS type. Prefer `ctx`
            # over the analyzer's type: in the assignment form (`arr = CREATE(n)`,
            # no annotation) the analyzer mis-types the shortcut as the ELEMENT
            # (`char8` for `char8[]`), which emits `arr = char8(n)` — clang
            # rejects it. The declaration form's `ctx` is the declared
            # type, so this is identical there (no churn).
            if ctx is not None:
                own_t = ctx
            head = own_t.head if own_t is not None else None
            cls = head.decl if head is not None else None
            type_args = head.args if head is not None else ()
        # An `EMPTY` argument has no type of its own: it takes the chosen INIT's
        # parameter type, as `EMPTY` does from any slot. Without it the NONE was
        # untyped and lowered to `std::nullopt`, which no `_ev_unique<I>`
        # parameter accepts — clang's "no matching constructor" for
        # `CREATE Slot(EMPTY)` into an owning interface parameter.
        chosen = self._chosen_init_params(e)

        # A value-class-backed slot (`INIT(number n)`) widens its argument in, as a
        # method argument does (`_widen_call_args`): `CREATE Thing(1)` builds the
        # Number the chosen INIT takes, rather than leaving `1` to an ambiguous cast.
        def slot_ctx(i, a):
            """Does:    picks the context type one CREATE argument is lowered in.
            When:    _lower_CreateExpr, lowering each argument.
            Expects: i: the argument's position. a: the argument's AST node.
            Returns: the chosen INIT's parameter type for a NoneLit argument or a
                     value-class-backed primitive parameter; None otherwise, and when no INIT was
                     chosen or `i` is past its parameters.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            if chosen is None or i >= len(chosen):
                return None
            pt = chosen[i]
            if type(a).__name__ == "NoneLit":
                return pt
            if (
                pt is not None
                and pt.kind is TypeKind.PRIMITIVE
                and pt.decl is not None
                and pt.decl.name in _WIDEN_IN_PRIMS
            ):
                return pt
            return None

        args = tuple(self.lower_expr(a, slot_ctx(i, a)) for i, a in enumerate(e.args or []))
        # A value-class-backed primitive (decimal128 → Decimal128, number →
        # Number) constructs via its backing C++ class's ctor, not its lowercase
        # primitive surface name. The result type (own_t) stays the primitive.
        if cls is not None and primitives.is_value_class_backed(cls.name):
            # THROUGH the universe: `Number` / `Decimal128` are KERNEL classes, so a bare
            # TypeId would carry module=None — wrong provenance in the .evir, and a
            # silent MISS against the universe key TypeId('Number', None, 'ENVZN').
            cls = self.u.type_id(primitives.lower(cls.name))
        return ir.IrCreate(
            cls=cls, type_args=type_args, args=args, type=own_t, span=_span(e), init_params=chosen
        )

    def _lower_format_object(self, e):
        """Does:    lowers a handle argument of a format call to an IrFormatObject.
        When:    _lower_CreateExpr, for a CreateExpr marked `format_object` by
                 analyze/format_calls.
        Expects: e: that CreateExpr; its first argument is the object.
        Returns: an IrFormatObject typed `FormatArgument`, carrying the `FormatKind` and
                 `Formattable` types. `tests_object` is True only for a class or interface
                 object, the only kinds that can implement Formattable; a FOREIGN_TYPE pointer,
                 an array or a literal EMPTY is ABSENT-or-UNKNOWN with no test.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering the argument propagates.
        """
        arg = e.args[0]
        value = self.lower_expr(arg)
        vt = getattr(value, "type", None)
        inner = vt.inner if (vt is not None and vt.kind is TypeKind.REFERENCE) else vt
        tests = inner is not None and inner.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
        fa = resolve_typeref(
            _AstTypeRef("FormatArgument"),
            self.u,
            type_params=self._type_params,
            const_owner=self._const_owner,
        )
        return ir.IrFormatObject(
            value=value,
            tests_object=tests,
            kind_enum=resolve_typeref(
                _AstTypeRef("FormatKind"),
                self.u,
                type_params=self._type_params,
                const_owner=self._const_owner,
            ),
            formattable=resolve_typeref(
                _AstTypeRef("Formattable"),
                self.u,
                type_params=self._type_params,
                const_owner=self._const_owner,
            ),
            type=fa,
            span=_span(e),
        )

    def _chosen_init_params(self, e):
        """Does:    reads the analyzer's overload decision for a CREATE (`resolved_init_params`,
                 set by the universal call-site checker) and resolves it the way `lower_param`
                 lowers a parameter, so `shape_queries.chosen_init` can match it against the
                 class's IrInits.
        When:    _lower_CreateExpr, and lower_stmt._lower_PanicStmt.
        Expects: e: a CreateExpr or PanicStmt, with `args` and `resolved_init_params`.
        Returns: the parameter types as a tuple; None when the analyzer decided nothing, when
                 the count differs from the arguments (a variadic INIT has no per-position
                 list), or when any type is missing.
        Mutates: nothing.
        Fails:   returns None in each case above.
        Errors:  never.
        """
        declared = getattr(e, "resolved_init_params", None)
        if declared is None:
            return None
        if len(declared) != len(e.args or ()) or any(t is None for t in declared):
            return None  # a variadic INIT: no per-position slot list
        types = tuple(
            resolve_typeref(t, self.u, type_params=self._type_params, const_owner=self._const_owner)
            for t in declared
        )
        return None if any(t is None for t in types) else types

    # indexing ---------------------------------------------------------------
    def _lower_IndexExpr(self, e, ctx=None):
        """Does:    lowers `obj[i]`: a pipe success-slot read `$=[i]`, or a subscript.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: an IndexExpr. ctx: the slot type, used for an untyped `$=[i]`.
        Returns: `$=[i]` with a literal `i`: an IrPipeRead of SLOT `i` on the active pipe
                 temporary, typed by the pipe's slot types, else as the analyzer typed the node
                 or the `$=`. Otherwise an IrIndex with its container kind; on a guarded array
                 a proven read (`unchecked`) is an IrProvenReadAt instead, and every other
                 index carries its guard.
        Mutates: nothing.
        Fails:   a subscript the analyzer left untyped keeps type None; lower_expr then raises
                 IrBuildError.
        Errors:  none of its own; an error lowering the object or index propagates.
        """
        # `$=[i]` — a pipe SUCCESS-SLOT read, NOT a subscript. It parses as an
        # IndexExpr over a `kind="slot"` PipeResultExpr, and without this arm it
        # fell through to the subscript path below, which produced an untyped node
        # → E9039 "could not lower this construct". Bare `$=` worked (it is a
        # PipeResultExpr with no wrapper), so `$=[i]` had NEVER lowered — the
        # analyzer's own E6061 slot accounting was independently broken too, which
        # is why nothing in the corpus exercised it.
        #
        # Load-bearing now: `Dictionary.remove()` RETURNS `(K removedKey,
        # V removedValue | STATUS status)`, so reading both halves through the pipe
        # form is its ordinary use. The pipe form takes a compile-time integer
        # literal index; a non-literal falls through to the subscript path unchanged.
        from compiler.common.ast_nodes import IntLit as _IL
        from compiler.common.ast_nodes import PipeResultExpr as _PipeResultExpr

        _obj = getattr(e, "obj", None)
        if (
            isinstance(_obj, _PipeResultExpr)
            and getattr(_obj, "kind", None) == "slot"
            and isinstance(getattr(e, "index", None), _IL)
        ):
            slot = e.index.value
            slots = self._pipe_slot_types or ()
            t = (
                slots[slot]
                if slot < len(slots) and slots[slot] is not None
                else (self._etype(e, ctx) or self._etype(_obj, ctx))
            )
            return ir.IrPipeRead(
                temp_name=self._pipe_temp_name or "",
                slot_kind=ir.PipeSlotKind.SLOT,
                slot_index=slot,
                type=t,
                span=_span(e),
            )
        obj = self.lower_expr(e.obj)
        index = self.lower_expr(e.index)
        t = self._etype(e)
        if guarded_array(obj.type, nd=False):
            # the bounds are build_ir's. A proven read (HOTLOOP, loop elision) is
            # the proven cell; every other one carries its coordinate's guard.
            if getattr(e, "unchecked", False):
                return ir.IrProvenReadAt(obj=obj, indices=(index,), type=t, span=_span(e))
            index = guard(index)
        return ir.IrIndex(
            obj=obj, index=index, container=_container_kind(obj.type, self.u), type=t, span=_span(e)
        )

    def _lower_MultiIndexExpr(self, e, ctx=None):
        """Does:    lowers `a[i, j, ...]`, a column-major dense N-D subscript.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a MultiIndexExpr. ctx: unused.
        Returns: an IrMultiIndex; on a guarded N-D array a proven read (`unchecked`, A2-nd or
                 HOTLOOP) is an IrProvenReadAt instead, and every other index carries the guard
                 for its axis.
        Mutates: nothing.
        Fails:   a subscript the analyzer left untyped keeps type None; lower_expr then raises
                 IrBuildError.
        Errors:  none of its own; an error lowering the object or an index propagates.
        """
        # `a[i, j, …]` → IrMultiIndex (column-major dense N-D subscript).
        obj = self.lower_expr(e.obj)
        indices = tuple(self.lower_expr(ix) for ix in e.indices)
        t = self._etype(e)
        if guarded_array(obj.type, nd=True):
            if getattr(e, "unchecked", False):  # A2-nd / HOTLOOP
                return ir.IrProvenReadAt(obj=obj, indices=indices, type=t, span=_span(e))
            indices = tuple(guard(ix, axis=k) for k, ix in enumerate(indices))
        return ir.IrMultiIndex(obj=obj, indices=indices, type=t, span=_span(e))

    def _lower_ArrayLit(self, e, ctx=None):
        """Does:    lowers an array literal, each element in the array's element type.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: an ArrayLit. ctx: the slot type, used when the analyzer left it unknown.
        Returns: an IrArrayLit; its elements are lowered in the element type when the array's
                 own type is a wrapper, else with no context.
        Mutates: nothing.
        Fails:   an untyped literal with no `ctx` keeps type None; lower_expr then raises
                 IrBuildError.
        Errors:  none of its own; an error lowering an element propagates.
        """
        own_t = self._etype(e, ctx)
        elem_ctx = own_t.inner if (own_t is not None and own_t.is_wrapper) else None
        elements = tuple(self.lower_expr(x, elem_ctx) for x in (e.elements or []))
        return ir.IrArrayLit(elements=elements, type=own_t, span=_span(e))

    def _lower_BinaryExpr(self, e, ctx=None):
        """Does:    lowers `left OP right` by building the nodes the analyzer's operator plan names:
                 a method call, swapped or negated, or the operator itself.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a BinaryExpr with an operator plan in self.operator_plans. ctx: unused.
        Returns: by the plan's arm: `≈` / `≉` (APPROX_*): the closeness method, with
                 `_APPROX_RTOL` / `_APPROX_ATOL` for number. COMPLEX, NUMBER, DECIMAL,
                 DECIMAL_COMPARE: the value class's method, typed `decimal128`, `boolean` or the
                 class. HANDLE_ORDER, CLASS_OPERATOR: the left operand's class method.
                 ND_OPERATOR: NativeNdArray's OPERATOR. FIXED_ND_OPERATOR: the native
                 array's operator on views. Any call is swapped and wrapped in `!` as the plan
                 says. Otherwise, and when no native-array instance exists, an infix IrBinary
                 carrying the analyzer's overflow verdict and the _sign_mode stamp. An untyped
                 result is `boolean` for a comparison or logical op, `uint64` for `#`, the
                 operator method's return type for `+ - * /` on a class, else an operand's type.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError when the node has no operator plan, or when a
                 HANDLE_ORDER / CLASS_OPERATOR plan names a class other than the left operand's:
                 a compiler bug, never a user error.
        """
        left = self.lower_expr(e.left)
        right = self.lower_expr(e.right)
        # build_ir COMPUTES the result type when the analyzer left it untyped
        # (step-50 direction): comparison/logical → boolean; arithmetic/bitwise →
        # the operand type (numeric promotion stays the operand type here).
        t = self._etype(e)
        if t is None:
            if e.op in self._CMP_OPS:
                t = self._lit("boolean")
            elif e.op == "#":
                t = self._lit("uint64")  # a hash word, whatever the operands (I.F.ii(a))
            else:
                # `+`/`-` on a class operand → the operator method's RETURN type
                # (e.g. `DateTime - DateTime → TimeDuration`), NOT the left operand.
                # The analyzer leaves these untyped; resolve via the operator method.
                op_method = {
                    "+": "__op_plus__",
                    "-": "__op_minus__",
                    "*": "__op_times__",
                    "/": "__op_divide__",
                }.get(e.op)
                lt = getattr(left, "type", None)
                head = lt.head if lt is not None else None
                if (
                    op_method is not None
                    and head is not None
                    and head.decl is not None
                    and head.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.INTERFACE)
                ):
                    t = self._operator_return_type(
                        head.decl, op_method, getattr(right, "type", None)
                    )
                if t is None:
                    t = lt or getattr(right, "type", None)
        # THE ANALYZER DECIDED which method the operator
        # calls, swapped, negated, or with an operand widened first. This builds
        # the nodes the plan names and reads no operand type to choose.
        plan = self._operator_plan(e)
        if plan is None:
            raise CompilerInvariantError(
                f"build_ir: operator `{e.op}` (nid {e.nid}) has no operator plan; "
                f"the analyzer's `operator_plans` prepare records one for every BinaryExpr"
            )
        left = self._widen_operand(left, e.left, plan.widen_left)
        right = self._widen_operand(right, e.right, plan.widen_right)
        arm = plan.arm
        if arm in (oplan.APPROX_NUMBER, oplan.APPROX_DECIMAL):
            owner = self._lit(plan.owner)
            args: tuple = (right,)
            if arm == oplan.APPROX_NUMBER:
                f64 = self._lit("float64")
                args = (
                    right,
                    ir.IrFloatLit(value=self._APPROX_RTOL, type=f64, span=_span(e)),
                    ir.IrFloatLit(value=self._APPROX_ATOL, type=f64, span=_span(e)),
                )
            call = ir.IrCall(
                recv=left,
                kind=ir.CallKind.INSTANCE,
                callee=self.method_id(owner.decl, plan.method, tuple(a.type for a in args), call=e),
                args=args,
                type=self._lit("boolean"),
                span=_span(e),
            )
            return self._negated(call, self._lit("boolean"), e) if plan.negate else call
        if arm in (oplan.COMPLEX, oplan.NUMBER, oplan.DECIMAL, oplan.DECIMAL_COMPARE):
            owner = self._lit(plan.owner)
            if arm == oplan.DECIMAL:
                res_t = self._lit("decimal128")
            elif arm == oplan.DECIMAL_COMPARE or e.op in self._COMPARE_OPS:
                res_t = self._lit("boolean")
            else:
                res_t = owner
            recv, arg = (right, left) if plan.swap else (left, right)
            call = ir.IrCall(
                recv=recv,
                kind=ir.CallKind.INSTANCE,
                callee=self.method_id(owner.decl, plan.method, (arg.type,), call=e),
                args=(arg,),
                type=res_t,
                span=_span(e),
            )
            return self._negated(call, self._lit("boolean"), e) if plan.negate else call
        lt = getattr(left, "type", None)
        head = lt.head if lt is not None else None
        if arm in (oplan.HANDLE_ORDER, oplan.CLASS_OPERATOR):
            if head is None or head.decl is None or head.decl.name != plan.owner:
                raise CompilerInvariantError(
                    f"build_ir: operator `{e.op}` (nid {e.nid}) is planned on "
                    f"{plan.owner}, but its left operand lowered as {lt}"
                )
            recv, arg = (right, left) if plan.swap else (left, right)
            call = ir.IrCall(
                recv=recv,
                kind=ir.CallKind.INSTANCE,
                callee=self.method_id(head.decl, plan.method, (arg.type,), call=e),
                args=(arg,),
                type=t,
                span=_span(e),
            )
            return self._negated(call, t, e) if plan.negate else call
        if arm == oplan.ND_OPERATOR:
            # `b + c` on a runtime-extent `T[,]`: NativeNdArray's declared OPERATOR.
            # With no instance in this program, the operator stands infix, as before.
            nd_owner = self._native_array_owner(lt)
            if nd_owner is not None:
                if self._fixed_array_type(right.type) is not None:
                    right = self._array_view(right)
                return ir.IrCall(
                    recv=left,
                    kind=ir.CallKind.INSTANCE,
                    callee=self.method_id(nd_owner, plan.method, (right.type,)),
                    args=(right,),
                    type=t,
                    span=_span(e),
                )
        if arm == oplan.FIXED_ND_OPERATOR:
            # `p * q` on fixed `T[M,N]`s: the native array's operator on views of both;
            # the result is a runtime array, which a fixed destination takes with
            # `copyInto`. No view method: the operator stands infix, as before.
            fixed = self._fixed_array_type(lt)
            viewed = (
                self._array_view(right) if self._fixed_array_type(right.type) is not None else right
            )
            call = self._view_call(
                left, plan.method, (viewed,), self._runtime_form(fixed), _span(e)
            )
            if call is not None:
                return call
        # INFIX. Transcribe the analyzer's overflow verdict; build_ir never asks
        # whether it is legal, it only carries it (same contract as IrIndex.unchecked).
        return ir.IrBinary(
            op=e.op,
            left=left,
            right=right,
            type=t,
            span=_span(e),
            overflow_proven=getattr(e, "unchecked", False),
            sign_mode=self._sign_mode(e.op, left, right, t),
        )

    def _operator_plan(self, e):
        """Does:    finds the analyzer's plan for an operator node.
        When:    _lower_BinaryExpr and _lower_UnaryExpr.
        Expects: e: a BinaryExpr or UnaryExpr.
        Returns: the plan recorded for its `nid`; for a copy the analyzer made after planning
                 (loop_elision's hoisted bounds, re-stamped with fresh nids), the plan of the
                 expression it copies, named by `_nid_provenance`; else None.
        Mutates: nothing.
        Fails:   returns None when no plan is recorded.
        Errors:  never.
        """
        plan = self.operator_plans.get(e.nid)
        if plan is None:
            plan = self.operator_plans.get(getattr(e, "_nid_provenance", None))
        return plan

    def _widen_operand(self, inner, src, widen):
        """Does:    widens one operator operand as the plan says (`common.operator_plan.WIDEN_*`).
        When:    _lower_BinaryExpr, for each operand.
        Expects: inner: the lowered operand. src: its AST node, for the span. widen: the plan's
                 widen (WIDEN_NUMBER, WIDEN_COMPLEX, WIDEN_DECIMAL; any other value takes the
                 comparison widen, _widen_decimal_operand), or None.
        Returns: the widened operand; `inner` itself when `widen` is None or the widen does not
                 apply (an int128 into decimal128: fallible, refused by the analyzer as E2121).
        Mutates: nothing.
        Fails:   returns `inner` unchanged when the widen does not apply.
        Errors:  never.
        """
        if widen is None:
            return inner
        widened = (
            self._widen_into_number(inner, src)
            if widen == oplan.WIDEN_NUMBER
            else self._widen_into_complex(inner, src)
            if widen == oplan.WIDEN_COMPLEX
            else self._widen_into_decimal(inner, src)
            if widen == oplan.WIDEN_DECIMAL
            else self._widen_decimal_operand(inner, src)
        )
        return widened or inner

    def _negated(self, call, t, e):
        """Does:    wraps a method's answer in `NOT`, the plan's negation.
        When:    _lower_BinaryExpr, when the operator plan says `negate`.
        Expects: call: the lowered call. t: the result type. e: the operator node, for the span.
        Returns: an IrUnary `!` over `call`, typed `t`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return ir.IrUnary(op="!", operand=call, type=t, span=_span(e))

    # DEAD-CANDIDATE 2026-12-03 — _lower_handle_ordering has no caller in compiler/, evc or
    # tests (the HANDLE_ORDER operator plan in _lower_BinaryExpr replaced it), and
    # _ORDER_METHODS was read only by it. Remove after a clean full run:
    # _ORDER_METHODS: ClassVar[dict] = {
    #     "<": "__op_lt__",
    #     ">": "__op_gt__",
    #     "<=": "__op_lte__",
    #     ">=": "__op_gte__",
    # }
    #
    # def _lower_handle_ordering(self, e, left, right, head, t):
    #     """Does:    lowers `a OP b` on a handle class to `a->__op_OP__(b)` when declared, else
    #              derives it from `__op_lt__`: `a > b` is `b < a`, `a <= b` is `!(b < a)`,
    #              `a >= b` is `!(a < b)`.
    #     When:    no live caller: the HANDLE_ORDER operator plan in _lower_BinaryExpr replaced
    #              it.
    #     Expects: e: the BinaryExpr, an ordering op. left, right: the lowered operands. head:
    #              the left operand's head type, with `decl`. t: the result type.
    #     Returns: an INSTANCE IrCall, wrapped in IrUnary `!` for a derived `<=` / `>=`; None when
    #              neither the operator nor `__op_lt__` is declared (the analyzer's E2060
    #              territory), so the caller falls through unchanged.
    #     Mutates: nothing.
    #     Fails:   returns None when no ordering method exists.
    #     Errors:  never.
    #     """
    #     overloads = getattr(self, "_op_overloads", {})
    #     cname = head.decl.name
    #     meth = self._ORDER_METHODS[e.op]
    #     if (cname, meth) in overloads:
    #         return ir.IrCall(
    #             recv=left,
    #             kind=ir.CallKind.INSTANCE,
    #             callee=self.method_id(head.decl, meth, (right.type,)),
    #             args=(right,),
    #             type=t,
    #             span=_span(e),
    #         )
    #     if (cname, "__op_lt__") not in overloads:
    #         return None
    #     recv, arg = (right, left) if e.op in (">", "<=") else (left, right)
    #     call = ir.IrCall(
    #         recv=recv,
    #         kind=ir.CallKind.INSTANCE,
    #         callee=self.method_id(head.decl, "__op_lt__", (arg.type,)),
    #         args=(arg,),
    #         type=t,
    #         span=_span(e),
    #     )
    #     if e.op in ("<=", ">="):
    #         return ir.IrUnary(op="!", operand=call, type=t, span=_span(e))
    #     return call

    # The six comparisons, spelled as the IR carries them (`_BINOP_CPP` passes
    # every one through to C++ verbatim, so these are also the C++ spellings).
    _COMPARE_OPS: ClassVar[tuple] = ("==", "!=", "<", "<=", ">", ">=")

    def _widen_decimal_operand(self, inner, src):
        """Does:    widens a COMPARISON operand into decimal128: the same
                 `Decimal128((__int128)inner, 0)` as `_widen_into_decimal`, but typed as the
                 PRIMITIVE `decimal128` rather than the backing `Decimal128` value class.
        When:    _widen_operand, for a plan widen other than number, complex and decimal (the
                 WIDEN_DECIMAL_COMPARE widen).
        Expects: inner: the lowered operand. src: its AST node, for the span.
        Returns: the widened IrCreate typed `decimal128`; None when `_widen_into_decimal` does
                 not apply (not an integer of 64 bits or fewer, or already a decimal128).
        Mutates: nothing.
        Fails:   returns None when the widen does not apply.
        Errors:  never.

        The distinction decides whether the comparison lowers at all. `_binary_infix` refuses
        `== / !=` when `has_class_operand(e)` is true, so the widen's natural VALUE_CLASS type
        turned `i == d` from one broken lowering into another: `<` and `>` went infix while
        `==` reached `class-operator dispatch (==): later 49d`. Stamping the primitive is not a
        dodge, it is the more accurate type: the value being compared IS a `decimal128`, exactly
        what the other operand is, and both lower to the same C++ `Decimal128`. The arithmetic
        and `≈` arms keep the class type because they use the widened node as a METHOD
        RECEIVER, which the primitive spelling would not resolve.
        """
        w = self._widen_into_decimal(inner, src)
        if w is None:
            return None
        return dataclasses.replace(w, type=self._lit("decimal128"))

    @staticmethod
    def _operand_prim(t) -> "str | None":
        """Does:    names the primitive behind an operand's type.
        When:    _sign_mode, for each operand and the result.
        Expects: t: a ResolvedType, or None.
        Returns: the primitive's name; None when the type is not a bare primitive (a class, an
                 array, a wrapper) or is None.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (
            t.decl.name
            if (
                t is not None
                and t.kind is TypeKind.PRIMITIVE
                and not t.is_wrapper
                and t.decl is not None
            )
            else None
        )

    def _sign_mode(self, op, left, right, result) -> str:
        """Does:    decides the MIXED-SIGN stamp for one operator.
        When:    _lower_BinaryExpr, stamping an infix IrBinary's `sign_mode`.
        Expects: op: the operator. left, right: the lowered operands. result: the result type.
        Returns: primitives.mixed_sign_compare_mode for a comparison;
                 primitives.mixed_sign_arith_mode for `+ - *`, against the widest of (result,
                 left, right) with ties going to the earliest; "" when either operand is not a
                 bare primitive, for any other operator, or when no type has a bit width.
        Mutates: nothing.
        Fails:   returns "" when there is nothing to say.
        Errors:  never.

        Decided HERE, once, because this is the only phase that holds both operand types AND
        the result type together and is allowed to have an opinion. `primitives` owns the rule
        itself; this just asks it and writes the answer down, so the emitter reads a stamp
        instead of re-deriving a decision from operand types: the re-derivation the fallback
        census exists to catch, and the mistake `_maybe_cast_octet` made.
        """
        lname = self._operand_prim(getattr(left, "type", None))
        rname = self._operand_prim(getattr(right, "type", None))
        if not (lname and rname):
            return ""
        if op in self._COMPARE_OPS:
            return primitives.mixed_sign_compare_mode(lname, rname)
        if op in ("+", "-", "*"):
            # `&+ &- &*` are deliberately absent: they MEAN wrap, so there is
            # nothing to range-check and no exact answer being lost.
            #
            # THE DESTINATION IS THE WIDEST OF (result, left, right), NOT the
            # result type. This is not a choice — it is the rule the emitter's
            # checked-arith helper already applies, and the two must agree or
            # this stamp is a lie. An IR result type can be NARROWER than its
            # own operands (a literal HOLE takes `literal_types.default_type`,
            # see `_literal_type`); range-checking into that narrower type would
            # panic on values that never left range.
            # (The emitter's `rp` at cxx_emit/emitter/expr_operator.py carries
            # the same computation and the same reason; this is the one place
            # the two are coupled, so a change to either owes a look at the
            # other.)
            # Widest of (result, left, right), ties going to the EARLIEST —
            # i.e. the result type. That tie-break is not cosmetic and not a
            # choice: the emitter's `rp` is `max(..., key=bit_width)` over the
            # same three in the same order, and Python's `max` returns the
            # first maximal element, so anything else here would disagree with
            # the suffix the emitter actually spells.
            best = None
            for n in (self._operand_prim(result), lname, rname):
                p = primitives.get(n) if n else None
                if p is None or p.bit_width is None:
                    continue
                if best is None or p.bit_width > best.bit_width:
                    best = p
            if best is not None:
                return primitives.mixed_sign_arith_mode(lname, rname, best.name)
        return ""

    def _lower_UnaryExpr(self, e, ctx=None):
        """Does:    lowers a unary operator: a value-class negate as its host's method, anything
                 else as itself.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a UnaryExpr with an operator plan in self.operator_plans. ctx: unused.
        Returns: a NEGATE plan: an INSTANCE IrCall of the host's method (Number, Complex or
                 Decimal128), typed as the host. Otherwise an IrUnary typed as the analyzer
                 typed it; untyped, `boolean` for NOT, `uint64` for `#` (I.F.ii(a)), else the
                 operand's type (the type inside a generic's `WHEN K ...` arm, which the
                 analyzer leaves untyped).
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError when the node has no operator plan: a compiler bug,
                 never a user error.
        """
        operand = self.lower_expr(e.expr)
        # Unary `-` on a value-class primitive → its host's negate() (no C++
        # unary operator- on the value-class). Routed HERE at IR-build, like the
        # binary desugars. All three hosts, not just Complex: a bare `(-d)` / `(-n)`
        # is refused by clang, though the analyzer admits them.
        # The analyzer decided which host, if any.
        plan = self._operator_plan(e)
        if plan is None:
            raise CompilerInvariantError(
                f"build_ir: operator `{e.op}` (nid {e.nid}) has no operator plan; "
                f"the analyzer's `operator_plans` prepare records one for every UnaryExpr"
            )
        if plan.arm == oplan.NEGATE:
            hcls = self._lit(plan.owner)
            return ir.IrCall(
                recv=operand,
                kind=ir.CallKind.INSTANCE,
                callee=self.method_id(hcls.decl, plan.method, (), call=e),
                args=(),
                type=hcls,
                span=_span(e),
            )
        t = self._etype(e)
        if t is None:
            # `NOT` is a boolean and `#` a hash word whatever the operand (I.F.ii(a));
            # every other unary op keeps its operand's type. The analyzer leaves a
            # body untyped inside a `WHEN K ...` arm of a generic, so this is not
            # only a fallback: it is the type there.
            t = (
                self._lit("boolean")
                if e.op == "NOT"
                else self._lit("uint64")
                if e.op == "#"
                else getattr(operand, "type", None)
            )
        # Transcribe the analyzer's overflow verdict for `++` / `--`, as IrBinary does.
        return ir.IrUnary(
            op=e.op,
            operand=operand,
            type=t,
            span=_span(e),
            overflow_proven=getattr(e, "unchecked", False),
        )

    def _lower_LayoutOfExpr(self, e, ctx=None):
        """Does:    lowers a layout query over a type.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a LayoutOfExpr. ctx: unused.
        Returns: an IrLayoutOf with the query's kind and the resolved type it asks about, typed
                 as the analyzer typed the node.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return ir.IrLayoutOf(
            kind=e.kind, of_type=self.resolve_typeref(e.of_type), type=self._etype(e), span=_span(e)
        )

    def _lower_ArrayCellExpr(self, e, ctx=None):
        """Does:    lowers a native-array cell intrinsic: `get`, `set` or `take` on slot `i` of a
                 store.
        When:    lower_expr, through _EXPR_DISPATCH, inside the kernel's native-array classes.
        Expects: e: an ArrayCellExpr; `value` only for `set`. ctx: unused.
        Returns: an IrArrayCell carrying the element type: the current member's element, else
                 _instance_cell_element of the current class, else array_cell_element of it. A
                 `get` with an element type is typed as that element (the slot itself); other
                 ops as the analyzer typed them.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering the store, index or value propagates.
        """
        store = self.lower_expr(e.store)
        index = self.lower_expr(e.index)
        value = self.lower_expr(e.value) if e.value is not None else None
        from compiler.common.ast_nodes import array_cell_element

        elem = self.resolve_typeref(
            getattr(self, "_cur_member_elem", None)
            or _instance_cell_element(self._cur_class)
            or array_cell_element(self._cur_class)
        )
        t = self._etype(e)
        if e.op == "get" and elem is not None:
            t = elem  # the slot itself; its BORROW shape is stamped like an index's
        return ir.IrArrayCell(
            op=e.op, store=store, index=index, elem=elem, value=value, type=t, span=_span(e)
        )

    def _lower_DuplicateExpr(self, e, ctx=None):
        """Does:    lowers `DUPLICATE x`, a deep copy.
        When:    lower_expr, through _EXPR_DISPATCH; _lower_MethodCallExpr, for `arr->clone()`
                 on an array.
        Expects: e: a DuplicateExpr. ctx: unused.
        Returns: _duplicate_of's node: a fresh value of the REFERENT type, so a REFERENCE
                 operand still yields a by-value T.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering the operand propagates.
        """
        # `DUPLICATE x` — a deep copy. The RESULT is a fresh value of the
        # REFERENT type: a REFERENCE operand (`DUPLICATE someRef`) still yields a by-value T,
        # so peel the REFERENCE wrapper off the node type.
        operand = self.lower_expr(e.value)
        return self._duplicate_of(operand, self._etype(e), _span(e))

    def _duplicate_of(self, operand, t, span):
        """Does:    builds the IR of `DUPLICATE operand`, a value of type `t`.
        When:    _lower_DuplicateExpr; _lower_CreateExpr, for the native array's copy
                 `CREATE(source)`, which is the same element-wise copy.
        Expects: operand: the lowered operand. t: the result type, or None for the operand's.
                 span: the expression's span.
        Returns: for a fixed array with a native instance, its view's `clone()` IrCall (a
                 runtime array, which a fixed destination takes back with `copyInto`). Else an
                 IrDuplicate typed `t` with any REFERENCE peeled; a subscript operand becomes
                 the borrow `=@` would take of it (`_ref_source`), and a value-stored CLASS
                 constant gets the VALUE_REF->BORROW bridge (`constant_borrow_bridge`).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        # A fixed array's copy is its view's `clone()`: a runtime array, which a fixed
        # destination takes back with `copyInto` (lower_stmt).
        _ft = self._fixed_array_type(getattr(operand, "type", None))
        if _ft is not None:
            _c = self._view_call(operand, "clone", (), self._runtime_form(_ft), span)
            if _c is not None:
                return _c
        if t is None:
            t = getattr(operand, "type", None)
        if t is not None and t.kind is TypeKind.REFERENCE:
            t = t.inner
        # The value-vs-reference SHAPE decision lives HERE, not the emitter. A
        # storage-array cell (`DUPLICATE arr[i]`) becomes an explicit IrElementRef
        # transition (BORROW referent pointer); the emitter then
        # routes any BORROW operand to `_ev_duplicate_ref` uniformly. Reference-local /
        # handle-ABI-param operands already carry `value_shape == BORROW`, so they need
        # no transform.
        #
        # A subscript is NOT always a storage cell. A wrapper subscript reaches
        # DUPLICATE as an IrIndex too — `DUPLICATE arr[0]` on an `Array[String]` — and
        # wrapping it as a storage cell would emit `_ev_proven_at(arr, 0)` on the Array
        # HANDLE, which clang rejects. `DUPLICATE arr[i]` is now the spelling E6040 tells every
        # element move to use, so every subscript shape has to work. The `=@` path
        # already classifies all of them (storage cell → IrElementRef, Array wrapper
        # → IrPipeSlotRef, user mirror accessor → the pointer it returns); DUPLICATE
        # borrows its operand exactly as `=@` does, so it uses that one dispatch.
        if isinstance(operand, ir.IrIndex):
            from .normalize_reference_sources import _ref_source

            ref = _ref_source(operand, self.u)
            if ref is operand:
                # A user mirror accessor returns the element pointer itself.
                import dataclasses as _dc

                ref = _dc.replace(operand, value_shape=ValueShape.BORROW)
            operand = ref
        # A value-stored CLASS constant needs the VALUE_REF->BORROW bridge, or
        # `_ev_duplicate` deduces T = String (the bare `inline static const
        # String`, not the `_ev_unique<String>` handle) and shallow-copies it.
        # Shared with normalize_constant_reads so an explicit `DUPLICATE c` and
        # a bare `c` in an owning position lower identically.
        from .normalize_constant_reads import constant_borrow_bridge

        return ir.IrDuplicate(value=constant_borrow_bridge(operand), type=t, span=span)

    def _lower_IdentityExpr(self, e, ctx=None):
        """Does:    lowers `IDENTITY(subject)` to the compile-time `Identity` value the analyzer's
                 facts describe.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: an IdentityExpr; its facts are in identity_facts under its `nid`. ctx:
                 unused.
        Returns: the IrStaticValue _identity_static builds (from empty IdentityFields when no
                 facts were recorded). When the facts say a runtime lens is involved, an
                 IrIdentityThroughLens over that static and the lowered subject, whose own
                 class's record is read through its tag; a
                 bare-name subject takes the IDENTITY's span.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering the subject propagates.
        """
        # `IDENTITY(subject)` — synthesize a compile-time `Identity` STRUCT value
        # whose fields are literals computed by the analyzer (identity_facts,
        # keyed by node id), its member lists as nested `IdentityField` /
        # `IdentityMethod` / `IdentityParameter` STRUCT values, wrapped in the
        # `IrStaticValue` that makes it one instance read by reference. No dev construction
        # is involved; the analyzer has already validated legality. Every
        # constructor's argument order MUST match its STRUCT decl in
        # kernel/src/structs.ev.
        from compiler.common import identity_facts as _idf

        f = _idf.get(e.nid) or _idf.IdentityFields()
        sp = _span(e)
        static = self._identity_static(f, sp)
        if not f.runtime_lens:
            return static
        # A value held through an object-class lens — its own class's record is
        # read through its tag.
        subject = self.lower_expr(
            e.subject_expr
            if e.subject_expr is not None
            else _AstVarRef(e.subject_name or "", line=getattr(e, "line", 0) or 0)
        )
        if not getattr(subject.span, "file", ""):
            # A bare-name subject is a synthesized VarRef with no place of its own:
            # it stands where the IDENTITY is written.
            subject = dataclasses.replace(subject, span=sp)
        lens = subject.type
        while lens is not None and lens.kind is TypeKind.REFERENCE and lens.inner is not None:
            lens = lens.inner
        return ir.IrIdentityThroughLens(
            static=static, subject=subject, lens=lens, type=self._lit("Identity"), span=sp
        )

    def _identity_static(self, f, sp):
        """Does:    builds the `Identity` static for a set of identity facts (one instance per
                 value).
        When:    _lower_IdentityExpr; builder.lower_class, for an object class's own identity
                 record.
        Expects: f: an identity_facts.IdentityFields. sp: the span every node takes.
        Returns: an IrStaticValue keyed by identity_facts.static_key(f), holding
                 `CREATE Identity(...)` with nested IdentityField / IdentityMethod /
                 IdentityParameter / EnumKind values and the field-name byte tables, in the
                 argument order of STRUCT Identity in kernel/src/structs.ev.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        from compiler.common import identity_facts as _idf

        str_t = self._lit("String")
        bool_t = self._lit("boolean")
        int_t = self._lit("int32")
        acc_t = self._lit("IdentityAccess")

        def _arr_t(name):
            """Does:    resolves `name[]`, the array type of one Identity member list.
            When:    the array builders in _identity_static.
            Expects: name: the element type's name.
            Returns: the array's ResolvedType.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return resolve_typeref(
                _AstTypeRef(name, is_array=True),
                self.u,
                type_params=self._type_params,
                const_owner=self._const_owner,
            )

        def _s(v):
            """Does:    builds a String literal of one fact.
            When:    every String field of the Identity values.
            Expects: v: a string, or None.
            Returns: an IrStringLit of `v`, "" for None or empty.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return ir.IrStringLit(value=v or "", type=str_t, span=sp)

        def _b(v):
            """Does:    builds a boolean literal of one fact.
            When:    every boolean field of the Identity values.
            Expects: v: any value; its truth is taken.
            Returns: an IrBoolLit of `bool(v)`.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return ir.IrBoolLit(value=bool(v), type=bool_t, span=sp)

        def _i(v):
            """Does:    builds an int32 literal of one fact.
            When:    counts, positions, indexes and enum values in the Identity values.
            Expects: v: an integer.
            Returns: an int32 IrIntLit of `int(v)`.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return ir.IrIntLit(value=int(v), type=int_t, span=sp)

        bin_t = self._lit("binary")
        i64_t = self._lit("int64")

        def _bytes(bs):
            """Does:    builds a `binary[]` literal from raw bytes.
            When:    _identity_static, for `fieldNameBytes`.
            Expects: bs: the bytes.
            Returns: an IrArrayLit of IrBinaryLit, each byte spelled as two hex digits.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return ir.IrArrayLit(
                elements=tuple(
                    ir.IrBinaryLit(
                        value=b, type=bin_t, span=sp, fmt="hex", digits=f"{b:02X}", bits=8
                    )
                    for b in bs
                ),
                type=_arr_t("binary"),
                span=sp,
            )

        def _i64s(xs):
            """Does:    builds an `int64[]` literal.
            When:    _identity_static, for `fieldNameStarts`.
            Expects: xs: the integers.
            Returns: an IrArrayLit of int64 IrIntLits.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return ir.IrArrayLit(
                elements=tuple(ir.IrIntLit(value=int(v), type=i64_t, span=sp) for v in xs),
                type=_arr_t("int64"),
                span=sp,
            )

        def _strs(xs):
            """Does:    builds a `String[]` literal.
            When:    the lens list and a method's descriptors and fills.
            Expects: xs: strings, or None.
            Returns: an IrArrayLit of IrStringLits; empty for None.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return ir.IrArrayLit(
                elements=tuple(_s(x) for x in (xs or [])), type=_arr_t("String"), span=sp
            )

        def _access(case):
            """Does:    builds a read of one `IdentityAccess` enum case.
            When:    _field and _method, for a member's access.
            Expects: case: the case name, or empty for the default.
            Returns: an ENUM_CASE IrVarRef `IdentityAccess::<case>`; ACCESS_PUBLIC when `case` is
                     empty.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return ir.IrVarRef(
                name=f"IdentityAccess::{case or _idf.ACCESS_PUBLIC}",
                binding=ir.Binding.ENUM_CASE,
                owner=self.u.type_id("IdentityAccess"),
                type=acc_t,
                span=sp,
            )

        def _create(type_name, args):
            """Does:    builds a CREATE of one Identity STRUCT.
            When:    _param, _field, _method, the enum cases, and the Identity itself.
            Expects: type_name: the STRUCT's name. args: its arguments, in declaration order.
            Returns: an IrCreate of that STRUCT.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            t = self._lit(type_name)
            return ir.IrCreate(cls=t.decl, type_args=(), args=tuple(args), type=t, span=sp)

        def _array(type_name, elements):
            """Does:    builds an array literal of one Identity member list.
            When:    the cases, fields, methods and parameter lists.
            Expects: type_name: the element type's name. elements: the lowered elements.
            Returns: an IrArrayLit typed `type_name[]`.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return ir.IrArrayLit(elements=tuple(elements), type=_arr_t(type_name), span=sp)

        def _param(p):
            """Does:    builds one `IdentityParameter` value.
            When:    _method, for its in- and out-parameters.
            Expects: p: a parameter's facts (name, type, kind, modifier, position).
            Returns: the IrCreate, its arguments in the STRUCT's order.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            # STRUCT IdentityParameter { name, type, kind, modifier, position }
            return _create(
                "IdentityParameter",
                (_s(p.name), _s(p.type), _s(p.kind), _s(p.modifier), _i(p.position)),
            )

        def _field(x):
            """Does:    builds one `IdentityField` value.
            When:    _identity_static, for each data field.
            Expects: x: a data field's facts.
            Returns: the IrCreate, its arguments in the STRUCT's order.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            # STRUCT IdentityField { name, type, kind, access, modifier,
            #   declarationIndex, derived, inherited, declaredIn }
            return _create(
                "IdentityField",
                (
                    _s(x.name),
                    _s(x.type),
                    _s(x.kind),
                    _access(x.access),
                    _s(x.modifier),
                    _i(x.declaration_index),
                    _b(x.derived),
                    _b(x.inherited),
                    _s(x.declared_in),
                ),
            )

        def _method(m):
            """Does:    builds one `IdentityMethod` value.
            When:    _identity_static, for each method.
            Expects: m: a method's facts.
            Returns: the IrCreate, its arguments in the STRUCT's order, parameter lists included.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            # STRUCT IdentityMethod { name, descriptors, typeParameters, access,
            #   numberOfInParameters, inParameters, numberOfOutParameters,
            #   outParameters, pipe, inherited, declaredIn, overrides, fills }
            return _create(
                "IdentityMethod",
                (
                    _s(m.name),
                    _strs(m.descriptors),
                    _s(m.type_parameters),
                    _access(m.access),
                    _i(len(m.in_params)),
                    _array("IdentityParameter", (_param(p) for p in m.in_params)),
                    _i(len(m.out_params)),
                    _array("IdentityParameter", (_param(p) for p in m.out_params)),
                    _b(m.pipe),
                    _b(m.inherited),
                    _s(m.declared_in),
                    _s(m.overrides),
                    _strs(m.fills),
                ),
            )

        # `cases`: an EnumKind[] — one (name, value) per enum case (empty for
        # non-enums). Each element is a compile-time-constructed EnumKind STRUCT.
        cases = _array(
            "EnumKind", (_create("EnumKind", (_s(nm), _i(val))) for (nm, val) in (f.cases or []))
        )
        data_fields = list(f.data_fields or [])
        methods = list(f.methods or [])
        # `fieldNameBytes` / `fieldNameStarts`: every data-field name as UTF-8, back
        # to back, with the start of each and a final total — so a byte-level reader
        # (the JSON key matcher) compares raw bytes without re-encoding a String.
        name_bytes = bytearray()
        name_starts = []
        for x in data_fields:
            name_starts.append(len(name_bytes))
            name_bytes += (x.name or "").encode("utf-8")
        if data_fields:
            name_starts.append(len(name_bytes))
        # ORDER IS LOAD-BEARING — it is the synthesized-constructor argument order
        # for STRUCT Identity (kernel/src/structs.ev): `type` sits right after
        # `fullname`, `kind` (the former `type`) after `modifier`, `relocatable`
        # immediately after `blittable`, the four member-list fields, then the two
        # field-name byte tables (fieldNameBytes, fieldNameStarts) last.
        args = (
            _s(f.name),
            _s(f.home),
            _s(f.fullname),
            _s(f.type),
            _s(f.modifier),
            _s(f.kind),
            _b(f.generic),
            _b(f.internal),
            _s(f.current_lens),
            _strs(f.lenses),
            _b(f.blittable),
            _b(f.relocatable),
            cases,
            _i(len(data_fields)),
            _array("IdentityField", (_field(x) for x in data_fields)),
            _i(len(methods)),
            _array("IdentityMethod", (_method(m) for m in methods)),
            _bytes(name_bytes),
            _i64s(name_starts),
        )
        # `IDENTITY` is a static: the value is built ONCE and
        # every `IDENTITY(…)` of an equal value reads that one instance by reference.
        # The key is a hash of the facts alone — no span, no nid, no file — so the same
        # value written at two sites, or in two modules, names the same instance.
        return ir.IrStaticValue(
            key=_idf.static_key(f),
            value=_create("Identity", args),
            type=self._lit("Identity"),
            span=sp,
        )

    def _is_foreign_scalar(self, t):
        """Does:    says whether a resolved type is a FOREIGN_TYPE the C catalog classified
                 as a scalar (`nfds_t`).
        When:    _lower_ConvertExpr, choosing the compiler-assembled conversion.
        Expects: t: a ResolvedType, or None.
        Returns: True for a foreign scalar; False for anything else.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if t is None or t.kind is not TypeKind.FOREIGN_CONCRETE:
            return False
        info = self.u.foreign_types.get(t.nominal)
        return info is not None and info.category == "scalar"

    def _lower_ConvertExpr(self, e, ctx=None):
        """Does:    lowers `v AS T` / `v INTO T` to an IrConvert naming the conversion that runs.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a ConvertExpr. ctx: unused.
        Returns: into or out of a FOREIGN_TYPE scalar: an IrConvert of FOREIGN_SCALAR_FN,
                 fallible for AS. Into decimal128 from String,
                 a float, number, complex, ByteBuffer, int128 or uint128: an IrConvert of
                 DECIMAL_PARSE_FN with the kernel parts helper in `conv_ns`, fallible
                 Into decimal128 from an integer of 64 bits or fewer:
                 _widen_into_decimal's IrCreate. Otherwise an IrConvert with the registry
                 entry's namespace, function, module and fallibility, keyed by (source token,
                 target token); the source is the analyzer's type, else the lowered type with a
                 REFERENCE peeled, then any `WHEN K IS <Class>` narrowing.
        Mutates: nothing.
        Fails:   a registry miss is not refused here: the IrConvert carries an empty namespace,
                 function and module and is not fallible.
        Errors:  IrBuildError when the source or target type is the analyzer's `?` sentinel;
                 driver/stage_guard turns it into the located E9039.
        """
        # Resolve the AS/INTO conversion operator (ns + fn + fallibility) against
        # the registry by the (source-token, target-token) pair.
        from compiler.common.conversions import conversion_type_token

        target = resolve_typeref(
            e.target, self.u, type_params=self._type_params, const_owner=self._const_owner
        )
        value = self.lower_expr(e.value)
        src_t = self.resolved_type_of(e.value)
        src_name = (
            head_name(src_t) if src_t is not None and src_t.kind is not TypeKind.UNKNOWN else None
        )
        src_arr = is_dynamic_array(src_t)
        # Fallback to the LOWERED value's ResolvedType — the analyzer's expr_types
        # is empty for a conversion-operator body param (`v INTO char32` inside an
        # OPERATOR), which would miss the registry entry and emit `::(v)`. The
        # lowered type is always present.
        if src_name is None and value.type is not None:
            vt = value.type
            # A `REFERENCE K` source (SipHasher `key INTO ByteBuffer`) peels to its
            # referent so the type-param name (`K`) surfaces for the WHEN-IS remap.
            if vt.kind is TypeKind.REFERENCE and vt.inner is not None:
                vt = vt.inner
            if vt.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY):
                src_arr = True
                inner = vt.inner
                src_name = (
                    inner.decl.name if (inner is not None and inner.decl is not None) else None
                )
            elif vt.decl is not None:
                src_name = vt.decl.name
        # Follow a `WHEN K IS <Class>` narrowing: inside that arm the type-param's
        # effective source type is the narrowed class, so a conversion operator
        # declared on the class resolves at a `key INTO T` site (SipHasher). The
        # narrowed class is a scalar — drop any array-ness.
        if src_name in self._tp_is_class:
            src_name = self._tp_is_class[src_name]
            src_arr = False
        src_tok = conversion_type_token(src_name, src_arr) if src_name else None
        tgt_tok = conversion_type_token(
            getattr(e.target, "name", None), getattr(e.target, "is_array", False)
        )
        # A conversion into or out of a FOREIGN_TYPE scalar (`n AS Nfds`, `f INTO
        # int128`). The type is module-local, so no
        # kernel host declares it: the emitter renders the checked narrowing inline
        # against the C type, and the analyzer has already ruled which pairs exist.
        if self._is_foreign_scalar(target) or self._is_foreign_scalar(src_t):
            from compiler.common.conversions import FOREIGN_SCALAR_FN

            return ir.IrConvert(
                kind=e.kind,
                value=value,
                conv_ns="",
                conv_fn=FOREIGN_SCALAR_FN,
                conv_module="",
                fallible=e.kind == "AS",
                type=target,
                span=_span(e),
            )
        # Conversions INTO decimal128 — the kernel cannot construct a value-class
        # primitive, so the compiler assembles every one of them (no registry
        # operator). The shape depends on the source:
        if tgt_tok == "decimal128":
            #   String / float* → a kernel parts-helper returns (DecimalParts |
            #   STATUS); the emitter's DECIMAL_PARSE_FN IIFE calls the helper named
            #   in conv_ns and builds Decimal128(coeff, exp) on success. FALLIBLE.
            _parts_helper = {
                "String": "DecimalText::parseDecimalParts",
                "float64": "FloatToDecimal::float64Parts",
                "float32": "FloatToDecimal::float32Parts",
                "number": "NumberToDecimal::numberParts",
                "complex": "NumberToDecimal::complexParts",
                "ByteBuffer": "DecimalCodec::bidToParts",
                # int128/uint128 → decimal128 is INTO-fallible: exact
                # when < 10^34, else FAILURE — never a silent round. The narrower
                # ints (≤ int64/uint64) stay total exact-widen via _widen_into_decimal.
                "int128": "NumberToDecimal::int128Parts",
                "uint128": "NumberToDecimal::uint128Parts",
            }.get(src_tok or "")
            if _parts_helper is not None:
                from compiler.common.conversions import DECIMAL_PARSE_FN, DECIMAL_PARTS_FIELDS

                # `_parts_helper` names a KERNEL host (`NumberToDecimal`,
                # kernel/src/NumberToDecimal.ev, `MODULE ENVZN`) chosen by this
                # table rather than resolved through the registry, so there is
                # no entry to read the module from and it is stated here.
                return ir.IrConvert(
                    kind=e.kind,
                    value=value,
                    conv_ns=_parts_helper,
                    conv_fn=DECIMAL_PARSE_FN,
                    conv_module="ENVZN",
                    fallible=True,
                    type=target,
                    span=_span(e),
                    parts_fields=DECIMAL_PARTS_FIELDS,
                )
            #   int* → exact widen `Decimal128((__int128)v, 0)`, the same IrCreate
            #   the implicit widen-in emits. TOTAL (every integer fits exactly).
            widened = self._widen_into_decimal(value, e)
            if widened is not None:
                return widened
        # THE `?` SENTINEL IS A FAILURE, AND IT MUST FAIL HERE.
        #
        # `?` is the analyzer's "I could not resolve this type". `_etype` tolerates
        # it where CONTEXT supplies the answer (EMPTY/NONE/pipe-`$=`/foreign), but
        # a conversion has no context to fall back on: the registry is keyed on the
        # source type, so an unresolved source can only ever MISS.
        #
        # What used to happen is the failure mode this guard exists to end. The
        # miss fell through to `entry["x"] if entry else ""`, build_ir stamped an
        # EMPTY ns and fn, and the emitter — which cannot reject a program, and is
        # right not to — faithfully rendered `::(this->length)`. The first
        # component with an opinion was clang, sixty lines and one phase away from
        # the actual defect.
        #
        # NOTE the guard keys on the `?` SENTINEL, never on an empty string:
        # `""` is a LEGITIMATE stamp elsewhere (IrLandingPad writes it for the
        # C++ backend), so "empty" cannot mean "broken" anywhere in this IR.
        #
        # Raising (rather than reporting) is what the phase contract requires:
        # `evir/` holds ZERO report_error/fatal sites, and `driver/stage_guard.py`'s
        # sanctioned catch-all converts an IrBuildError into the located E9039.
        # Same mechanism as builder.py's "build_ir never produces a type-less
        # expression node" total guard — this is that contract extended from
        # `type is None` to `type is unresolved`, which is the same defect
        # wearing a name.
        if src_tok == "?" or tgt_tok == "?":
            _u = "source" if src_tok == "?" else "target"
            raise IrBuildError(
                f"unresolved {_u} type in conversion "
                f"({src_tok or 'none'} -> {tgt_tok or 'none'}): the analyzer left "
                f"the `?` sentinel, so no conversion operator can be resolved",
                node=e,
            )
        entry = self._conv_registry.get((src_tok, tgt_tok))
        return ir.IrConvert(
            kind=e.kind,
            value=value,
            conv_ns=entry["ns"] if entry else "",
            conv_fn=entry["fn"] if entry else "",
            conv_module=entry.get("module", "") if entry else "",
            fallible=entry["fallible"] if entry else False,
            type=target,
            span=_span(e),
        )

    # status / presence ------------------------------------------------------
    def _lower_StatusLit(self, e, ctx=None):
        """Does:    lowers a STATUS literal (`SUCCESS`, `FAILURE("msg")`, ...).
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a StatusLit; `msg` and `code` may be None. ctx: unused.
        Returns: an IrStatusLit with its kind and lowered message and code, typed as the analyzer
                 typed it or `STATUS`, so the node is total where the analyzer did not walk the
                 enclosing body.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering the message or code propagates.
        """
        # A STATUS literal (`SUCCESS`/`FAILURE("msg")`/…) is intrinsically STATUS —
        # self-type it so the node is total even where the analyzer didn't walk the
        # enclosing body (its msg/code sub-exprs are lowered for their own types).
        msg = self.lower_expr(e.msg) if e.msg is not None else None
        code = self.lower_expr(e.code) if getattr(e, "code", None) is not None else None
        return ir.IrStatusLit(
            kind=_STATUS_KIND[e.kind],
            msg=msg,
            code=code,
            type=self._etype(e) or self._lit("STATUS"),
            span=_span(e),
        )

    def _lower_IsStatusExpr(self, e, ctx=None):
        """Does:    lowers a status test: `x IS SUCCESS`, `x IS FAILURE` and the rest.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: an IsStatusExpr. ctx: unused.
        Returns: an IrIsStatus, typed as the analyzer typed it or `boolean`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering the subject propagates.
        """
        # `x IS SUCCESS/FAILURE/…` is intrinsically boolean — self-type it so the
        # node is total even where the analyzer didn't walk the enclosing body.
        return ir.IrIsStatus(
            subject=self.lower_expr(e.expr),
            kind=_STATUS_KIND[e.kind],
            type=self._etype(e) or self._lit("boolean"),
            span=_span(e),
        )

    def _lower_IsValidExpr(self, e, ctx=None):
        """Does:    lowers `x IS [NOT] VALID`.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: an IsValidExpr. ctx: unused.
        Returns: a template's test against `T`, answered by an instance whose `T` is a
                 primitive: an IrBoolLit folded to TRUE (FALSE for NOT), since a primitive always
                 holds a value. Otherwise an IrIsValid, typed as the analyzer
                 typed it or `boolean`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering the subject propagates.
        """
        # `x IS [NOT] VALID` is intrinsically boolean (see _lower_IsStatusExpr).
        subject = self.lower_expr(e.expr)
        st = subject.type
        if (
            getattr(e, "template_param", None) is not None
            and st is not None
            and st.kind is TypeKind.PRIMITIVE
        ):
            # The template's test against `T`, answered by an
            # instance whose `T` is a primitive — a value-class-backed one
            # (`decimal128`) included. A primitive always holds a value, so the
            # test folds; the analyzer admitted it on exactly that ground.
            return ir.IrBoolLit(value=not e.negated, type=self._lit("boolean"), span=_span(e))
        return ir.IrIsValid(
            subject=subject,
            negated=e.negated,
            type=self._etype(e) or self._lit("boolean"),
            span=_span(e),
        )

    # lambda / pipe / raw C++ ------------------------------------------------
    def _lower_LambdaExpr(self, e, ctx=None):
        """Does:    lowers a LAMBDA, a block body or an expression body, stating the outlined
                 function a backend without closures writes for it.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a LambdaExpr. ctx: the slot type, used when the analyzer left it unknown.
        Returns: an IrLambda with the parameters as written; either the lowered, flattened
                 statements (`is_block`) or the lowered body expression; `param_types` and
                 `return_type` from _lambda_signature; and `captures` from lambda_captures.
                 The symbol is stamped later (stamp_symbols).
        Mutates: nothing lasting. Lowering a block body binds its locals in self._scope, and
                 the body is lowered with the parameters in self._lambda_outer; both are
                 restored afterwards, so a body's local does not leak into the frame a later
                 lambda reads.
        Fails:   never.
        Errors:  none of its own; an error lowering the body propagates.
        """
        param_types, return_type = self._lambda_signature(e)
        outer = {**self._scope, **self._lambda_outer}  # the frame the lambda is written in
        saved_scope, saved_outer = dict(self._scope), self._lambda_outer
        self._lambda_outer = {**saved_outer, **{p.name: p.type for p in param_types}}
        try:
            if e.is_block and isinstance(e.body, list):
                body_stmts = self._flat(self.lower_stmt(s) for s in e.body)
                body_expr = None
            else:
                body_stmts = ()
                body_expr = self.lower_expr(e.body)
        finally:
            self._scope, self._lambda_outer = saved_scope, saved_outer
        captures = lambda_captures(
            tuple(e.params), body_stmts if body_expr is None else body_expr, outer, self._self_type
        )
        return ir.IrLambda(
            params=tuple(e.params),
            body_expr=body_expr,
            body_stmts=body_stmts,
            is_block=body_expr is None,
            type=self._etype(e, ctx),
            span=_span(e),
            param_types=param_types,
            return_type=return_type,
            captures=captures,
        )

    def _lambda_signature(self, e):
        """Does:    reads a lambda's parameter types and owed return type from the signature
                 the analyzer recorded for it.
        When:    _lower_LambdaExpr.
        Expects: e: a LambdaExpr; self._lambda_signatures holds its nid when the analyzer
                 typed it against a LAMBDA parameter.
        Returns: (param_types, return_type): one IrParam per name in `e.params`, each a
                 REFERENCE (RefShape.IMMUT) to the signature's type, because the algorithm
                 lends the lambda each value (I.F.v(c)); and the owed type resolved. ((), None)
                 when no signature was recorded or its arity differs; the return is None when
                 the analyzer could not read it (`?`, which it reports as E7030).
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error in resolve_typeref propagates.
        """
        sig = self._lambda_signatures.get(getattr(e, "nid", None))
        if sig is None or len(sig[0]) != len(e.params):
            return (), None

        def resolve(tr):
            """Does:    resolves one signature TypeRef in this body's terms.
            When:    _lambda_signature, for each parameter type and the owed return type.
            Expects: tr: a TypeRef from the analyzer's recorded signature.
            Returns: its ResolvedType, with the enclosing type parameters and constant owner.
            Mutates: nothing.
            Fails:   never.
            Errors:  none of its own; an error in resolve_typeref propagates.
            """
            return resolve_typeref(
                tr, self.u, type_params=self._type_params, const_owner=self._const_owner
            )

        param_types = tuple(
            ir.IrParam(
                name=name,
                type=reference_to(resolve(tr), RefShape.IMMUT),
                ref_shape=RefShape.IMMUT,
            )
            for name, tr in zip(e.params, sig[0])
        )
        rtr = sig[1]
        known = rtr is not None and getattr(rtr, "name", "?") not in ("?", "")
        return param_types, resolve(rtr) if known else None

    def _lower_PipeResultExpr(self, e, ctx=None):
        """Does:    lowers `$=`, `$!` or `$#` to a read of the active pipe temporary.
        When:    lower_expr, through _EXPR_DISPATCH, inside the pipe-IF desugar's body.
        Expects: e: a PipeResultExpr. ctx: the slot type, used for an untyped `$=`.
        Returns: an IrPipeRead: `$!` (the status message) typed String and `$#` (the error code)
                 typed int32, both reading the STATUS slot; `$=` reading success slot 0, typed by
                 the pipe's slot types, else as the analyzer typed it, else `ctx`.
        Mutates: nothing.
        Fails:   an untyped `$=` with no slot types and no `ctx` keeps type None; lower_expr
                 then raises IrBuildError.
        Errors:  never.
        """
        # $=/$!/$# → IrPipeRead over the active pipe temp bound by the step-48
        # pipe-IF desugar. `$!` (status message) is always String and `$#`
        # (errcode) always int32 — fixed, no context needed. `$=` (success slot)
        # takes its type from the enclosing pipe call's resolved slot signature.
        slot_kind = _PIPE_SLOT_KIND[e.kind]
        if e.kind == "status":
            t = self._lit("String")
        elif e.kind == "errcode":
            t = self._lit("int32")
        elif self._pipe_slot_types:
            t = self._pipe_slot_types[0] or self._etype(e, ctx)
        else:
            t = self._etype(e, ctx)
        # $!/$# read the STATUS slot; $= reads the success (value) slot 0.
        idx = self._pipe_status_idx if e.kind in ("status", "errcode") else 0
        return ir.IrPipeRead(
            temp_name=self._pipe_temp_name or "",
            slot_kind=slot_kind,
            slot_index=idx,
            type=t,
            span=_span(e),
        )

    def _lower_ForeignBlockExpr(self, e, ctx=None):
        """Does:    lowers an inline C++ block used as an expression.
        When:    lower_expr, through _EXPR_DISPATCH.
        Expects: e: a ForeignBlockExpr. ctx: the slot type, used when the analyzer left it
                 unknown.
        Returns: an IrForeignExpr carrying the C++ text as written.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return ir.IrForeignExpr(cpp_text=e.cpp_text, type=self._etype(e, ctx), span=_span(e))


def _instance_cell_element(cls):
    """Does:    names the element of a `NativeArray[...]` instance whose element is itself an
             instance (`NativeArray[Array[int32]]`), as that instance's symbol.
    When:    _lower_ArrayCellExpr, choosing a cell's element type.
    Expects: cls: the class being lowered, or None.
    Returns: a TypeRef naming the element instance; None when `cls` is not a NativeArray
             instance or its element is not an instance name.
    Mutates: nothing.
    Fails:   returns None in the cases above; the caller then reads the template arguments.
    Errors:  never.

    Its `template_args` keep the caller's generic spelling (`Array[int32]`), which lowers to
    the generic; the instance's own name carries the element's symbol.
    """
    from compiler.common import template_names
    from compiler.common.ast_nodes import TypeRef

    name = getattr(cls, "name", "") or ""
    if getattr(cls, "template_id", None) != "ENVZN:NativeArray" or "[" not in name:
        return None
    arg = name.split("[", 1)[1].rsplit("]", 1)[0]
    return TypeRef(name=arg) if template_names.is_instance_name(arg) else None
