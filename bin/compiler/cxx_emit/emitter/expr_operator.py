# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/expr_operator.py — ExprOperatorMixin — binary / unary / convert operator emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from compiler.cxx_emit import names as nm
from compiler.common import primitives
from compiler.common.conversions import DECIMAL_PARSE_FN as _DECIMAL_PARSE_FN
from compiler.common.conversions import FOREIGN_SCALAR_FN as _FOREIGN_SCALAR_FN
from compiler.cxx_emit import type_lowering as tl
from compiler.evir import nodes as ir
from compiler.evir import shape_queries as sq
from compiler.common.resolved_type import (
    TypeKind,
    ValueShape,
)

from .support import (
    _BINOP_CPP,
    _BIT_BINARY,
    _INTEGER_PRIMITIVES,
    _SET_OP_METHOD,
    _cpp_int_literal,
)

# ── MIXED-SIGN spellings ────────────────────────────────────────────────────
# Pure SPELLING lookups, not decisions: `IrBinary.sign_mode` already carries the
# verdict from build_ir, and these only turn it into the shim's name. The
# arithmetic halves are the raise wrappers inside `namespace ENVZN`. (The
# COMPARISON half is a pure data template and lives in node_lowering.py, which
# is where every non-computed IrBinary lowering belongs.)
_INTSIGN_ARITH = {"+": "add", "-": "sub", "*": "mul"}
_INTSIGN_SUFFIX = {
    "int8": "i8",
    "int16": "i16",
    "int32": "i32",
    "int64": "i64",
    "int128": "i128",
    "uint8": "u8",
    "uint16": "u16",
    "uint32": "u32",
    "uint64": "u64",
    "uint128": "u128",
}


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class ExprOperatorMixin(_MixinBase):
    # ── operators ─────────────────────────────────────────────────────────────
    # IrBinary / IrUnary / IrPrimCast / the #1b transition nodes (IrGetPointee /
    # IrAddressOf / IrDeref) lower via the canonical node_lowering table — their
    # `_e_Ir*` stubs are retired; the emitter methods below are the computed
    # slots + shared helpers those table rows delegate to.
    def _binary_default(self, e):
        """Does:    lowers a binary operator by its op: `#` to `ev_hash_combine`, then power,
                 rotate, bit-equality, set algebra and floor division to their helpers, and
                 anything else to _checked_or_infix.
        When:    the IrBinary row's default arm (`{rest}`) in node_lowering.py, for an op no
                 explicit variant claims; in practice the class-operand `* == !=` case.
        Expects: e: the IrBinary.
        Returns: the C++ text of the chosen helper.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; NotImplementedError from _checked_or_infix or
                 _emit_power propagates.

        Every op now carries an explicit table variant (pure-template or computed
        slot), so this is reached only through the table's default. Class `+`/`-` are
        desugared to operator-method IrCalls upstream and never reach the emitter. Kept
        complete and DRY (each op in one helper, shared with the table's computed
        slots) so it stays a valid fallback for any op a variant fails to claim.
        """
        # FALLBACK arm of the IrBinary node_lowering table. Every op now carries
        # an explicit table variant (pure-template or computed-slot), so this op
        # dispatch is reached only through the table's `{rest}` default — in practice
        # the class-operand `* == !=` case the value-operand variants exclude (class
        # `+`/`-` are desugared to operator-method IrCalls upstream and never reach
        # the emitter). Kept complete + DRY (each op in one helper, shared with the
        # table's computed slots) so it stays a valid fallback for any op a variant
        # fails to claim.
        op = e.op
        if op == "#":
            return (
                f"ev_hash_combine(static_cast<uint64_t>({self.emit_expr(e.left)}), "
                f"static_cast<uint64_t>({self.emit_expr(e.right)}))"
            )
        if op == "^":
            return self._emit_power(e)
        if op in ("LROTATE", "RROTATE"):
            return self._emit_rotate(e)
        if op in ("BEQUALS", "BNEQUALS"):
            return self._emit_beq(e)
        if op in _SET_OP_METHOD:
            return self._emit_set_op(e)
        if op == "~/":
            return self._emit_floordiv(e)
        return self._checked_or_infix(e)

    def _emit_set_op(self, e):
        """Does:    lowers set algebra `|+|` / `|&|` / `|-|` to a call of the Set's
                 unionWith / intersectionWith / differenceWith, reached by name as a free
                 function.
        When:    node_lowering._bin_setop, the IrBinary row for those ops; and
                 _binary_default.
        Expects: e: the IrBinary; its left operand is a Set.
        Returns: the call's C++ text, re-wrapped into `_ev_unique<Set<…>>` when the left
                 type is a `Set[T]` instance: the methods return a raw `Set<T>*`,
                 as clone() does.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an operand propagates.

        The right operand is the callee's BORROW param (`unionWith(Set[V,H] other)`),
        so it arrives as a `Set<…>*`. This path builds the call itself
        rather than going through the param-aware shaper, so it shapes the operand
        itself with _emit_borrow_arg.
        """
        # Set algebra: |+|/|&|/|-| dispatch to the Set wrapper's
        # unionWith/intersectionWith/differenceWith. The methods return
        # Set[T] → raw Set<T>* (covariant, like clone()), re-wrapped into the
        # owning _ev_unique<Set<T>>.
        # The sole definition of set-algebra lowering (table computed slot).
        method = _SET_OP_METHOD[e.op]
        # The right operand is the callee's BORROW param (`unionWith(Set[V,H]
        # other)`), so it arrives as a `Set<…>*`. This path
        # builds the call itself rather than going through the param-aware
        # shaper, so it has to shape the operand itself.
        lt = e.left.type
        # A Set instance's methods are free functions, reached by name.
        call = self._call_by_name(
            self._receiver_class_start(e.left),
            method,
            self.emit_expr(e.left),
            "->",
            self._emit_borrow_arg(e.right),
            1,
        )
        if (
            lt is not None and lt.decl is not None and sq.template_name_of(lt.decl.name) == "Set"
        ):  # a `Set[T]` instance too
            return f"_ev_unique<{tl.lower_class_name(lt, self.u)}>({call})"
        return call

    def _emit_floordiv(self, e):
        """Does:    lowers floor division `~/` (Part F) to the kernel's `_ev_floordiv<T>`,
                 which floors toward -inf; it is not a C++ operator.
        When:    node_lowering._bin_floordiv, the IrBinary row for `~/`; and
                 _binary_default.
        Expects: e: the IrBinary.
        Returns: `ENVZN::_ev_floordiv<T>(left, right)`, T the result type's C++ name, or
                 `int64_t` when the result type is unknown.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an operand propagates.
        """
        # Part F floor-division → kernel helper (floors toward -inf; not a
        # C++ operator). `/` keeps raw infix. The sole
        # definition of `~/` lowering (table computed slot).
        res = e.type.decl.name if (e.type is not None and e.type.decl is not None) else None
        res_cxx = (primitives.lower(res) if res else None) or "int64_t"
        return (
            f"ENVZN::_ev_floordiv<{res_cxx}>({self.emit_expr(e.left)}, {self.emit_expr(e.right)})"
        )

    def _checked_or_infix(self, e):
        """Does:    lowers an arithmetic, shift or bitwise binary: a wrapping op through
                 _wrap_infix, an op that cannot be PROVEN safe through _checked_arith's
                 kernel helper, and anything else as parenthesized raw infix.
        When:    node_lowering._bin_checked, the IrBinary rows for `/`, `%`, the shifts
                 and BAND / BOR / BXOR; and the endpoint of _binary_default.
        Expects: e: the IrBinary.
        Returns: the C++ text. The octet materialization a result needs is not applied
                 here: it is the `IrCoerce(OCTET_RESULT)` coerce_pass stamps on the node,
                 lowered by _coerce_cast_text.
        Mutates: nothing.
        Fails:   never.
        Errors:  NotImplementedError ("class-operator dispatch (<op>): later 49d") for a
                 class-operand binary with no infix lowering, such as `*`, `==` or `!=`
                 on a class.

        PROVE OR CHECK. Raw C++ `/`, `%`, `<<`, `>>` carry undefined
        behaviour (zero divisor, INT_MIN/-1, over-width count). They route to the
        kernel's checked helpers ONLY where the operand cannot be proven safe; a
        constant non-zero divisor or a constant in-range shift count still emits the
        raw infix operator. Same prove-or-check model as the
        array bounds check / HOTLOOP (I.H.iii(f)). Class `+`/`-` are desugared to the
        operator-method IrCall in build_ir, so they never reach here.
        """
        # The checked-arith / infix tail of IrBinary (the sole definition, table
        # computed slot for `/` `%` and the shifts; also the default arm's endpoint;
        # also BAND/BOR/BXOR's slot, node_lowering.py; the octet
        # materialization every one of those results needs is
        # `IrCoerce(OCTET_RESULT)` on the node, lowered by `_e_IrCoerce`/
        # `_coerce_cast_text` by kind, never applied here).
        #
        # PROVE OR CHECK. Raw C++ `/`, `%`, `<<`, `>>` carry undefined
        # behaviour (zero divisor, INT_MIN/-1, over-width count) and we were emitting them
        # bare, inheriting it. Route to the kernel's checked helpers ONLY where the operand
        # cannot be proven safe; a constant non-zero divisor or a constant in-range shift
        # count still emits the raw infix operator. Same
        # prove-or-check model as the array bounds check / HOTLOOP (I.H.iii(f)).
        # The octet-materialization cast that used to be applied
        # at all three of these return points is now `IrCoerce(OCTET_RESULT)`,
        # stamped by `coerce_pass._wrap_octet_result` on the node itself.
        wrap = self._wrap_infix(e)
        if wrap is not None:
            return wrap
        checked = self._checked_arith(e)
        if checked is not None:
            return checked
        inner = self._binary_infix(e)
        if inner is None:
            # A class-operand binary with no infix C++ lowering. Class `+`/`-` are
            # desugared to the operator-method IrCall upstream in build_ir (the
            # emitter no longer synthesizes operator dispatch — phase-responsibility
            # contract), so they never reach here. Anything else (`*`/`==`/`!=` on a
            # class) has no lowering yet.
            raise NotImplementedError(f"class-operator dispatch ({e.op}): later 49d")
        return f"({inner})"

    # Integer-shaped primitive kinds. FLOAT is deliberately absent: float division is NOT
    # undefined (it yields inf/nan), so it stays raw and never reaches the checked helper.
    _INT_ARITH_KINDS = frozenset({"signed_int", "unsigned_int", "binary", "char"})

    def _int_prim(self, t):
        """Does:    finds the `Primitive` of an INTEGER-shaped primitive type: signed,
                 unsigned, `binary` or char. FLOAT is deliberately absent: float division
                 is not undefined, so it never reaches a checked helper.
        When:    the arithmetic lowerings here: _arith_result_prim, _checked_arith,
                 _emit_rotate, _maybe_cast_octet and _coerce_cast_text.
        Expects: t: a ResolvedType, or None.
        Returns: the Primitive; None for None, a type with no declaration, an unknown
                 name, or a kind outside _INT_ARITH_KINDS.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if t is None or t.decl is None:
            return None
        p = primitives.get(primitives.canonical(t.decl.name) or "")
        if p is None or p.kind not in self._INT_ARITH_KINDS:
            return None
        return p

    @staticmethod
    def _const_int(x):
        """Does:    reads the compile-time value of an integer literal, peeling a unary
                 minus (a negative literal arrives as IrUnary('-', IrIntLit), not a
                 negative IrIntLit).
        When:    _checked_arith, to prove a divisor, a shift count or an identity
                 operand safe.
        Expects: x: an IR expression.
        Returns: the int value; None when the operand is not a literal, that is, when
                 nothing about it can be PROVEN.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if (
            isinstance(x, ir.IrUnary)
            and x.op == "-"
            and isinstance(x.operand, ir.IR_INTEGER_LITERALS)
        ):
            return -x.operand.value
        if isinstance(x, ir.IR_INTEGER_LITERALS):
            return x.value
        return None

    # Wrapping ops (&+ &- &*, I.F.ii(a.iv)) → the ev_wrap*_<t> C intrinsics
    # (EV_wraparith_native.h): the explicit modular escape from the overflow-PANIC
    # default. Type-preserving — the (common) integer result width picks the suffix,
    # and each intrinsic is `static inline` (one machine instruction at -O3). Same
    # lowering for kernel and module emit, and — being an operator, not a namespace
    # call — it carries NO class-dependency edge (unlike a Math.wrapping* call), so
    # the kernel topo-sort is never perturbed.
    _WRAP_OP: ClassVar[dict[str, str]] = {"&+": "add", "&-": "sub", "&*": "mul"}
    _WRAP_SUFFIX: ClassVar[dict[str, str]] = {
        "int8": "i8",
        "int16": "i16",
        "int32": "i32",
        "int64": "i64",
        "int128": "i128",
        "uint8": "u8",
        "uint16": "u16",
        "uint32": "u32",
        "uint64": "u64",
        "uint128": "u128",
        "binary": "u8",
    }

    def _arith_result_prim(self, e):
        """Does:    picks the integer primitive the C++ operation is computed in: the wider
                 of the two operands, unsigned on equal width, matching C++ usual
                 arithmetic conversion.
        When:    _wrap_infix, to choose the wrapping intrinsic's suffix.
        Expects: e: the IrBinary.
        Returns: the Primitive; the other side's when only one side is integer-shaped;
                 None when neither is.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        NOT `e.type`: a `literal OP wide-var` (e.g. `0 &- mag` / `-1 * w`) mis-types to
        the literal's int32, which would size the checked/wrapping helper wrong.
        """
        lp = self._int_prim(getattr(e.left, "type", None))
        rp = self._int_prim(getattr(e.right, "type", None))
        if lp is None:
            return rp
        if rp is None:
            return lp

        def rank(p):
            """Does:    ranks a primitive for the widening choice: bit width first (8 when
                     unset), then unsigned over signed.
            When:    _arith_result_prim, comparing the two operands.
            Expects: p: an integer Primitive.
            Returns: a `(width, signedness)` tuple; signed ranks 0, everything else 1.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return ((p.bit_width or 8), 0 if p.kind == "signed_int" else 1)

        return lp if rank(lp) >= rank(rp) else rp

    def _wrap_infix(self, e):
        """Does:    lowers a wrapping op `&+` / `&-` / `&*` (I.F.ii(a.iv)), the explicit
                 modular escape from the overflow-PANIC default, to its
                 `ev_wrap<op>_<suffix>` C intrinsic.
        When:    _checked_or_infix, before any checked lowering.
        Expects: e: the IrBinary.
        Returns: `ev_wrap<op>_<suffix>(left, right)`, the suffix from the operation's
                 integer width; None when the op is not a wrapping op or the width has no
                 suffix.
        Mutates: nothing.
        Fails:   returns None when this binary is not one it lowers.
        Errors:  never.
        """
        op = self._WRAP_OP.get(e.op)
        if op is None:
            return None
        p = self._arith_result_prim(e)
        suffix = self._WRAP_SUFFIX.get(p.name) if p is not None else None
        if suffix is None:
            return None
        return f"ev_wrap{op}_{suffix}({self.emit_expr(e.left)}, {self.emit_expr(e.right)})"

    def _checked_arith(self, e):
        """Does:    lowers `+ - * / % LSHIFT RSHIFT ASHIFT` to the kernel's checked helper,
                 unless the operation is PROVABLY safe (a constant divisor, an in-range
                 shift count, an identity `+ - *`), which stays raw infix at zero cost.
                 This is the overflow-PANIC default of I.F.ii(a.iii).
        When:    _checked_or_infix, after _wrap_infix declines.
        Expects: e: the IrBinary.
        Returns: the helper call's C++ text: `ev_fmod_f64` / `ev_fmod_f32` for a float
                 `%`; `_ev_proven_*` when build_ir stamped `overflow_proven`;
                 `_ev_checkadd/sub/mul` at the widest of the result and operand widths,
                 through `uint8_t` and back for a `binary` result; the mixed-sign
                 `ev_check_intsign_*` shim when `sign_mode` is set; `_ev_checkdiv` /
                 `_ev_checkmod`; `_ev_shl` / `_ev_shr`, with the unsigned round-trip that
                 makes RSHIFT logical on a signed operand. None when the op is
                 not policed or is proven safe, so the caller emits raw infix.
        Mutates: nothing.
        Fails:   returns None for a non-integer left operand (float, number, decimal,
                 class), and for a `+ - * / %` whose right operand is not an integer
                 (an `overflow_proven` `+ - *` excepted).
        Errors:  none of its own; an error emitting an operand propagates.

        The explicit modular escape is `&+ &- &*`, routed earlier in _wrap_infix. The
        overflow-proven arm is deliberately scoped to `+ - *`: `/ % LSHIFT RSHIFT ASHIFT`
        guard UB, not overflow, and no overflow proof may switch them off.
        `_ev_proven_*` rather than raw `a + b` gives the elision a RUNTIME ORACLE under
        -DEV_VERIFY_ELISION (EV_numeric.hpp).
        """
        op = e.op
        if op not in ("+", "-", "*", "/", "%", "LSHIFT", "RSHIFT", "ASHIFT"):
            return None
        # `%` ON FLOATS HAS NO RAW FORM — and this must be decided BEFORE the
        # integer-primitive guard below, which returns early for a float operand.
        # That early return is right for every other op here (a float `+ - * /` is
        # a valid C++ infix), and it is what let `a % b` on two doubles reach clang
        # as "invalid operands to binary expression" wrapped in E9028.
        # `%` is defined on int AND float by I.F.ii(a.ii); this is its float form,
        # the libm binding in `kernel/native/EV_floatmod_native.h`.
        #
        # Keyed on the RESULT type, matching `_emit_power`'s float64 arm rather
        # than inspecting operands: a mixed `float32 % float64` already carries its
        # promoted type on `e.type`, so one test covers the widening cases too.
        if op == "%":
            _rn = e.type.decl.name if (e.type is not None and e.type.decl is not None) else None
            if _rn == "float64":
                return (
                    f"ev_fmod_f64(static_cast<double>({self.emit_expr(e.left)}), "
                    f"static_cast<double>({self.emit_expr(e.right)}))"
                )
            if _rn == "float32":
                return (
                    f"ev_fmod_f32(static_cast<float>({self.emit_expr(e.left)}), "
                    f"static_cast<float>({self.emit_expr(e.right)}))"
                )

        lp = self._int_prim(getattr(e.left, "type", None))
        if lp is None:
            return None  # float / number / decimal / class → untouched

        if op in ("+", "-", "*"):
            # Overflow-PANIC default: integer `+ - *` route to the checked helper unless
            # both operands are integer AND the op is a can't-overflow identity. A float
            # operand makes it a float op (IEEE ±inf, no overflow) → raw.
            #
            # ANALYZER STAMP (read-only — the emitter decides nothing here). When
            # analyze/loop_elision proved this operation cannot overflow its result
            # width, build_ir set `overflow_proven` and we emit through the PROVEN
            # seam. Deliberately scoped to the `+ - *` arm: `/ % LSHIFT RSHIFT ASHIFT`
            # guard UB (zero divisor, INT_MIN/-1, over-width count), not overflow, and
            # no overflow proof may switch them off.
            #
            # `_ev_proven_*` rather than raw `a + b` so the elision has a RUNTIME
            # ORACLE: in an ordinary build it inlines to exactly the raw operation,
            # and under -DEV_VERIFY_ELISION it re-checks the predicate the analyzer
            # claimed and counts violations (EV_numeric.hpp). A dropped check is a
            # silent overflow-PANIC hole otherwise — nothing else in the suite can
            # see one, because the emitted C++ stays perfectly valid.
            if getattr(e, "overflow_proven", False):
                proven = {"+": "_ev_proven_add", "-": "_ev_proven_sub", "*": "_ev_proven_mul"}[op]
                raw = (
                    f"ENVZN::{proven}("
                    f"{self._emit_value_operand(e.left)}, "
                    f"{self._emit_value_operand(e.right)})"
                )
                return raw
            if self._int_prim(getattr(e.right, "type", None)) is None:
                return None
            lv, rv = self._const_int(e.left), self._const_int(e.right)
            if op == "*" and (lv in (0, 1) or rv in (0, 1)):
                return None  # x*0 / x*1 cannot overflow (x*-1 CAN → checked)
            if op == "+" and (lv == 0 or rv == 0):
                return None  # x+0 / 0+x identity
            if op == "-" and rv == 0:
                return None  # x-0 identity
            helper = {"+": "_ev_checkadd", "-": "_ev_checksub", "*": "_ev_checkmul"}[op]
            # NAME THE RESULT WIDTH. Without it the helper checks at
            # `decltype(a + b)` — C++'s usual arithmetic conversions — which for
            # any result narrower than `int` is WIDER than the type Envzn gave the
            # expression. The check then passes and the store truncates silently:
            # `int8 a = 100  int8 c = a + a` produced -56 with no PANIC. The
            # analyzer already decided this width (receiver-driven widening);
            # the emitter's job is to say it out loud.
            # WIDEST OF (result, left, right) — not the result type alone.
            # `build_ir` defaults an untyped IntLit to int32 independently of what
            # the analyzer decided, so an IR result type can be NARROWER than its
            # own operands. Naming that as the check width truncates the operands
            # before checking them: `int64 lim = -9223372036854775807 - 1` emitted
            # `_ev_checksub<int32_t>` and PANICked on every call, which took
            # `String INTO int64` down entirely (even "123" failed). Taking the widest preserves
            # the case this exists for — `int8 c = a + a`, where operands and result are all
            # int8, still checks at 8 — while never checking narrower than the inputs.
            _cands = [self._int_prim(getattr(x, "type", None)) for x in (e, e.left, e.right)]
            _cands = [p for p in _cands if p is not None and p.bit_width is not None]
            rp = max(_cands, key=lambda p: p.bit_width) if _cands else None
            # AN OCTET CHECKS AT ITS INTEGER. I.D(c.i) gives `binary` addition and
            # subtraction, and I.F.ii makes them overflow-checked like any
            # integer's — but `binary` lowers to a one-field STRUCT
            # (EV_binary.hpp), and `__builtin_add_overflow` takes only integer
            # types, so `_ev_checkadd<binary>` does not compile. The check runs at
            # the octet's own width as `uint8_t` (`0xFF + 0x01` PANICs, exactly as
            # `int8 c = a + a` checks at 8) and the result is wrapped back into
            # the octet through its explicit constructor. Surfaced the moment the
            # analyzer began typing `0x30 + nibble` as `binary`.
            # The operands are cast to the integer TOO: the helper's `W`
            # selection spells `decltype(a - b)` even when R is given, and
            # `binary - binary` is ambiguous in C++ (the struct declares no
            # arithmetic — only the bit family, on purpose).
            if rp is not None and rp.kind == "binary":
                checked = (
                    f"ENVZN::{helper}<uint8_t>("
                    f"static_cast<uint8_t>({self._emit_value_operand(e.left)}), "
                    f"static_cast<uint8_t>({self._emit_value_operand(e.right)}))"
                )
                return f"static_cast<binary>({checked})"
            # MIXED-SIGN `+ - *`. The helper above casts BOTH
            # operands to the check width before checking, so it is exact only
            # when both fit it; where they do not, the cast destroys the value
            # the check was meant to range-check. build_ir stamped that case.
            # The work moves to the wide accumulator: compute in a type big
            # enough to be exact, range-check INTO the destination, panic if it
            # does not fit. `rsub` exists because the C function takes
            # `(signed, unsigned)` and `u - s` cannot be spelled by swapping.
            if e.sign_mode and rp is not None:
                sfx = _INTSIGN_SUFFIX.get(rp.name)
                if sfx:
                    lhs = self._emit_value_operand(e.left)
                    rhs = self._emit_value_operand(e.right)
                    if e.sign_mode == "su":  # left is the signed one
                        name, a, b = _INTSIGN_ARITH[op], lhs, rhs
                    elif op == "-":  # u - s: rsub takes (u, s)
                        name, a, b = "rsub", lhs, rhs
                    else:  # + and * commute
                        name, a, b = _INTSIGN_ARITH[op], rhs, lhs
                    return f"ENVZN::ev_check_intsign_{name}_{sfx}({a}, {b})"
            targ = f"<{primitives.lower(rp.name)}>" if rp is not None else ""
            return (
                f"ENVZN::{helper}{targ}("
                f"{self._emit_value_operand(e.left)}, {self._emit_value_operand(e.right)})"
            )

        if op in ("/", "%"):
            rp = self._int_prim(getattr(e.right, "type", None))
            if rp is None:
                return None  # mixed float divide → raw, not UB
            rv = self._const_int(e.right)
            # A non-zero constant divisor can only trip the INT_MIN/-1 arm; -1 is the one
            # constant that still needs the guard on a signed operand.
            if rv is not None and rv != 0 and not (rv == -1 and lp.kind == "signed_int"):
                return None  # PROVEN safe → raw infix
            res = e.type.decl.name if (e.type is not None and e.type.decl is not None) else None
            res_cxx = (primitives.lower(res) if res else None) or primitives.lower(lp.name)
            helper = "_ev_checkdiv" if op == "/" else "_ev_checkmod"
            return (
                f"ENVZN::{helper}<{res_cxx}>({self.emit_expr(e.left)}, {self.emit_expr(e.right)})"
            )

        # Shifts. Legal count range is [0, W) where W is the DECLARED operand width.
        width = lp.bit_width or 8  # byte/binary carry bit_width=None → uint8_t
        nv = self._const_int(e.right)
        # I.F.ii(c.iii) draws a distinction C++ does not: `RSHIFT` is LOGICAL
        # (zero-filled) and `ASHIFT` is ARITHMETIC (sign-filled). C++ `>>` on a
        # signed operand is arithmetic, so lowering both to `>>` made the two
        # keywords produce identical results and `RSHIFT` silently sign-extended
        # — `(0-16) RSHIFT 2` gave -4 where the rule says 1073741820. The fix is
        # the unsigned round-trip: shift as the unsigned counterpart, cast back.
        # On an UNSIGNED operand `>>` already zero-fills, so nothing changes
        # there, and `ASHIFT` keeps the plain `>>` that is its whole meaning.
        logical_on_signed = op == "RSHIFT" and lp.kind == "signed_int"
        if nv is not None and 0 <= nv < width and not logical_on_signed:
            return None  # PROVEN safe → raw infix (the common case:
            # every constant-count shift in SipHash, the
            # byte-FNV hash, the dictionaries — zero cost)
        t_cxx = primitives.lower(lp.name)
        if logical_on_signed:
            # `int32` → `uint32`; the table pairs every signed width with a `u`-
            # prefixed counterpart of the same bit width, int128 included.
            u_cxx = primitives.lower("u" + lp.name)
            L, R = self.emit_expr(e.left), self.emit_expr(e.right)
            if nv is not None and 0 <= nv < width:
                # Count proven in range: no guard, just the round-trip. Keeps the
                # zero-cost property the constant-count path exists for.
                return f"static_cast<{t_cxx}>(static_cast<{u_cxx}>({L}) >> {R})"
            return f"static_cast<{t_cxx}>(ENVZN::_ev_shr<{u_cxx}>(static_cast<{u_cxx}>({L}), {R}))"
        helper = "_ev_shl" if op == "LSHIFT" else "_ev_shr"
        return f"ENVZN::{helper}<{t_cxx}>({self.emit_expr(e.left)}, {self.emit_expr(e.right)})"

    def _emit_rotate(self, e):
        """Does:    lowers `LROTATE` / `RROTATE` to `std::rotl` / `std::rotr`, which take only
                 an unsigned operand: a signed operand rotates as its unsigned counterpart
                 and is cast back.
        When:    node_lowering._bin_rotate, the IrBinary row for the rotates; and
                 _binary_default.
        Expects: e: the IrBinary.
        Returns: the bare call for an unsigned or non-integer left operand; otherwise
                 the call wrapped in the unsigned round-trip.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an operand propagates.

        I.F.ii(c.iii)'s `int32 rot = value LROTATE 8`: emitting the bare call handed
        clang `std::rotl(int32_t, …)`, which it refuses. Every
        count is defined: a rotate wraps modulo the width.
        """
        fn = "std::rotl" if e.op == "LROTATE" else "std::rotr"
        L, R = self.emit_expr(e.left), self.emit_expr(e.right)
        lp = self._int_prim(getattr(e.left, "type", None))
        if lp is None or lp.kind != "signed_int":
            return f"{fn}({L}, {R})"
        t_cxx, u_cxx = primitives.lower(lp.name), primitives.lower("u" + lp.name)
        return f"static_cast<{t_cxx}>({fn}(static_cast<{u_cxx}>({L}), {R}))"

    def _emit_power(self, e):
        """Does:    lowers `base ^ exp` by its RESULT type: `_ev_pow` at double for float64
                 and float32, `ev_ipow` at the result's C++ type for an integer.
        When:    node_lowering._bin_power, the IrBinary row for `^`; and _binary_default.
        Expects: e: the IrBinary.
        Returns: the C++ call text.
        Mutates: nothing.
        Fails:   never.
        Errors:  NotImplementedError ("power on non-numeric (analyzer should reject)")
                 for any other result type: a compiler bug, never a user error.

        float32 lands here too: a FLOAT slot widens an integer power to
        that slot's type (`float32 c = a ^ b`). `_ev_pow` is double-only (the libm
        binding), so the computation is done at double and the narrowing to float is
        the ordinary C++ conversion at the assignment.
        """
        rname = e.type.decl.name if (e.type is not None and e.type.decl is not None) else None
        lhs, rhs = self.emit_expr(e.left), self.emit_expr(e.right)
        if rname in ("float64", "float32"):
            # float32 lands here too: a FLOAT slot widens an integer power to
            # that slot's type (`float32 c = a ^ b`), so the result type can be
            # float32 and must not fall through to the raise below as E9039. `_ev_pow` is
            # double-only (the libm binding), so the computation is done at double and the
            # narrowing to float is the ordinary C++ conversion at the assignment — exact for
            # every value a float32 can hold.
            return f"ENVZN::_ev_pow(static_cast<double>({lhs}), static_cast<double>({rhs}))"
        if rname in _INTEGER_PRIMITIVES:
            cpp = primitives.lower(rname)
            return f"ev_ipow(static_cast<{cpp}>({lhs}), static_cast<{cpp}>({rhs}))"
        raise NotImplementedError("power on non-numeric (analyzer should reject)")

    def _emit_beq(self, e):
        """Does:    lowers BEQUALS / BNEQUALS: bit equality through `std::bit_cast<uintNN>` for
                 float32 / float64, so `NaN BEQUALS NaN` is true and `0.0 BEQUALS -0.0` is
                 false; plain `==` / `!=` otherwise (for integers BEQUALS is `==`).
        When:    node_lowering._bin_beq, the IrBinary row for those ops; and
                 _binary_default.
        Expects: e: the IrBinary.
        Returns: the parenthesized comparison. One known float side fixes the width; a
                 float32 and a float64 together fall back to `==` / `!=`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an operand propagates.

        Falling back to `==` whenever EITHER operand type is unknown would silently degrade
        float bit-equality to value equality on an unresolved operand. A BEQUALS the analyzer
        accepted has same-typed operands, so one known float side fixes the width even if the
        other was left unresolved.
        """
        cpp_op = "==" if e.op == "BEQUALS" else "!="
        ln = (
            e.left.type.decl.name
            if (e.left.type is not None and e.left.type.decl is not None)
            else None
        )
        rn = (
            e.right.type.decl.name
            if (e.right.type is not None and e.right.type.decl is not None)
            else None
        )
        L, R = self.emit_expr(e.left), self.emit_expr(e.right)
        names = (ln, rn)
        if "float64" in names and "float32" not in names:
            return f"(std::bit_cast<uint64_t>({L}) {cpp_op} std::bit_cast<uint64_t>({R}))"
        if "float32" in names and "float64" not in names:
            return f"(std::bit_cast<uint32_t>({L}) {cpp_op} std::bit_cast<uint32_t>({R}))"
        return f"({L} {cpp_op} {R})"

    def _neg_bigint_literal(self, e):
        """Does:    folds the sign into the literal of `-(<literal past INT64_MAX>)`, whose
                 `ull` / __int128 form would negate with the wrong sign in unsigned
                 arithmetic.
        When:    node_lowering._un_bigint, the IrUnary row for that negation.
        Expects: e: the IrUnary; its operand is an integer literal.
        Returns: _cpp_int_literal's text for the negated value.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        # `-(<literal past INT64_MAX>)`: the literal alone takes a `ull`/__int128
        # form that negates with the WRONG sign in unsigned arithmetic (mod 2^64).
        # Fold the sign into a correctly-typed literal instead of prefixing `-`. This is
        # the sole definition of this sign-fold (table computed slot).
        return _cpp_int_literal(-e.operand.value)

    def _e_IrDuplicate(self, e):
        """Does:    lowers `DUPLICATE x` to the kernel deep-copy helper that fits the
                 operand's shape.
        When:    lower_node's IrDuplicate row, through emit_expr.
        Expects: e: the IrDuplicate; `e.type` is the referent's type (build_ir already
                 peeled any REFERENCE).
        Returns: `_ev_duplicate_borrow<T>(x)` for a type-parameter borrow (a
                 `REFERENCE K`, or a bare type-param param in
                 self._cur_borrowed_class_params), which defers the handle-or-value
                 choice to instantiation;
                 `_ev_duplicate_ref<T>(x)` for a BORROW-shaped operand; otherwise the
                 by-value `_ev_duplicate(x)`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the operand propagates.

        The value-vs-reference SHAPE decision is made UPSTREAM in build_ir: a `=@` REFERENCE
        local, a handle-ABI borrow param, or the IrElementRef build_ir inserts for `DUPLICATE
        arr[i]` is a BORROW. The type-parameter test is keyed on the operand's TYPE, not its
        value_shape: the shape stays VALUE_REF because the C++ form is not known until
        instantiation.
        """
        # `DUPLICATE x` → the kernel deep-copy helper. The value-vs-reference SHAPE
        # decision is made UPSTREAM in build_ir, not here: a BORROW
        # operand — a `=@` REFERENCE local, a handle-ABI borrow param, or the
        # IrElementRef transition build_ir inserts for a `DUPLICATE arr[i]` storage
        # cell — routes to the sister `_ev_duplicate_ref<T>` (T explicit, non-deduced
        # under a `const _ev_underlying_t<T>*`). The storage is the node's own referent
        # type `e.type` (build_ir already peeled any REFERENCE) — uniform across all
        # three former sub-branches, which each computed `lower_storage(referent T)`.
        # Every other operand (owning handle / value / `const T&` reference) binds the
        # by-value `_ev_duplicate`.
        v = e.value
        # `DUPLICATE` of a TYPE-PARAMETER borrow (`REFERENCE K`, lowered
        # to `_ev_borrow_t<K>`). Keyed on the operand's TYPE, not its value_shape:
        # the shape stays VALUE_REF because the C++ form is not known until
        # instantiation, so only the type says "this is a borrowed K".
        # `_ev_duplicate_borrow<K>` defers the handle-vs-value choice to an
        # `if constexpr` at instantiation.
        vt = getattr(v, "type", None)
        _tp_borrow = (
            (
                vt is not None
                and vt.kind is TypeKind.REFERENCE
                and vt.inner is not None
                and vt.inner.kind is TypeKind.TYPE_PARAM
            )
            # A BARE type-param param is also a borrow now, registered by
            # decl_method._param. `DUPLICATE value` inside `appendCopy`/`insertCopy`
            # reaches here and must clone through the borrow — that clone is the
            # ONE copy those methods promise, the call-site duplicate having gone.
            or (
                vt is not None
                and vt.kind is TypeKind.TYPE_PARAM
                and isinstance(v, ir.IrVarRef)
                and nm.cxx_spelling(v) in self._cur_borrowed_class_params
            )
        )
        if _tp_borrow:
            return (
                f"ENVZN::_ev_duplicate_borrow<{tl.lower_storage(e.type, self.u)}>"
                f"({self.emit_expr(v)})"
            )
        if getattr(v, "value_shape", None) is ValueShape.BORROW:
            storage = tl.lower_storage(e.type, self.u)
            return f"ENVZN::_ev_duplicate_ref<{storage}>({self.emit_expr(v)})"
        return f"ENVZN::_ev_duplicate({self.emit_expr(v)})"

    @staticmethod
    def _conv_from_is_handle_abi(conv_fn: str) -> bool:
        """Does:    tests whether a conversion free function's resolved FROM type is a
                 handle-ABI class (String or ByteBuffer).
        When:    _e_IrConvert, for a source that is a REFERENCE to a type parameter.
        Expects: conv_fn: build_ir's registry name `_cv_<into|as>__<From>__<To>`, or ""
                 or None.
        Returns: True when the middle `__` segment is `String` or `ByteBuffer`; False
                 otherwise, including for a name with fewer than three segments.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        parts = (conv_fn or "").split("__")
        return len(parts) >= 3 and parts[1] in ("String", "ByteBuffer")

    def _emit_conv_source(self, value) -> str:
        """Does:    emits the source argument of an `AS` / `INTO` conversion: a class or
                 interface source (or a REFERENCE to one) through the borrow adapter, any
                 other source by its own by-value shape.
        When:    _e_IrConvert, for a registry conversion and for the decimal128 parse.
        Expects: value: the source IR expression.
        Returns: the argument's C++ text: _emit_borrow_arg's for a class source (a handle
                 becomes `.get()`, a `=@`-bound REFERENCE String passes through, an array
                 element yields its slot pointer), otherwise emit_expr's.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the source propagates.

        Since the borrow-ABI unification a heap-class conversion FROM param is a `T*`
        borrow; this is what lets a `REFERENCE T r =@ arr[i]` reach a conversion
        operator.
        """
        t = getattr(value, "type", None)
        inner = t.inner if (t is not None and t.kind is TypeKind.REFERENCE) else t
        if (
            inner is not None
            and not inner.is_wrapper
            and inner.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
        ):
            return self._emit_borrow_arg(value)
        return self.emit_expr(value)

    def _emit_foreign_scalar_convert(self, e) -> str:
        """Does:    renders a conversion into or out of a FOREIGN_TYPE scalar.
        When:    _e_IrConvert, for an IrConvert build_ir tagged FOREIGN_SCALAR_FN.
        Expects: e: the IrConvert; its `type` is the destination, `fallible` true for AS.
        Returns: C++ text: a widening cast for the total `INTO int128`; for an `AS`, a
                 `(D | STATUS)` tuple that is FAILURE when the value does not survive the
                 round trip or would change sign, never a silent truncation.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        The same two tests as `call_core._c_abi_checked`, answering STATUS instead of
        raising. Signedness is asked as `T(-1) < T(0)`, not `std::is_signed_v`: under
        `-std=c++20` libstdc++ does not count `__int128` as an arithmetic type.
        """
        src = self.emit_expr(e.value)
        dst = tl.lower_storage(e.type, self.u)
        if not e.fallible:
            return f"static_cast<{dst}>({src})"
        return (
            f"[&]() -> _EvTuple<{dst}, _EvStatus> {{ "
            f"auto _v = {src}; using _V = decltype(_v); using _D = {dst}; "
            "constexpr bool _vs = _V(-1) < _V(0); constexpr bool _ds = _D(-1) < _D(0); "
            "_D _c = static_cast<_D>(_v); bool _ok = static_cast<_V>(_c) == _v; "
            "if constexpr (_vs && !_ds) { if (_v < _V(0)) _ok = false; } "
            "if constexpr (!_vs && _ds) { if (_c < _D(0)) _ok = false; } "
            "if (!_ok) return _EvMakeTuple(_D{}, _STATUS_FAILURE("
            '"AS: the value does not fit the destination type on this platform")); '
            "return _EvMakeTuple(_c, _STATUS_SUCCESS()); }()"
        )

    def _e_IrConvert(self, e):
        """Does:    lowers `value AS T` / `value INTO T` to the conversion build_ir resolved.
        When:    lower_node's IrConvert row, through emit_expr.
        Expects: e: the IrConvert; `conv_fn`, `conv_ns` and `conv_module` name the
                 resolved conversion.
        Returns: the C++ text: _emit_foreign_scalar_convert's for FOREIGN_SCALAR_FN; for
                 DECIMAL_PARSE_FN, a lambda that calls the parts helper named in
                 `conv_ns` and builds `Decimal128(coeff, exp)` into a `(decimal128 |
                 STATUS)` tuple, or passes the STATUS on; otherwise
                 `<ns>::<host>::<fn>(source)`, qualified by the host's module unless it
                 is the kernel, wrapped into `_ev_unique<T>` for a TOTAL class or
                 interface target (the raw `T*` class-return rule). A fallible
                 conversion reaches here only in a pipe condition, as a bare call.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the source propagates.

        A source that is a REFERENCE to a type parameter whose FROM type is a
        handle-ABI class (`WHEN K IS String` in `SipHasher.hashKey`) passes straight
        through: `REFERENCE K` lowers to `_ev_borrow_t<K>`, already a
        `const String*`. A FROM type of `binary` casts the source to `binary`, read off
        the conversion's NAME, since the IR type can say `binary` while the C++ says
        `int`.
        """
        # Compiler-assembled conversion INTO decimal128 (DECIMAL_PARSE_FN
        # sentinel): the kernel can't construct a value-class primitive, so build
        # it inline — call the kernel parts-helper named in conv_ns (String →
        # DecimalText::parseDecimalParts, float* → FloatToDecimal::floatNParts),
        # which returns a (DecimalParts | STATUS); on success build
        # Decimal128(coeff, exp) (the literal path's construction), else propagate
        # the STATUS. Returns the `(decimal128|STATUS)` tuple the pipe machinery
        # consumes.
        if e.conv_fn == _FOREIGN_SCALAR_FN:
            return self._emit_foreign_scalar_convert(e)
        if e.conv_fn == _DECIMAL_PARSE_FN:
            # The parts-helper takes its source as a borrow (`DecimalText::
            # parseDecimalParts(const String*)`), so a String source needs the borrow
            # adapter (`.get()` on a handle/literal) — bare emit_expr passed a handle
            # where the `const String*` borrow wants a pointer. A float* source keeps
            # its by-value shape (`_emit_conv_source` leaves non-class sources bare).
            src = self._emit_conv_source(e.value)
            # The fields the INIT takes, in order, as build_ir stated them.
            coeff, exp = e.parts_fields
            return (
                "[&]() -> _EvTuple<Decimal128, _EvStatus> { "
                f"auto __dp = {e.conv_ns}({src}); "
                "if (_EvGet<1>(__dp).kind == _EvStatus::StatusKind::SUCCESS) { "
                "DecimalParts __p = _EvGet<0>(__dp); "
                f"return _EvMakeTuple(Decimal128(__p.{coeff}, __p.{exp}), "
                "_STATUS_SUCCESS()); } "
                "return _EvMakeTuple(Decimal128(), _EvGet<1>(__dp)); }()"
            )
        # `value AS T` / `value INTO T` → the resolved conversion free function
        # `<ns>::<fn>(value)` (build_ir already resolved the registry entry).
        # A TOTAL class/interface-target conversion returns a raw T* (universal
        # class-return rule) → wrap into the owning handle. Fallible conversions reach
        # here only in a pipe condition (bare call). [conversions]
        src = self._emit_conv_source(e.value)
        # A GENERIC `REFERENCE K` source whose resolved FROM type (encoded in conv_fn
        # `_cv_<kind>__<From>__<To>`) is a handle-ABI class — the `WHEN K IS String`
        # narrowing in a generic like `SipHasher.hashKey`.
        #
        # `REFERENCE K` lowers to `_ev_borrow_t<K>`, which at a heap-class
        # instantiation IS ALREADY `const String*`. Calling `.get()` on it would ask
        # for a member of a pointer ("no member named 'get' in String"). The borrow
        # is the value itself, so it passes straight through.
        vt = getattr(e.value, "type", None)
        if (
            vt is not None
            and vt.kind is TypeKind.REFERENCE
            and vt.inner is not None
            and vt.inner.kind is TypeKind.TYPE_PARAM
            and self._conv_from_is_handle_abi(e.conv_fn)
        ):
            src = self.emit_expr(e.value)
        # A conversion whose FROM type is the octet takes a `binary` parameter,
        # and the argument may well have emitted as an integer: `(0x30 + nibble)`
        # is TYPED `binary` by the analyzer but lowers through
        # `_ev_checkadd<int32_t>`, because the operands widen for the addition.
        # So the IR type cannot be consulted here — it says `binary` while the
        # C++ says `int`. The conversion's own NAME carries the answer:
        # `_cv_<kind>__<From>__<To>`, and build_ir wrote it from the resolved
        # operator, so it is the one statement of the FROM type that cannot drift.
        _parts = e.conv_fn.split("__")
        if len(_parts) >= 3 and _parts[1] == "binary":
            src = f"static_cast<binary>({src})"
        # QUALIFY BY THE HOST'S MODULE. This was an UNQUALIFIED name, which
        # resolved only because the emitted code sits inside `namespace ENVZN`
        # and every conversion host in the tree today is also in ENVZN. The
        # first user module declaring `CONVERSIONS MyConverter` would emit
        # `MyConverter::_cv_into__Foo__String(...)` inside `namespace ENVZN` and
        # either fail to compile or — worse — bind to something else that
        # happened to match. `conv_module` (build_ir, from the registry) is the
        # host's declaring module, which is NOT the target type's module: the
        # two coincide across the kernel and diverge for a user conversion
        # producing a kernel type.
        #
        # Same convention as every other qualified name here: a non-kernel
        # module is qualified, the kernel stays bare because it is already in
        # scope via `using namespace ENVZN`. So this changes no emit today and
        # removes the dependence on ambient lexical scope tomorrow.
        _cv_ns = self._wrap_namespace(
            e.conv_ns, include_kernel=False, module=getattr(e, "conv_module", "") or None
        )
        _host = f"{_cv_ns}::{e.conv_ns}" if _cv_ns else e.conv_ns
        call = f"{_host}::{e.conv_fn}({src})"
        t = e.type
        if (
            not e.fallible
            and t is not None
            and not t.is_wrapper
            and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
        ):
            base = tl.lower_class_name(t, self.u)
            # qualify an explicit-dep target but NOT the kernel (kernel
            # String/etc stay bare, in scope via `using namespace ENVZN`).
            # (A type of another module is already qualified by lower_class_name.)
            if t.decl is not None and tl.cxx_qualifier(t.decl, self.u) is None:
                ns = self._wrap_namespace(t.decl.name, include_kernel=False, module=t.decl.module)
                if ns:
                    base = f"{ns}::{base}"
            return f"_ev_unique<{base}>({call})"
        return call

    def _binary_infix(self, e: ir.IrBinary) -> str | None:
        """Does:    builds `L op R` (no outer parens) for an infix binary op.
        When:    _checked_or_infix, for the raw-infix tail.
        Expects: e: the IrBinary.
        Returns: the infix text. A bit op keeps its operands bare; an arithmetic,
                 comparison or logical op emits each operand through _octet_operand. None
                 for a function-form op (`#`, `^`, `~/`, the rotates, BEQUALS, BNEQUALS),
                 and for `+ - * / % == !=` with a class operand.
        Mutates: nothing.
        Fails:   returns None when the op has no bare-infix lowering.
        Errors:  none of its own; an error emitting an operand propagates.

        Arithmetic and comparison widen an octet to a number: `binary` is a scoped
        enum and combines with nothing but itself, so a bare `c >= 0x41` would be
        rejected for a comparison the analyzer accepted. Bit ops stay
        octet-to-octet, the distinction I.D.i(b.i) draws.
        """
        op = e.op
        if op in (
            "#",
            "^",
            "~/",
            "LROTATE",
            "RROTATE",
            "BEQUALS",
            "BNEQUALS",
        ):  # `??` is not Envzn
            return None
        if op in ("+", "-", "*", "/", "%", "==", "!=") and sq.has_class_operand(e):
            return None
        # bitwise ops emit operands bare; arithmetic/comparison/logical operands
        # go through _emit_value_operand (deref handle locals; static_cast value-
        # array primitive subscripts).
        if op in _BIT_BINARY:
            return f"{self.emit_expr(e.left)} {_BIT_BINARY[op]} {self.emit_expr(e.right)}"
        cpp = _BINOP_CPP.get(op, op)
        # ARITHMETIC / COMPARISON widen an octet to a number — `c - 0x41` is
        # emitted by build_ir as `_ev_checksub<int32_t>(c, 0x41)`, i.e. the
        # analyzer already decided this is int32 work. The operand has to say so
        # in C++ too: `binary` is a scoped enum and combines with nothing but
        # itself, so a bare `c >= 0x41` is rejected for a comparison the analyzer
        # accepted. BIT ops are untouched above and stay octet-to-octet, which is
        # the distinction I.D.i(b.i) draws.
        return (
            f"{self._octet_operand(e.left, e.right)} {cpp} {self._octet_operand(e.right, e.left)}"
        )

    def _octet_operand(self, side, other) -> str:
        """Does:    emits one arithmetic or comparison operand, widened out of the octet when
                 the OTHER side is not one.
        When:    _binary_infix, for each operand.
        Expects: side: the operand to emit. other: the opposite operand.
        Returns: the operand's text, cast to `uint8_t` when it is a `binary` and the
                 other is not; otherwise as _emit_value_operand gives it.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the operand propagates.

        The cast is to the octet's OWN underlying type, not the other operand's: the
        other side is often a literal whose IR type is unreadable here, and `uint8_t`
        combines with any integer under the ordinary promotions, which is exactly the
        widening the analyzer applied.
        """
        out = self._emit_value_operand(side)
        st = getattr(side, "type", None)
        ot = getattr(other, "type", None)

        def _octet(t) -> bool:
            """Does:    tests whether a type is the octet `binary`.
            When:    _octet_operand, for both operands.
            Expects: t: a ResolvedType, or None.
            Returns: True for a non-wrapper PRIMITIVE named `binary`; else False.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return (
                t is not None
                and t.kind is TypeKind.PRIMITIVE
                and not t.is_wrapper
                and t.decl is not None
                and t.decl.name == "binary"
            )

        # Cast to the octet's OWN underlying type, not the other operand's. The
        # other side is often a literal whose IR type is unreadable here, and the
        # target does not matter: `uint8_t` combines with any integer under the
        # ordinary promotions, which is exactly the widening the analyzer applied.
        if _octet(st) and not _octet(ot):
            return f"static_cast<{primitives.lower('uint8')}>({out})"
        return out

    def _emit_value_operand(self, e) -> str:
        """Does:    emits an operand in a value-consuming context; a concrete-primitive
                 element read from a value array casts past the C++ write proxy.
        When:    the operator lowerings here, node_lowering's operand slots (_vo_left,
                 _vo_right, _uo), and _emit_call_arg_with_param (call_args.py).
        Expects: e: the operand's IR expression.
        Returns: `static_cast<T>(...)` around an IrIndex or IrProvenReadAt whose type is
                 a non-wrapper primitive and whose array (through a REFERENCE) is an
                 array, fixed array or SSO array; otherwise emit_expr's text.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the operand propagates.

        The BORROW→VALUE deref of a raw-pointer reference (`=@` ref-local /
        REFERENCE-returning call / mirror accessor) now rides the IrDeref transition
        build_ir's normalize_value_derefs inserts upstream, so the ONLY
        residue here is the `_Ref` proxy decay. That is a C++ materialization detail
        (an LLVM element read is a direct load), NOT a shape decision, so it stays.
        """
        if isinstance(e, (ir.IrIndex, ir.IrProvenReadAt)):
            et = e.type
            ot = getattr(e.obj, "type", None)
            if ot is not None and ot.kind is TypeKind.REFERENCE:
                ot = ot.inner  # `(*got)[i]` on a ref-array
            if (
                et is not None
                and not et.is_wrapper
                and et.kind is TypeKind.PRIMITIVE
                and ot is not None
                and ot.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY)
            ):
                return f"static_cast<{self._ty(et)}>({self.emit_expr(e)})"
        return self.emit_expr(e)

    def _emit_cond(self, e: ir.IrExpr) -> str:
        """Does:    emits a condition for IF / WHILE / FOR / MATCH position, stripping ONE
                 outer paren pair the statement's own `(...)` makes redundant.
        When:    _s_IrIf, _s_IrLoop_form and _s_IrMatch (stmt_control.py).
        Expects: e: the condition's IR expression.
        Returns: the condition text, its outer pair removed only when the first `(`
                 closes at the last character; a GCC statement expression `({ … })` (the
                 FINAL inliner) keeps its parens, since `{…}` alone is a brace block.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the condition propagates.

        STRIP ONLY A GENUINELY MATCHING PAIR: `(*items)[i]->equals(want)`
        opens and closes with parens that are not partners, and stripping them made
        `if (…)` read as `if (*items)` followed by a lambda. Latent until a condition
        could BEGIN with a deref: `REFERENCE T[]` params became pointers. A condition
        is value-consuming; build_ir's normalize_value_derefs already wrapped a
        whole-condition reference in IrDeref.
        """
        # A condition is value-consuming: a raw-pointer reference (`IF refBool`)
        # must deref to its value. build_ir's normalize_value_derefs wrapped a
        # whole-condition reference in the IrDeref transition upstream; a compound condition
        # (IrBinary/IrUnary) derefs its operands instead.
        s = self.emit_expr(e)
        if s.startswith("({") and s.endswith("})"):
            return s
        # STRIP ONLY A GENUINELY MATCHING PAIR. The test was
        # `startswith("(") and endswith(")")`, which is NOT the same question:
        #
        #     (*items)[i]->equals(want)
        #
        # opens and closes with parens that are not each other's partner, so the
        # strip produced `*items)[i]->equals(want` — and `if (…)` around that read
        # as `if (*items)` followed by `[i]->equals(want)`, which C++ parses as a
        # LAMBDA ("lambda without a parameter clause", "unknown type name
        # 'equals'", "'found' cannot be implicitly captured").
        #
        # Latent until a condition could BEGIN with a deref: `REFERENCE T[]` params
        # became pointers, so `items[i]` now emits `(*items)[i]`.
        if s.startswith("(") and s.endswith(")"):
            _depth = 0
            for _i, _ch in enumerate(s):
                if _ch == "(":
                    _depth += 1
                elif _ch == ")":
                    _depth -= 1
                    # Depth hitting zero before the end means the opening paren
                    # closed early — the two are not a pair.
                    if _depth == 0 and _i != len(s) - 1:
                        return s
            return s[1:-1]
        return s

    def _octet_offset_shim(
        self, op: str, octet_expr, octet_is_left: bool, partner_expr, partner_prim
    ) -> str | None:
        """Does:    builds the fused `ENVZN::ev_check_binary_*` call for a `binary +/- integer`
                 OFFSET landing in an octet slot, checked directly against the octet's own
                 0x00..0xFF rather than at the partner's width and then silently truncated
                 (overflow into `+`, underflow into `-`).
        When:    _coerce_cast_text, for an OCTET_OFFSET_ADD / SUB / RSUB coercion.
        Expects: op: `+` or `-`. octet_expr: the octet operand. octet_is_left: whether the
                 octet is the left operand. partner_expr: the integer operand.
                 partner_prim: the partner's Primitive, or None.
        Returns: `ev_check_binary_add_<sfx>` for `+`, `ev_check_binary_sub_<sfx>` for
                 `binary - n`, `ev_check_binary_rsub_<sfx>` for `n - binary`, the octet
                 cast to `uint8_t`; None when the partner has no known suffix.
        Mutates: nothing.
        Fails:   returns None when the partner primitive has no suffix: defensive, since
                 every integer primitive _checked_arith can produce has one
                 (_WRAP_SUFFIX).
        Errors:  none of its own; an error emitting an operand propagates.
        """
        sfx = self._WRAP_SUFFIX.get(partner_prim.name) if partner_prim is not None else None
        if sfx is None:
            return None
        octet_cpp = f"static_cast<uint8_t>({self._emit_value_operand(octet_expr)})"
        partner_cpp = self._emit_value_operand(partner_expr)
        if op == "+":
            return f"ENVZN::ev_check_binary_add_{sfx}({octet_cpp}, {partner_cpp})"
        if octet_is_left:
            return f"ENVZN::ev_check_binary_sub_{sfx}({octet_cpp}, {partner_cpp})"
        return f"ENVZN::ev_check_binary_rsub_{sfx}({partner_cpp}, {octet_cpp})"

    # A LIVE fallback. `IrCoerce` is stamped for every crossing
    # `coercion.coercion_kind` can name, but `coerce_pass._map_conversion_op`
    # deliberately leaves `declaring_target=None` (see that function's own
    # docstring): a conversion-operator body's `value = v` writes
    # (PrimitiveConversions.ev's eight AS-into-`binary` operators) are not
    # verified there, so `coercion_kind` REFUSES them (an "unstated" crossing,
    # `coerce.unstated` in the fallback census) and no `IrCoerce` is stamped.
    # Without this helper those eight sites emit `value = v;` with NO cast, and
    # `binary`'s constructor is EXPLICIT, so clang rejects it (`error: no viable
    # overloaded '='`). The `isinstance(rhs_expr, ir.IrCoerce)` guard at the top
    # makes it a no-op on every crossing `IrCoerce` already cast, so it fires
    # only on the residual `coerce.unstated` shape.
    def _maybe_cast_handle(self, lhs_type, rhs_expr, rhs_emitted: str) -> str | None:
        """Does:    converts a typed C handle read out of an untyped `UNSAFE.HANDLE` (`opaque`'s
                 `h` arm, `none = d.store.h` in `peek[H]` / `unwrap[H]`) back to its
                 pointer type, which `_UnsafeHandle<void>` does not do implicitly.
        When:    _maybe_cast_octet, first.
        Expects: lhs_type: the destination ResolvedType, or None. rhs_expr: the source IR
                 expression. rhs_emitted: its emitted text.
        Returns: `static_cast<T>(static_cast<void*>(rhs))` when the destination is a
                 FOREIGN_CONCRETE or FOREIGN_OPAQUE type and the source is the `HANDLE`
                 primitive; None otherwise.
        Mutates: nothing.
        Fails:   returns None when this is not that crossing.
        Errors:  never.

        The analyzer admitted the crossing inside UNSAFE. The other direction, a typed
        pointer into the handle, converts implicitly. LLVM: one opaque `ptr`, no
        conversion at all.
        """
        if lhs_type is None or lhs_type.kind not in (
            TypeKind.FOREIGN_CONCRETE,
            TypeKind.FOREIGN_OPAQUE,
        ):
            return None
        rt = getattr(rhs_expr, "type", None)
        if (
            rt is None
            or rt.kind is not TypeKind.PRIMITIVE
            or rt.decl is None
            or rt.decl.name != "HANDLE"
        ):
            return None
        return f"static_cast<{self._ty(lhs_type)}>(static_cast<void*>({rhs_emitted}))"

    def _maybe_cast_octet(self, lhs_type, rhs_expr, rhs_emitted: str) -> str:
        """Does:    casts a value into an octet (`binary`) slot that coerce_pass left
                 unstated, and converts an `UNSAFE.HANDLE` read into a typed foreign
                 handle (_maybe_cast_handle).
        When:    _s_IrLet and _s_IrAssign (stmt_assign.py), and _emit_call_arg_with_param
                 (call_args.py): the residual `coerce.unstated` crossings, such as the
                 eight AS-into-`binary` operator bodies in PrimitiveConversions.ev.
        Expects: lhs_type: the slot's ResolvedType, or None. rhs_expr: the value's IR
                 expression, or None. rhs_emitted: the value's emitted text.
        Returns: _maybe_cast_handle's text for a handle crossing. `rhs_emitted` unchanged
                 when either type is missing, the value is an IrCoerce (already cast),
                 an IrNone or IrEmpty (`{}` is already a `binary`), the slot
                 is not `binary`, or the value is not a known scalar. For an integer
                 scalar of a width other than 8 that is not a wrapping op result,
                 `static_cast<binary>(ev_check_binary_<sfx>(v))`, the runtime
                 0x00..0xFF check. Otherwise a plain `static_cast<binary>(v)`.
        Mutates: nothing.
        Fails:   returns `rhs_emitted` unchanged when no cast applies.
        Errors:  never.

        `binary` lowers to a scoped enum, which neither widens to its underlying type
        nor accepts one, so `uint32 w = buf[i]` and the conversion operators' own
        `char8 result = v` emit as bare assignments clang rejects, while being
        conversions the ANALYZER has already sanctioned.
        Legality was settled upstream; choosing the C++ shape is the emitter's job.
        This adds no rule and rejects nothing. Only the inbound direction needs a
        cast, unconditionally: `binary` converts implicitly out. A HANDLE fed to an
        octet slot is left uncast, so the real overload mismatch is what clang
        reports.

        A `binary +/- integer` OFFSET (`binary r = b + n`, `b - n`, `n - b`) is IR-typed
        at the integer partner's width, so a plain cast would TRUNCATE the
        already-checked value (`0xFF + 1` passes the int32 check, then truncates to
        `0x00` with no PANIC). That crossing is now stamped OCTET_OFFSET_ADD / SUB /
        RSUB and lowered by _coerce_cast_text through the fused `ev_check_binary_*`
        shim, not here. The wrapping operators `&+`/`&-`/`&*` are exempt on purpose —
        a truncating cast there IS the intended wrap mod 256 (I.F.ii(a.iv)). An 8-bit
        source is exempt too: every int8 / uint8 bit pattern IS an octet.
        """
        if lhs_type is None or rhs_expr is None:
            return rhs_emitted
        _handle = self._maybe_cast_handle(lhs_type, rhs_expr, rhs_emitted)
        if _handle is not None:
            return _handle
        # An `IrCoerce`-wrapped value has ALREADY been cast by
        # `_e_IrCoerce`/`_coerce_cast_text` when `rhs_emitted` was produced
        # (via `self.emit_expr(rhs_expr)`) — the NODE did the work this time,
        # not this helper re-deriving it from `rhs_expr`'s raw shape. A
        # no-op here is what makes that true rather than merely claimed: this
        # function must never re-cast text the node already cast.
        if isinstance(rhs_expr, ir.IrCoerce):
            return rhs_emitted
        # `EMPTY` into an octet slot is the type default, value-initialisation
        # `{}` (`_e_IrNone`), which already IS a `binary` and is no expression a
        # cast can take: `static_cast<binary>({})` is a parse error. Reached by an
        # instance's `.value = EMPTY` with T := binary (LinkedListNode).
        if isinstance(rhs_expr, (ir.IrNone, ir.IrEmpty)):
            return rhs_emitted
        _oct = (
            lhs_type.kind is TypeKind.PRIMITIVE
            and not lhs_type.is_wrapper
            and lhs_type.decl is not None
            and lhs_type.decl.name == "binary"
        )
        if not _oct:
            return rhs_emitted
        # ONE DIRECTION ONLY, and unconditional. The struct gives `binary` an
        # implicit conversion OUT, so an octet reaching a numeric slot needs
        # nothing from the emitter — that was most of the sites this used to
        # patch. Only the inbound direction needs materializing, because the
        # constructor is explicit.
        #
        # It cannot be conditional on whether the IR types DIFFER: `(c - 0x30)
        # BAND 0x0F` is typed `binary` by the analyzer (provably-masked
        # narrowing) yet emits as an int expression, because the operands widened
        # for the subtraction. So "do the types differ" answers no while the C++
        # types differ.
        #
        # But it IS conditional on the source being a scalar. An octet slot fed a
        # HANDLE means the emitter resolved to the wrong overload — `append` has
        # three, and `mid->append(someByteBuffer)` picked the `binary` one — and
        # wrapping that in a cast turns a resolution bug into a confusing C++
        # error about converting `ByteBuffer*` to `binary`. Leave it uncast so the
        # real mismatch is what clang reports, and so this never invents a
        # conversion between things that are not numbers.
        rt = getattr(rhs_expr, "type", None)
        if rt is None or rt.is_wrapper or rt.kind is not TypeKind.PRIMITIVE:
            return rhs_emitted  # only a KNOWN scalar is safe to materialize

        # (b) A plain integer-typed scalar (not the octet, and not a fused
        # `binary +/- integer` offset — that crossing is stamped
        # `OCTET_OFFSET_ADD/SUB/RSUB` and lowered by `_coerce_cast_text`)
        # landing in an octet slot: the analyzer admits the crossing but never
        # range-checked the VALUE against 0x00..0xFF, so a bare cast would
        # silently truncate it, exactly as it would for an offset. Exempt the
        # wrapping operators (&+ &- &*) — their truncating cast IS the intended
        # wrap, on purpose. And exempt an 8-BIT source (`int8`/`uint8`): every
        # one of its 256 bit patterns IS an octet, so the crossing is a
        # reinterpretation with nothing to range-check — `int8 -1 INTO binary`
        # is `0xFF` by definition (I.D.i(b.i); kernel `PrimitiveConversions`),
        # and the shim would wrongly report it as an underflow.
        if not (isinstance(rhs_expr, ir.IrBinary) and rhs_expr.op in ("&+", "&-", "&*")):
            rp = self._int_prim(rt)
            sfx = (
                self._WRAP_SUFFIX.get(rp.name)
                if rp is not None and rp.kind != "binary" and rp.bit_width != 8
                else None
            )
            if sfx is not None:
                return (
                    f"static_cast<{self._ty(lhs_type)}>("
                    f"ENVZN::ev_check_binary_{sfx}({rhs_emitted}))"
                )

        # (c) Everything else — a bare variable/field/index/call result, a
        # literal, or a value inside a conversion-operator body `coerce_pass`
        # leaves unstated: a plain cast, mirroring `_coerce_cast_text`'s own
        # final fallthrough. An octet-typed `IrBinary`/`IrUnary` never reaches
        # here — `coerce_pass._wrap_octet_result` stamps it
        # `IrCoerce(OCTET_RESULT)`, so the `isinstance(rhs_expr, ir.IrCoerce)`
        # guard at the top returns first and the node's own `kind` has already
        # chosen the cast.
        return f"static_cast<{self._ty(lhs_type)}>({rhs_emitted})"

    # ── IrCoerce — the node lowering, `kind`-keyed ─────────────────────────────
    # The set of `kind`s `coercion.coercion_kind`'s own invariant GUARANTEES a
    # `binary` destination for (`_octet_offset_kind` refuses to return any of
    # these unless `dprim.kind == "binary"`). `_coerce_cast_text` branches on
    # the destination's own primitive kind instead (equivalent, since the
    # invariant makes them agree on every kind `coerce_pass` ever stamps), so
    # no code reads this set — kept as the one place that NAMES the set, for a reader asking
    # "which kinds are octet-shaped".
    _OCTET_COERCE_KINDS: ClassVar[tuple] = (
        ir.CoerceKind.OCTET_RANGE,
        ir.CoerceKind.OCTET_OFFSET_ADD,
        ir.CoerceKind.OCTET_OFFSET_SUB,
        ir.CoerceKind.OCTET_OFFSET_RSUB,
        ir.CoerceKind.WRAP_TRUNC,
    )

    def _e_IrCoerce(self, node: "ir.IrCoerce") -> str:
        """Does:    lowers an IrCoerce (EXPLICIT LOWERING): the node's `kind`,
                 not a re-derivation in the emitter, decides the C++ cast.
        When:    lower_node's IrCoerce row, through emit_expr.
        Expects: node: the IrCoerce.
        Returns: _coerce_cast_text's text over the emitted value.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the value propagates.

        The cast selection is factored out into _coerce_cast_text so
        _emit_call_arg_with_param's `_Ref`-proxy-decay override can apply the
        SAME cast to ALREADY-decayed text without emitting `node.value` a second time.
        """
        return self._coerce_cast_text(node, self.emit_expr(node.value))

    def _coerce_cast_text(self, node: "ir.IrCoerce", value_text: str) -> str:
        """Does:    applies an IrCoerce's cast to the value's ALREADY-EMITTED text, choosing
                 the C++ shape by `node.kind`.
        When:    _e_IrCoerce; and _emit_call_arg (its nested _wrap) and
                 _emit_call_arg_with_param (call_args.py), over text emitted another way
                 (the array-subscript `_Ref` proxy decay); tests/test_cxx_instances.py.
        Expects: node: the IrCoerce; its type is the destination. value_text: the value's
                 C++ text.
        Returns: `value_text` unchanged for an IrNone or IrEmpty value (`{}`, which no
                 cast can take). For CHAR_OFFSET_ADD / SUB, the fused
                 `ev_check_char<width>_<add|sub>_<sfx>` shim (I.D.i(b.ii)), which
                 range-checks 0..0x10FFFF and raises MathError outside it. For
                 MIXED_SIGN_ARITH, the `ev_check_intsign_*` shim checked against the
                 SLOT's type. For OCTET_OFFSET_ADD / SUB / RSUB, _octet_offset_shim's
                 call. For OCTET_RANGE, `ev_check_binary_<sfx>` unless the source is 8
                 bits wide. Every other kind, and any of these whose shim does not apply,
                 is a plain `static_cast` to the destination.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an operand propagates.

        EVERY kind casts explicitly — the destination's own C++ spelling,
        unconditionally, for a non-octet destination (WIDEN / REINTERPRET /
        NARROW_PROVEN / NARROW_BY_OPERATOR / CONST_FITS / ENUM_TO_INT — coerce_pass
        never stamps IDENTITY, CONST_ADOPTS or DEFER_UPSTREAM onto a node, see
        `_wrap_for_slot`). 4d.1 left this branch a bare-value no-op (C++ still widens a
        scalar implicitly); this is what flips it.

        Nesting this outer cast around an already-self-typed literal
        (`static_cast<int64_t>(5)`, a char literal's own `U'x'` prefix, an octet
        literal's own inner `static_cast<binary>(...)` from `_e_IrIntLit`) is always
        legal C++ — a `static_cast` chain never changes meaning or gets rejected, it
        only ever adds a redundant outer layer — so no literal-class special-casing is
        needed here; the one node that DOES self-wrap (an octet-typed `IrIntLit`)
        simply nests, exactly as the SAME-TYPE octet case already nests (an
        `IrCoerce(OCTET_RESULT)` cast around an already-`static_cast<binary>`-typed
        checked-arith result — see `_checked_or_infix`).

        An OCTET destination casts by `node.kind` (coerce_pass already decided which
        crossing this is) rather than re-deriving the branch from `node.value`'s
        operator/operand shape. Which SIDE of a commutative `+` carries the octet or
        char is read off the operands' own IR types: data on the node, not a rule.
        """
        dst = node.type
        value = node.value
        # `EMPTY` is value-initialisation `{}`, already the destination type and
        # no expression a cast can take (`static_cast<binary>({})` is a parse
        # error) — `V zero` with V := binary, RedBlackTreeDictionary flag-on.
        if isinstance(value, (ir.IrNone, ir.IrEmpty)):
            return value_text
        if node.kind in (
            ir.CoerceKind.CHAR_OFFSET_ADD,
            ir.CoerceKind.CHAR_OFFSET_SUB,
        ) and isinstance(value, ir.IrBinary):
            # I.D.i(b.ii)'s CHAR OFFSET — the fused shim, chosen by KIND alone.
            # `coerce_pass` already decided this crossing is an offset; what is
            # read off the node here is data, never a rule: which SIDE carries
            # the char (commutative in Envzn `+`, not in the shim, whose first
            # argument is the code point) and the partner's width, both stamped
            # on the operands' own IR types. The shim range-checks 0..0x10FFFF
            # and raises MathError outside it (kernel/native/EV_chararith.hpp
            # over EV_chararith_native.c).
            left, right = value.left, value.right
            _lp = self._int_prim(getattr(left, "type", None))
            left_char = _lp is not None and _lp.kind == "char"
            char_side, partner_side = (left, right) if left_char else (right, left)
            partner_prim = self._int_prim(getattr(partner_side, "type", None))
            # An octet-typed partner is a hex LITERAL adopting the offset
            # (see `expr_typing._char_arith_type`); it is eight bits, so `u8`
            # is the shim that takes it.
            sfx = (
                (
                    "u8"
                    if partner_prim.kind == "binary"
                    else self._WRAP_SUFFIX.get(partner_prim.name)
                )
                if partner_prim is not None
                else None
            )
            # WHICH FAMILY is a stamped TYPE READ, not a decision: each char
            # width is checked against its OWN code-unit range (I.D.i(b.ii)),
            # and the width is already on the node the pass stamped. A char8
            # offset run through the char32 shim and then narrowed would
            # truncate silently outside 0x00..0xFF — the octet defect, one
            # width down — so the family comes from the type, and the shim
            # returns the exact C++ char type, needing no outer cast.
            char_prim = self._int_prim(getattr(char_side, "type", None))
            width = getattr(char_prim, "bit_width", None) if char_prim is not None else None
            if sfx is not None and width in (8, 16, 32):
                fn = "add" if node.kind is ir.CoerceKind.CHAR_OFFSET_ADD else "sub"
                return (
                    f"ENVZN::ev_check_char{width}_{fn}_{sfx}("
                    f"{self.emit_expr(char_side)}, "
                    f"{self.emit_expr(partner_side)})"
                )
            return f"static_cast<{self._ty(dst)}>({value_text})"
        if node.kind is ir.CoerceKind.MIXED_SIGN_ARITH and isinstance(value, ir.IrBinary):
            # MIXED-SIGN `+ - *`, delegating exactly as the
            # octet offset below does: `value.left`/`value.right` are lowered
            # straight into the shim, so the inner `IrBinary` never emits its
            # own checked op and the value is never computed twice.
            #
            # THE DESTINATION IS THE SLOT'S TYPE, which is the whole reason this
            # lives on the coerce node rather than on the IrBinary. The binary's
            # own type is its LEFT operand's (the typer falls back to the LHS for
            # a sign-mixed pair), so checking against it would range-check
            # `uint64 u - int64 s` landing in an `int64` against uint64's
            # bounds — panicking on a negative result the destination holds
            # perfectly well. `coerce_pass` knows the slot; the emitter reads it.
            dprim = self._int_prim(dst)
            sfx = _INTSIGN_SUFFIX.get(dprim.name) if dprim is not None else None
            lp = self._int_prim(getattr(value.left, "type", None))
            if sfx and lp is not None and value.op in _INTSIGN_ARITH:
                lhs = self._emit_value_operand(value.left)
                rhs = self._emit_value_operand(value.right)
                if lp.kind == "signed_int":  # (signed, unsigned)
                    name, a, b = _INTSIGN_ARITH[value.op], lhs, rhs
                elif value.op == "-":  # u - s: rsub takes (u, s)
                    name, a, b = "rsub", lhs, rhs
                else:  # + and * commute
                    name, a, b = _INTSIGN_ARITH[value.op], rhs, lhs
                return f"ENVZN::ev_check_intsign_{name}_{sfx}({a}, {b})"
            return f"static_cast<{self._ty(dst)}>({value_text})"
        if node.kind in (
            ir.CoerceKind.OCTET_OFFSET_ADD,
            ir.CoerceKind.OCTET_OFFSET_SUB,
            ir.CoerceKind.OCTET_OFFSET_RSUB,
        ) and isinstance(value, ir.IrBinary):
            # (a) The fused offset shim — `_octet_offset_shim` lowers
            # `value.left`/`value.right` directly, so the inner `IrBinary`
            # never emits its own checked-add (the `octet_operands == 1`
            # invariant that picks the
            # LEFT/RIGHT octet operand is `coercion_kind`'s, not re-derived
            # here — it is read straight off `value`'s own operand types).
            left, right = value.left, value.right
            # WHICH OPERAND IS THE OCTET is a stamped TYPE READ, not a rule:
            # `coercion_kind` already decided that this crossing is a fused
            # offset (that is what the kind says), and the three kinds
            # distinguish `+` from `binary - int` from `int - binary` but not
            # which SIDE of a `+` carries the octet — commutative in Envzn,
            # NOT in the shim, whose first argument is the octet. So the side
            # is read off the operand's own IR type. (This is the
            # last octet fact the emitter reads, and it is data on the node,
            # not a decision — `def _is_octet` is gone.)
            _lp = self._int_prim(getattr(left, "type", None))
            left_octet = _lp is not None and _lp.kind == "binary"
            octet_side, partner_side = (left, right) if left_octet else (right, left)
            partner_prim = self._int_prim(getattr(partner_side, "type", None))
            shim = self._octet_offset_shim(
                value.op, octet_side, left_octet, partner_side, partner_prim
            )
            if shim is not None:
                return f"static_cast<{self._ty(dst)}>({shim})"
            return f"static_cast<{self._ty(dst)}>({value_text})"
        if node.kind is ir.CoerceKind.OCTET_RANGE:
            # (b) A plain integer-typed scalar landing in an octet slot: the
            # runtime `0x00..0xFF` range check, exempting an 8-bit source
            # (every bit pattern of an int8/uint8 IS an octet — nothing to
            # check) exactly as `_maybe_cast_octet`'s branch (b) does for the
            # residual `coerce.unstated` shape.
            rp = self._int_prim(getattr(value, "type", None))
            sfx = (
                self._WRAP_SUFFIX.get(rp.name)
                if rp is not None and rp.kind != "binary" and rp.bit_width != 8
                else None
            )
            if sfx is not None:
                return f"static_cast<{self._ty(dst)}>(ENVZN::ev_check_binary_{sfx}({value_text}))"
            return f"static_cast<{self._ty(dst)}>({value_text})"
        # (c) WRAP_TRUNC (the intended mod-256 wrap of `&+ &- &*`, never
        # range-checked) and every other kind landing in an octet destination
        # (CONST_FITS / REINTERPRET / NARROW_* / …) — a plain cast, mirroring
        # `_maybe_cast_octet`'s final fallthrough.
        return f"static_cast<{self._ty(dst)}>({value_text})"
