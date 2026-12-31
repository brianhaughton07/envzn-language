# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/node_lowering.py — the canonical per-node lowering
# DEFINITION table.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ONE entry per IR node declaring HOW it lowers to C++ as DATA — a NodeLowering with
# an ordered list of Variants, each a `when` predicate + a C++ `template` + `slots`.
# Read by a single thin interpreter (`lower_node`); where a lowering combines sub-
# nodes it recursively lowers each via the SAME interpreter, so no part of the
# emitter re-implements another node's lowering — the property that collapses "fix N
# sites" into "fix one row" (the anti-whack-a-mole core). Modelled on `primitives.py`
# (a data table + thin accessors): the `when`/slot callables are the thin functions.
#
# CANONIZED against the EvIR spec table (per-(node, variant) columns EvIRNode /
# SecondGenCpp / Predicates / GuardOrder): a NodeLowering's Variant list mirrors a
# node's TSV rows in GuardOrder; each `template` implements a row's SecondGenCpp and
# each `when` a row's Predicate. Future: GENERATE this table from the TSV (CPython
# cases_generator style), feeding both cxx_emit AND the LLVM backend from one model.
# Hand-authored for now, one node at a time, each proven byte-identical.
#
# A SLOT filler is one of:
#   "expr"  — the field is a sub-IrExpr → `emitter.emit_expr(field)` (recurse — same
#             interpreter all the way down).
#   "raw"   — the field is a scalar → `str(field)`, spliced verbatim.
#   callable(emitter, node) -> str — a computed slot (a formatter helper, a nested
#             attribute, an emitter method); the thin-function escape hatch.
# A Variant `when` is `callable(node) -> bool`, or None for the default (last) arm.
# Variants are tried in order; the first whose `when` holds wins.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from compiler.evir import nodes as ir
from compiler.cxx_emit.type_lowering import lower_storage

# `has_class_operand` — "does either operand have a class shape", the case with no
# bare-infix C++ lowering (`* == !=` on a class raise; class `+`/`-` are desugared
# to operator-method IrCalls upstream and never reach the emitter). Re-exported
# from the ONE home so this `when` guard and build_ir's normalization cannot drift.
from compiler.evir.shape_queries import has_class_operand


@dataclass(frozen=True)
class Variant:
    when: "Callable | None"  # (node) -> bool; None = default arm (place last)
    template: str  # C++ with `{slot}` placeholders
    slots: dict  # {slot_name: "expr" | "raw" | callable(emitter,node)->str}


@dataclass(frozen=True)
class NodeLowering:
    node: str  # IR node class name (e.g. "IrPrimCast")
    variants: tuple  # ordered tuple[Variant, ...]; first matching `when` wins


def _one(node: str, template: str, slots: dict | None = None) -> NodeLowering:
    """Does:    builds a table row for a node with one unconditional arm.
    When:    at import, building LOWERINGS (IrGetPointee, IrAddressOf, IrDeref, IrRefOf and
             others).
    Expects: node: the IR node class name. template: the C++ with `{slot}` placeholders.
             slots: slot name -> filler, or None for no slots.
    Returns: a NodeLowering with a single default Variant.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return NodeLowering(node, (Variant(None, template, slots or {}),))


def _delegate(node: str, fn) -> NodeLowering:
    """Does:    builds a table row for a node whose lowering has NO pure-data template: its
             sole computed slot calls the emitter method that realises it.
    When:    at import, building LOWERINGS (the literals, references, calls, conversions).
    Expects: node: the IR node class name. fn: `fn(emitter, node) -> str`.
    Returns: a NodeLowering whose one default Variant is `{c}`, filled by `fn`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Keeps node_lowering the single catalog + dispatch point while the computed body
    lives in the emitter, exactly like the IrBinary computed slots (`_emit_power` &c).
    The reader still finds every node here; the entry just points at the method that
    realises it.
    """
    return NodeLowering(node, (Variant(None, "{c}", {"c": fn}),))


# ── computed-slot / predicate helpers (the thin functions) ─────────────────────
def _status_fn(em, n) -> str:
    """Does:    names the C++ constructor for a non-SUCCESS status literal.
    When:    lower_node, filling the `fn` slot of the IrStatusLit rows.
    Expects: em: the IrEmitter (unused). n: the IrStatusLit.
    Returns: `_STATUS_FAILURE` for a FAILURE literal; `_STATUS_PARTIAL` for any other kind.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return "_STATUS_FAILURE" if n.kind is ir.StatusKind.FAILURE else "_STATUS_PARTIAL"


def _status_msg(em, n) -> str:
    """Does:    renders a status literal's message argument.
    When:    lower_node, filling the `msg` slot of the IrStatusLit rows.
    Expects: em: the IrEmitter. n: the node being lowered.
    Returns: the C++ text of `n.msg` (em._status_message_arg).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the emitter method propagates.
    """
    return em._status_message_arg(n.msg)


# Value-consuming operands (deref a handle-mode reference local, cast past a value-
# array `_Ref` proxy) — the shape an infix arithmetic/logical operand takes.
def _vo_left(em, n) -> str:
    """Does:    renders a binary node's left operand as a value operand: a handle-mode
             reference local dereferenced, a value-array `_Ref` proxy cast to its value.
    When:    lower_node, filling `left` in the logical and comparison rows of IrBinary.
    Expects: em: the IrEmitter. n: the node being lowered.
    Returns: the operand's C++ text (em._emit_value_operand).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the emitter method propagates.
    """
    return em._emit_value_operand(n.left)


def _vo_right(em, n) -> str:
    """Does:    renders a binary node's right operand as a value operand, as _vo_left does
             the left.
    When:    lower_node, filling `right` in the logical and comparison rows of IrBinary.
    Expects: em: the IrEmitter. n: the node being lowered.
    Returns: the operand's C++ text (em._emit_value_operand).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the emitter method propagates.
    """
    return em._emit_value_operand(n.right)


# ── computed-op slots (the thin-function escape hatch: an IrBinary op whose C++
#    shape is genuinely conditional — power/bit-equality/set-algebra/
#    floor-div/checked-arith — has no pure-data template, so it delegates to the
#    ONE emitter method that defines it). Each is the sole definition of that op. ──
def _bin_power(em, n) -> str:
    """Does:    lowers a `^` (power) binary through its one emitter method.
    When:    lower_node, for the IrBinary `^` row.
    Expects: em: the IrEmitter. n: the node being lowered.
    Returns: the C++ text (em._emit_power).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the emitter method propagates.
    """
    return em._emit_power(n)


def _bin_beq(em, n) -> str:
    """Does:    lowers a BEQUALS / BNEQUALS (bit-equality) binary through its one emitter
             method.
    When:    lower_node, for the IrBinary BEQUALS / BNEQUALS row.
    Expects: em: the IrEmitter. n: the node being lowered.
    Returns: the C++ text (em._emit_beq).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the emitter method propagates.
    """
    return em._emit_beq(n)


def _bin_setop(em, n) -> str:
    """Does:    lowers a set-algebra binary (`|+|`, `|&|`, `|-|`) through its one emitter
             method.
    When:    lower_node, for the IrBinary set-algebra row.
    Expects: em: the IrEmitter. n: the node being lowered.
    Returns: the C++ text (em._emit_set_op).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the emitter method propagates.
    """
    return em._emit_set_op(n)


def _bin_floordiv(em, n) -> str:
    """Does:    lowers a `~/` (floor division) binary through its one emitter method.
    When:    lower_node, for the IrBinary `~/` row.
    Expects: em: the IrEmitter. n: the node being lowered.
    Returns: the C++ text (em._emit_floordiv).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the emitter method propagates.
    """
    return em._emit_floordiv(n)


def _bin_checked(em, n) -> str:
    """Does:    lowers a binary that is proved safe or checked: raw infix when proved,
             otherwise the kernel's checked helper.
    When:    lower_node, for the IrBinary rows of BAND/BOR/BXOR, non-class `+ - *`, `/`, `%`
             and the shifts.
    Expects: em: the IrEmitter. n: the node being lowered.
    Returns: the C++ text (em._checked_or_infix).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the emitter method propagates.
    """
    return em._checked_or_infix(n)


def _bin_rotate(em, n) -> str:
    """Does:    lowers an LROTATE / RROTATE binary through its one emitter method.
    When:    lower_node, for the IrBinary rotate row.
    Expects: em: the IrEmitter. n: the node being lowered.
    Returns: the C++ text (em._emit_rotate).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the emitter method propagates.
    """
    return em._emit_rotate(n)


# MIXED-SIGN COMPARISON. C converts the
# signed operand to unsigned before comparing, so a negative value becomes
# enormous and the answer silently INVERTS — `-1 < 1u` is false. `build_ir`
# stamped `IrBinary.sign_mode` with WHICH shim this comparison owes; this only
# spells it, which is why the variant below tests the stamp and never the
# operand types. Called UNQUALIFIED: the comparison half is header-inline C at
# global scope (kernel/native/EV_intsign.hpp), unlike the arithmetic half's
# raise wrappers inside `namespace ENVZN`. Operand order is preserved in all
# three modes — the suffix is what says which side is signed (`_su` takes
# `(signed, unsigned)`, `_us` the reverse, `_wide` two `__int128`s).
_INTSIGN_CMP = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}


def _bin_intsign_cmp(em, n) -> str:
    """Does:    spells a mixed-sign comparison as the shim build_ir stamped it owes:
             `ev_intsign_<op>_<sign_mode>(left, right)`.
    When:    lower_node, for the IrBinary row of a comparison carrying a `sign_mode` stamp.
    Expects: em: the IrEmitter. n: an IrBinary whose op is in _INTSIGN_CMP and whose
             `sign_mode` is set.
    Returns: the call text, operands in source order, each a value operand.
    Mutates: nothing.
    Fails:   never.
    Errors:  KeyError when `n.op` is not a comparison; the row's guard rules that out.
    """
    return f"ev_intsign_{_INTSIGN_CMP[n.op]}_{n.sign_mode}({_vo_left(em, n)}, {_vo_right(em, n)})"


# ── IrUnary slots ──
# A unary operand is value-consuming exactly like a binary operand: a raw-pointer
# reference local derefs to its value, a value-array `_Ref` proxy decays.
def _uo(em, n) -> str:
    """Does:    renders a unary node's operand as a value operand: a raw-pointer reference
             local dereferenced, a value-array `_Ref` proxy decayed.
    When:    lower_node, filling `x` in the IrUnary rows; _un_bnot.
    Expects: em: the IrEmitter. n: the node being lowered.
    Returns: the operand's C++ text (em._emit_value_operand).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the emitter method propagates.
    """
    return em._emit_value_operand(n.operand)


_INT64_MAX = 9223372036854775807  # 2^63 - 1

# op -> (checked helper, whether the step's value is the NEW one)
_INCDEC = {
    "++pre": ("_ev_checkadd", True),
    "--pre": ("_ev_checksub", True),
    "++post": ("_ev_checkadd", False),
    "--post": ("_ev_checksub", False),
}
_INCDEC_RAW = {"++pre": "(++{x})", "--pre": "(--{x})", "++post": "({x}++)", "--post": "({x}--)"}


def _un_incdec(em, n) -> str:
    """Does:    lowers `++x`, `x++`, `--x` or `x--`, overflow-checked on an integer.
    When:    lower_node, for the IrUnary increment and decrement rows.
    Expects: em: the IrEmitter. n: an IrUnary whose op is a key of _INCDEC.
    Returns: on a signed or unsigned integer the analyzer did not prove in range
             (IrUnary.overflow_proven), a lambda over the operand's place that stores
             `_ev_checkadd<T>(x, 1)` (or `_ev_checksub`) at the operand's own width T and yields
             the new value (prefix) or the old one (postfix); a proven step, a float, an
             octet or a code point keeps C++'s own `++` / `--`.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the emitter method propagates.

    Before #705 every step was raw C++, so `int32 i = 2147483647` then `++i` was signed
    overflow (undefined behaviour) and unsigned `--` at 0 wrapped, where `i + 1` and `i - 1`
    PANIC with MathError. The operand is evaluated once, through the lambda's reference.
    """
    x = _uo(em, n)
    p = em._int_prim(getattr(n.operand, "type", None))
    if p is None or p.kind not in ("signed_int", "unsigned_int") or n.overflow_proven:
        return _INCDEC_RAW[n.op].format(x=x)
    helper, yields_new = _INCDEC[n.op]
    step = f"_ev_r = ENVZN::{helper}<{p.cpp}>(_ev_r, 1)"
    if yields_new:
        return f"([&](auto& _ev_r) -> auto& {{ {step}; return _ev_r; }}({x}))"
    return f"([&](auto& _ev_r) {{ auto _ev_o = _ev_r; {step}; return _ev_o; }}({x}))"


def _is_neg_bigint(n) -> bool:
    """Does:    tests whether a unary node is `-` applied to an integer literal past INT64_MAX.
    When:    lower_node, as the guard of the first IrUnary row.
    Expects: n: an IrUnary.
    Returns: True for `-(<int literal past INT64_MAX>)`; else False.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A bare `-` prefix would negate in unsigned 64-bit with the wrong sign, so the
    magnitude folds into a correctly-typed literal (_un_bigint).
    """
    return (
        n.op == "-"
        and isinstance(n.operand, ir.IR_INTEGER_LITERALS)
        and isinstance(n.operand.value, int)
        and n.operand.value > _INT64_MAX
    )


def _un_bigint(em, n) -> str:
    """Does:    folds `-` and a big integer literal into one correctly-typed literal.
    When:    lower_node, for the IrUnary row _is_neg_bigint guards.
    Expects: em: the IrEmitter. n: the node being lowered.
    Returns: the literal's C++ text (em._neg_bigint_literal).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the emitter method propagates.
    """
    return em._neg_bigint_literal(n)


def _un_bnot(em, n) -> str:
    """Does:    lowers a BNOT (`~`) unary as `(~x)`, the operand a value operand.
    When:    lower_node, for the IrUnary BNOT row.
    Expects: em: the IrEmitter. n: the node being lowered.
    Returns: `(~<operand>)`.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the emitter method propagates.
    """
    # `~` on an octet reads through `EV_binary.hpp`'s own
    # `operator~(binary)` (returns `binary` again) when the operand is already
    # `binary`-typed in C++ — which the analyzer-adopted literal case always
    # is — but the SAME-TYPE crossing into an octet SLOT gets no `IrCoerce`
    # (source and destination names are both `binary`), so nothing else casts
    # this expression at its use site. Mirrors the BAND/BOR/BXOR routing
    # above. That outer octet cast is `IrCoerce(OCTET_RESULT)` on
    # the node (`coerce_pass._wrap_octet_result`), applied unconditionally
    # by `_coerce_cast_text` off the node's `kind`, not here.
    return f"(~{_uo(em, n)})"


# ── the table (extend one node at a time, TSV-canonized) ───────────────────────
LOWERINGS: tuple = (
    # ── literals ── IrBoolLit is pure data; the rest are genuinely computed
    #    (int128 splitting, char escapes, UTF-32 decode, NONE type-dispatch, the
    #    value/object array-backing split) and stay their emitter methods.
    NodeLowering(
        "IrBoolLit",
        (
            Variant(lambda n: n.value, "true", {}),
            Variant(None, "false", {}),
        ),
    ),
    _delegate("IrStringLit", lambda em, n: em._e_IrStringLit(n)),
    _delegate("IrIntLit", lambda em, n: em._e_IrIntLit(n)),
    # A bit-pattern literal renders exactly as an integer literal does — the hex
    # form from `digits`, the `binary` cast from its type — so it shares the body.
    _delegate("IrBinaryLit", lambda em, n: em._e_IrIntLit(n)),
    _delegate("IrFloatLit", lambda em, n: em._e_IrFloatLit(n)),
    _delegate("IrCharLit", lambda em, n: em._e_IrCharLit(n)),
    _delegate("IrNone", lambda em, n: em._e_IrNone(n)),
    _delegate("IrArrayLit", lambda em, n: em._e_IrArrayLit(n)),
    # ── references / access / calls / conversions — all genuinely computed (their
    #    logic reads emitter state: inline-recv, name renames, param shapes, the
    #    conversion registry &c), so each registers via a `_delegate` computed slot
    #    that keeps its emitter method as the body. node_lowering stays the single
    #    catalog + dispatch point; the method is the definition it points at.
    _delegate("IrVarRef", lambda em, n: em._e_IrVarRef(n)),
    _delegate("IrSelf", lambda em, n: em._e_IrSelf(n)),
    _delegate("IrFieldRead", lambda em, n: em._e_IrFieldRead(n)),
    _delegate("IrCall", lambda em, n: em._e_IrCall(n)),
    _delegate("IrCreate", lambda em, n: em._e_IrCreate(n)),
    # A format call's handle argument: a null test, then the Formattable test.
    _delegate("IrFormatObject", lambda em, n: em._e_IrFormatObject(n)),
    # A value built once, read by reference (A13): its accessor's call; the emitter
    # records the definition for the file assembly to place.
    _delegate("IrStaticValue", lambda em, n: em._e_IrStaticValue(n)),
    _delegate("IrIdentityThroughLens", lambda em, n: em._e_IrIdentityThroughLens(n)),
    _delegate("IrIndex", lambda em, n: em._e_IrIndex(n)),
    # `SIZE OF T` / `ALIGNMENT OF T`, and a native array's slot (`_ev_getArrAt` &c).
    _delegate("IrLayoutOf", lambda em, n: em._e_IrLayoutOf(n)),
    _delegate("IrArrayCell", lambda em, n: em._e_IrArrayCell(n)),
    _delegate("IrMultiIndex", lambda em, n: em._e_IrMultiIndex(n)),
    _delegate("IrNdAlloc", lambda em, n: em._e_IrNdAlloc(n)),
    # DEAD-CANDIDATE 2026-12-04 — IrNdWiden has no producer: build_ir lowers a widen to the
    # view's clone(). Remove after a clean full run:
    # _delegate("IrNdWiden", lambda em, n: em._e_IrNdWiden(n)),
    _delegate("IrArrayView", lambda em, n: em._e_IrArrayView(n)),
    _delegate("IrIndexGuard", lambda em, n: em._e_IrIndexGuard(n)),
    _delegate("IrProvenReadAt", lambda em, n: em._e_IrProvenReadAt(n)),
    _delegate("IrProvenWriteAt", lambda em, n: em._e_IrProvenWriteAt(n)),
    _delegate("IrConvert", lambda em, n: em._e_IrConvert(n)),
    # An IMPLICIT scalar conversion the analyzer admitted, STATED on the IR — genuinely computed
    # (kind-keyed cast selection, an octet destination's runtime-check/offset-shim choice), so a
    # delegate like IrConvert/IrPrimCast rather than a data-only template.
    _delegate("IrCoerce", lambda em, n: em._e_IrCoerce(n)),
    _delegate("IrDuplicate", lambda em, n: em._e_IrDuplicate(n)),
    _delegate("IrIsValid", lambda em, n: em._e_IrIsValid(n)),
    _delegate("IrPipeRead", lambda em, n: em._e_IrPipeRead(n)),
    _delegate("IrLambda", lambda em, n: em._e_IrLambda(n)),
    # #1b transition nodes — the explicit shape bridges (single unconditional form).
    _one("IrGetPointee", "{inner}.get()", {"inner": "expr"}),
    _one("IrAddressOf", "&{inner}", {"inner": "expr"}),
    _one("IrDeref", "(*{inner})", {"inner": "expr"}),
    # SMR `=@`: a new strong count on the borrowed SHARED object.
    _one("IrShared", "ENVZN::_ev_share({inner})", {"inner": "expr"}),
    # A computed slot rather than a pure-data row ONLY because it must reach the
    # array-storage seam (`_arr_slot`) — the raw-backing spelling has to live in
    # one place so the veneer swap can flip it. Shape is otherwise unchanged.
    _delegate("IrElementRef", lambda em, n: em._e_IrElementRef(n)),
    _one("IrRefOf", "_ev_ref_of({inner})", {"inner": "expr"}),
    # A delegate, not a template: an Array subscript in value
    # position is already the element pointer, with no tuple to take a slot of.
    _delegate("IrPipeSlotRef", lambda em, n: em._slot_ptr(n.inner)),
    _one(
        "IrMutRefCast",
        "const_cast<std::remove_const_t<std::remove_reference_t<decltype({inner})>>*>(&{inner})",
        {"inner": "expr"},
    ),
    # A primitive cast (build_ir-synthesized scalar pin), spelled from its target
    # type — the EvIR carries no C++ name for it (translate request primcast_cpp).
    _one(
        "IrPrimCast",
        "static_cast<{target}>({value})",
        {"target": lambda em, n: lower_storage(n.type, em.u), "value": "expr"},
    ),
    # An inline-C++ (FOREIGN) expression — its resolved C++ text verbatim.
    _one("IrForeignExpr", "{cpp_text}", {"cpp_text": "raw"}),
    # EMPTY — zero-init the slot with aggregate `{}` (`{{}}` escapes to a literal `{}`).
    _one("IrEmpty", "{{}}"),
    # `expr IS STATUS x` → `(expr.kind == _EvStatus::StatusKind::X)` (computed slot).
    _one(
        "IrIsStatus",
        "({subject}.kind == _EvStatus::StatusKind::{kind})",
        {"subject": "expr", "kind": lambda em, n: n.kind.name},
    ),
    # A STATUS literal — FIRST multi-variant node (mirrors _e_IrStatusLit's guards):
    #   SUCCESS               -> `_STATUS_SUCCESS()`
    #   FAILURE/PARTIAL, no msg -> `_STATUS_FAILURE("")` / `_STATUS_PARTIAL("")`
    #   … with a code         -> `_STATUS_x(msg, code)`
    #   … msg only            -> `_STATUS_x(msg)`
    NodeLowering(
        "IrStatusLit",
        (
            Variant(lambda n: n.kind is ir.StatusKind.SUCCESS, "_STATUS_SUCCESS()", {}),
            Variant(lambda n: n.msg is None, '{fn}("")', {"fn": _status_fn}),
            Variant(
                lambda n: n.code is not None,
                "{fn}({msg}, {code})",
                {"fn": _status_fn, "msg": _status_msg, "code": "expr"},
            ),
            Variant(None, "{fn}({msg})", {"fn": _status_fn, "msg": _status_msg}),
        ),
    ),
    # IrBinary — the whole op dispatch, now DATA. Each op is one variant, disjoint
    # by op string; guard order is presentational (a node matches exactly one arm).
    # Pure-template ops carry their C++ shape as data (canonizable against the TSV
    # IrBinary rows); the genuinely-conditional ops (power / bit-equality
    # / set-algebra / floor-div / checked-arith) use a computed slot delegating to
    # the ONE emitter method that defines them. The default arm is reached only for
    # a class-operand `* == !=` (no bare-infix form) → the located raise.
    NodeLowering(
        "IrBinary",
        (
            # ── hash / rotate (function-form, bare operands) ──
            # Each operand is reduced to its hash word first — `a # b` IS the fold of
            # `#a` and `#b` (I.F.ii(a)) — so the combine never sees a narrowing or a
            # class-backed octet.
            Variant(
                lambda n: n.op == "#",
                "ev_hash_combine(static_cast<uint64_t>({left}), static_cast<uint64_t>({right}))",
                {"left": "expr", "right": "expr"},
            ),
            # A rotate takes an unsigned operand; a signed one round-trips (expr_operator).
            Variant(lambda n: n.op in ("LROTATE", "RROTATE"), "{c}", {"c": _bin_rotate}),
            # ── bitwise (bare operands): `(L op R)` ── routed through `_bin_checked`
            # (== `_checked_or_infix` == `_binary_infix`'s `_BIT_BINARY` arm, since
            # `_wrap_infix`/`_checked_arith` both return None for these three ops)
            # rather than a pure template, so the octet materialization these
            # results need — `IrCoerce(OCTET_RESULT)` stamped on the node by
            # `coerce_pass._wrap_octet_result` and lowered by `_coerce_cast_text`
            # off its `kind` — covers them too; see expr_operator.py.
            Variant(lambda n: n.op == "BAND", "{c}", {"c": _bin_checked}),
            Variant(lambda n: n.op == "BOR", "{c}", {"c": _bin_checked}),
            Variant(lambda n: n.op == "BXOR", "{c}", {"c": _bin_checked}),
            # ── logical (value-operand shaped): source spells them `&&`/`||`; codec
            #    synthesis spells the same op `AND`/`OR` — both map to the same C++. ──
            Variant(
                lambda n: n.op in ("AND", "&&"),
                "({left} && {right})",
                {"left": _vo_left, "right": _vo_right},
            ),
            Variant(
                lambda n: n.op in ("OR", "||"),
                "({left} || {right})",
                {"left": _vo_left, "right": _vo_right},
            ),
            # boolean XOR (value-operand shaped): two booleans xor is `a != b`, which
            # yields a bool (bitwise `^` would promote to int). Grammar Article V.
            Variant(
                lambda n: n.op == "XOR",
                "({left} != {right})",
                {"left": _vo_left, "right": _vo_right},
            ),
            # ── arithmetic `+ - *` (value-operand shaped, non-class): the overflow-PANIC
            #    default of I.F.ii(a.iii). Prove-or-check like `/` `%` below — a proven-safe
            #    identity emits raw infix, else the kernel checked helper (_ev_check{add,sub,
            #    mul}) that PANICs on overflow. A class `*` has no bare-infix form (default →
            #    raise); class `+`/`-` are desugared to operator-method IrCalls upstream. The
            #    explicit modular escape is `&+ &- &*` (routed in _wrap_infix). ──
            Variant(
                lambda n: n.op in ("+", "-", "*") and not has_class_operand(n),
                "{c}",
                {"c": _bin_checked},
            ),
            # ── MIXED-SIGN comparison: ahead of every comparison template below,
            #    because the stamp is the whole question and a stamped node must
            #    never fall through to the raw `({left} < {right})` C++ that is
            #    wrong for it. ──
            Variant(
                lambda n: bool(getattr(n, "sign_mode", "")) and n.op in _INTSIGN_CMP,
                "{c}",
                {"c": _bin_intsign_cmp},
            ),
            # ── comparison (value-operand shaped): `==`/`!=` on a class have no infix
            #    form (default → raise; number/decimal `==` is desugared to equals()
            #    upstream); ordering `< > <= >=` never sees a class operand. ──
            Variant(
                lambda n: n.op == "==" and not has_class_operand(n),
                "({left} == {right})",
                {"left": _vo_left, "right": _vo_right},
            ),
            Variant(
                lambda n: n.op == "!=" and not has_class_operand(n),
                "({left} != {right})",
                {"left": _vo_left, "right": _vo_right},
            ),
            Variant(
                lambda n: n.op == "<", "({left} < {right})", {"left": _vo_left, "right": _vo_right}
            ),
            Variant(
                lambda n: n.op == ">", "({left} > {right})", {"left": _vo_left, "right": _vo_right}
            ),
            Variant(
                lambda n: n.op == "<=",
                "({left} <= {right})",
                {"left": _vo_left, "right": _vo_right},
            ),
            Variant(
                lambda n: n.op == ">=",
                "({left} >= {right})",
                {"left": _vo_left, "right": _vo_right},
            ),
            # ── computed ops (no pure-data template — the thin-function escape hatch) ──
            Variant(lambda n: n.op == "^", "{c}", {"c": _bin_power}),
            Variant(lambda n: n.op in ("BEQUALS", "BNEQUALS"), "{c}", {"c": _bin_beq}),
            Variant(lambda n: n.op in ("|+|", "|&|", "|-|"), "{c}", {"c": _bin_setop}),
            Variant(lambda n: n.op == "~/", "{c}", {"c": _bin_floordiv}),
            # ── checked arithmetic (prove-or-check, else value-operand infix): `/` `%`
            #    and the shifts. Genuinely conditional (a proven-safe const operand emits
            #    raw infix; otherwise the kernel checked helper), so a computed slot. ──
            Variant(
                lambda n: n.op in ("/", "%", "LSHIFT", "RSHIFT", "ASHIFT"),
                "{c}",
                {"c": _bin_checked},
            ),
            # ── default: class-operand `* == !=` (no infix lowering) → located raise. ──
            Variant(None, "{rest}", {"rest": lambda em, n: em._binary_default(n)}),
        ),
    ),
    # IrUnary — prefix/postfix unary. The operand is value-operand-shaped (`{x}`);
    # the big-int-literal `-` is a computed sign-fold (first, most-specific arm).
    NodeLowering(
        "IrUnary",
        (
            Variant(_is_neg_bigint, "{c}", {"c": _un_bigint}),
            Variant(lambda n: n.op == "BNOT", "{c}", {"c": _un_bnot}),
            Variant(lambda n: n.op == "!post", "ev_factorial({x})", {"x": _uo}),
            # `#k` (I.F.ii(a)): k mod 2^64. C++'s integral conversion to an unsigned
            # type IS that, at every width (int128 keeps its low half), and `binary`
            # reaches it through its total `operator uint8_t()`.
            Variant(lambda n: n.op == "#", "static_cast<uint64_t>({x})", {"x": _uo}),
            # `++` / `--` on an integer are `x + 1` / `x - 1`, checked the same way (#705);
            # a float, an octet or a code point keeps C++'s own step.
            Variant(lambda n: n.op in _INCDEC, "{c}", {"c": _un_incdec}),
            # default: a `-`/`+`/`!` prefix → `(op x)`.
            Variant(None, "({op}{x})", {"op": "raw", "x": _uo}),
        ),
    ),
)

_BY_NODE: dict = {r.node: r for r in LOWERINGS}


def has_lowering(node) -> bool:
    """Does:    tests whether a node's class has an EXPR row in the canonical table.
    When:    no caller in compiler/ or tests/ today; kept for callers that probe.
    Expects: node: an IR node.
    Returns: True when its class name is in _BY_NODE; else False.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return type(node).__name__ in _BY_NODE


def lower_node(emitter, node) -> str:
    """Does:    realises an EXPRESSION node as C++ from its canonical table row: the first
             Variant whose `when` holds (or the default arm) fills its slots and formats
             its template.
    When:    the IrEmitter's expression dispatch (emitter/shell.py `_EXPR_EMIT`), for every
             expression node with a row.
    Expects: emitter: the IrEmitter; its `emit_expr` lowers each `expr` slot, and computed
             slots may call any of its methods. node: an IR expression node.
    Returns: the C++ text. An `expr` slot is the field lowered recursively, a `raw` slot
             the field's `str`, a callable slot its result.
    Mutates: nothing of its own; a slot's emitter method may.
    Fails:   never quietly.
    Errors:  KeyError when the node's class has no row, or when no Variant matches; an
             error from a slot propagates.
    """
    row = _BY_NODE[type(node).__name__]
    for v in row.variants:
        if v.when is None or v.when(node):
            vals = {}
            for slot, how in v.slots.items():
                if how == "expr":
                    vals[slot] = emitter.emit_expr(getattr(node, slot))
                elif how == "raw":
                    vals[slot] = str(getattr(node, slot))
                else:  # callable(emitter, node) -> str
                    vals[slot] = how(emitter, node)
            return v.template.format(**vals)
    raise KeyError(f"node_lowering: no variant matched {type(node).__name__}")


# ─────────────────────────────────────────────────────────────────────────────
# STATEMENT catalog. Unlike expressions, statements are INDENT-aware and — every one
# of them — genuinely computed: control flow, multi-line bodies, the drop/return/
# assert/when machinery. None reduces to a pure-data template, so each registers as a
# delegate to its emitter `_s_Ir*` method, called through the indent-aware interpreter
# `lower_stmt(emitter, node, indent)`. node_lowering is thus the single catalog for
# BOTH expr and stmt nodes; the stmt entry names the emitter method that defines it.
# ─────────────────────────────────────────────────────────────────────────────
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
_STMT_TABLE: dict = {
    "IrLet":          lambda em, s, i: em._s_IrLet(s, i),
    "IrAssign":       lambda em, s, i: em._s_IrAssign(s, i),
    "IrIndexAssign":  lambda em, s, i: em._s_IrIndexAssign(s, i),
    "IrMultiAssign":  lambda em, s, i: em._s_IrMultiAssign(s, i),
    "IrIf":           lambda em, s, i: em._s_IrIf(s, i),
    "IrPipeIf":       lambda em, s, i: em._s_IrPipeIf(s, i),
    "IrPipeWhile":    lambda em, s, i: em._s_IrPipeWhile(s, i),
    "IrWhenImplements": lambda em, s, i: em._s_IrWhenImplements(s, i),
    "IrLoop":         lambda em, s, i: em._s_IrLoop(s, i),
    "IrMatch":        lambda em, s, i: em._s_IrMatch(s, i),
    "IrTry":          lambda em, s, i: em._s_IrTry(s, i),
    "IrPanic":        lambda em, s, i: em._s_IrPanic(s, i),
    "IrConcurrent":   lambda em, s, i: em._s_IrConcurrent(s, i),
    "IrParallel":     lambda em, s, i: em._s_IrParallel(s, i),
    "IrSynchronized": lambda em, s, i: em._s_IrSynchronized(s, i),
    "IrUnsafe":       lambda em, s, i: em._s_IrUnsafe(s, i),
    "IrBlock":        lambda em, s, i: em._s_IrBlock(s, i),
    "IrReturn":       lambda em, s, i: em._s_IrReturn(s, i),
    "IrMultiReturn":  lambda em, s, i: em._s_IrMultiReturn(s, i),
    "IrAssert":       lambda em, s, i: em._s_IrAssert(s, i),
    "IrUnreachable":  lambda em, s, i: em._s_IrUnreachable(s, i),
    "IrSnapshot":     lambda em, s, i: em._s_IrSnapshot(s, i),
    "IrStacktrace":   lambda em, s, i: em._s_IrStacktrace(s, i),
    "IrSuperInit":    lambda em, s, i: em._s_IrSuperInit(s, i),
    "IrExprStmt":     lambda em, s, i: em._s_IrExprStmt(s, i),
    "IrBreak":        lambda em, s, i: em._s_IrBreak(s, i),
    "IrContinue":     lambda em, s, i: em._s_IrContinue(s, i),
    "IrForeignStmt":  lambda em, s, i: em._s_IrForeignStmt(s, i),
    "IrDrop":         lambda em, s, i: em._s_IrDrop(s, i),
    "IrSynchRelease": lambda em, s, i: em._s_IrSynchRelease(s, i),
    "IrReportUncaught": lambda em, s, i: em._s_IrReportUncaught(s, i),
}
# fmt: on


def has_stmt_lowering(node) -> bool:
    """Does:    tests whether a node's class has a STATEMENT entry in the catalog.
    When:    no caller in compiler/ or tests/ today.
    Expects: node: an IR node.
    Returns: True when its class name is in _STMT_TABLE; else False.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return type(node).__name__ in _STMT_TABLE


def lower_stmt(emitter, node, indent) -> str:
    """Does:    realises a STATEMENT node as C++ through its catalog entry, which calls the
             emitter's indent-aware `_s_Ir*` method.
    When:    the IrEmitter's statement dispatch (emitter/shell.py), for every statement node.
    Expects: emitter: the IrEmitter. node: an IR statement node. indent: the indentation
             the emitter method takes.
    Returns: the method's C++ text.
    Mutates: nothing of its own; the emitter method may.
    Fails:   never quietly.
    Errors:  KeyError when the node's class has no entry; an error from the emitter method
             propagates.

    All stmt entries are computed (indent-aware) delegates, so this is a distinct
    interpreter from `lower_node`.
    """
    return _STMT_TABLE[type(node).__name__](emitter, node, indent)
