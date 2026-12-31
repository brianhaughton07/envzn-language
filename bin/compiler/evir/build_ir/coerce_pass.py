# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/coerce_pass.py — stamp every
# scalar crossing the analyzer admitted with the CoerceKind that admitted it.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# The coercion is stated on the IR. `compiler/common/coercion.py` names WHICH
# clause of the default-deny conversion check admits a `src -> dst` scalar
# crossing; this pass is its SECOND caller, after the analyzer — it
# reads the slot type off the IR itself at each gated position (`IrLet.type`,
# `IrAssign.target_type`, `IrIndexAssign.target_type`, the enclosing method's
# `return_type`, `IrCall.callee.params`, a resolved INIT's param types,
# `IrArrayLit.type.inner`) and wraps the value in `IrCoerce` when both the slot
# and the value's own `.type` are scalar primitives with different names.
#
# WHY A SEPARATE PASS, NOT A LINE IN `lower_expr`. Inserting the wrapper at the
# `builder.py` stamp point would blind four deref edges in `normalize_value_derefs.py`
# to the mirror-accessor `IrIndex` they pattern-match for. So this pass runs
# from `driver.py` immediately AFTER `normalize_arg_ops` and BEFORE
# `insert_module_drops` — after every other shape-transition pass has
# already run its own pattern matches against the UN-wrapped tree.
#
# THE INVARIANT: byte-identical emit. `coerce_stamp` never REJECTS a
# program — it only NAMES what the analyzer already admitted, or (when the
# shared `coercion_kind` refuses to answer on the IR's narrower shape) leaves
# the value unwrapped, which is by construction the OLD, already-green code
# path (see `EV_COERCE_STRICT` below for how to audit "unstated" instead of
# silently trusting it).
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses as dc
import math
import os as _os
from typing import TYPE_CHECKING, Any

from compiler.common import primitives
from compiler.common import coercion
from compiler.common import fallback_census as _census
from compiler.evir import nodes as ir
from compiler.evir import shape_queries as sq

from compiler.common.resolved_type import ResolvedType, TypeKind, prim
from .drop_insertion import _rebuild_nested
from .normalize_value_derefs import _plain_value_return
from .errors import IrBuildError
from compiler.evir.value_shape import classify_value_shape
from compiler.evir.ir_walker import map_exprs

if TYPE_CHECKING:
    from ..module import IrModule
    from compiler.common.type_universe import TypeUniverse

# `EV_COERCE_STRICT=1` — raise `IrBuildError` instead of silently leaving a
# scalar crossing unstamped. Never armed in an ordinary build; the totality
# test (`tests/test_coerce_pass.py`) is what runs the kernel under it.
_STRICT = bool(_os.environ.get("EV_COERCE_STRICT"))
# `EV_COERCE_DEBUG=1` — print one line per UNSTATED crossing (position, src,
# dst, span) to stderr as it is found. Diagnostic aid for auditing the
# `coerce.*` fallback-census counts `run_fallback_census.sh` ratchets;
# never armed in an ordinary build.
_DEBUG = bool(_os.environ.get("EV_COERCE_DEBUG"))


# ── shape-reading helpers — the IR-side twin of expr_diagnostics's AST-side
#    `_crossing_shape_of` / `_fold_const` / `_value_upper_bound_bits` /
#    `_is_bit_literal`. Mirrors those functions clause for clause, reading an
#    `IrExpr`'s own `.type`/`.op`/operand fields instead of `expr_types`. ─────
def _prim_name(t: "ResolvedType | None") -> str | None:
    """Does:    names the primitive of a bare scalar `ResolvedType`: the test for a gated
             position.
    When:    throughout this module: _wrap_for_slot, _crossing_shape_of_ir,
             _value_upper_bound_bits_ir, _resolve_create_params, _array_create_slot,
             _multi_slot_crosses, _map_conversion_op, _wrap_octet_result, _wrap_char_offset;
             also tests/test_coerce_pass.py.
    Expects: t: a ResolvedType, or None.
    Returns: the canonical primitive name; None when `t` is not a gated position — absent, a
             structural wrapper (array/N-D/optional/reference/pipe/multi), a non-PRIMITIVE
             kind (class/interface/struct/enum/group/status/lambda/…), or unresolved.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.

    IR primitive names are ALREADY canonical (`resolved_type.py`'s `prim()`
    contract — build_ir canonicalizes before minting), unlike the AST side,
    which calls `primitives.canonical(...)` because a TypeRef spelling may be
    an alias.
    """
    if t is None or t.kind is not TypeKind.PRIMITIVE or t.is_wrapper or t.decl is None:
        return None
    return t.decl.name


def _fold_const_ir(expr):
    """Does:    folds a compile-time-constant numeric IR expression to its Python value.
    When:    _crossing_shape_of_ir (the shape's `folded_const`) and
             _value_upper_bound_bits_ir; itself, on each operand.
    Expects: expr: an IR expression.
    Returns: an integer or float literal's value, or the fold of a unary `-`, a `^` (integer
             operands, exponent 0 to 64, base at most 2**32 in magnitude), or a `+ - * / ~/ %`.
             `/` by zero gives an infinity of the dividend's sign, or nan for 0 / 0.
    Mutates: nothing.
    Fails:   returns None when not foldable: any other node, an operand that does not fold, a
             `^` outside those bounds, a `~/` or `%` by zero.
    Errors:  never; a ZeroDivisionError or ValueError while folding answers None.

    Mirrors `expr_diagnostics._fold_const` minus the postfix-factorial arm (no IR op
    spells `!post` — `IrUnary`/`IrBinary`'s op vocabulary at this altitude has nothing
    to peel there; omitting it is conservative; see the module header's "the
    invariant" — an under-fold can only ever leave a value UNSTAMPED, never wrongly
    cast).
    """
    if isinstance(expr, ir.IR_INTEGER_LITERALS):
        return expr.value
    if isinstance(expr, ir.IrFloatLit):
        return expr.value
    if isinstance(expr, ir.IrUnary) and expr.op == "-":
        v = _fold_const_ir(expr.operand)
        return None if v is None else -v
    if isinstance(expr, ir.IrBinary) and expr.op == "^":
        a = _fold_const_ir(expr.left)
        b = _fold_const_ir(expr.right)
        if a is None or b is None:
            return None
        if isinstance(a, int) and isinstance(b, int) and 0 <= b <= 64 and abs(a) <= (1 << 32):
            return a**b
        return None
    if isinstance(expr, ir.IrBinary) and expr.op in ("+", "-", "*", "/", "~/", "%"):
        a = _fold_const_ir(expr.left)
        b = _fold_const_ir(expr.right)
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
                if b != 0:
                    return a / b
                return math.copysign(math.inf, a) if a != 0 else math.nan
            if expr.op == "~/":
                if b == 0:
                    return None
                return math.floor(a / b)
            if expr.op == "%":
                return a % b if b != 0 else None
        except (ZeroDivisionError, ValueError):
            return None
    return None


def _value_upper_bound_bits_ir(expr):
    """Does:    bounds an expression's significant bits from a constant mask, modulo or right
             shift. Mirrors `expr_diagnostics._value_upper_bound_bits`.
    When:    _crossing_shape_of_ir, for the shape's `value_bits`.
    Expects: expr: an IR expression.
    Returns: for `BAND`, the bit length of a non-negative constant operand (the right one
             tried first); for `%`, the bit length of one less than a positive constant
             divisor; for `RSHIFT`, the left operand's primitive width less a non-negative
             constant shift, never below 0.
    Mutates: nothing.
    Fails:   returns None for any other node, and when no operand gives a bound.
    Errors:  never.
    """
    if not isinstance(expr, ir.IrBinary):
        return None
    if expr.op == "BAND":
        for operand in (expr.right, expr.left):
            c = _fold_const_ir(operand)
            if isinstance(c, int) and c >= 0:
                return c.bit_length()
    elif expr.op == "%":
        c = _fold_const_ir(expr.right)
        if isinstance(c, int) and c > 0:
            return (c - 1).bit_length()
    elif expr.op == "RSHIFT":
        k = _fold_const_ir(expr.right)
        sname = _prim_name(getattr(expr.left, "type", None))
        sp = primitives.get(sname) if sname else None
        if isinstance(k, int) and k >= 0 and sp is not None and sp.bit_width:
            return max(0, sp.bit_width - k)
    return None


def _is_bit_literal_ir(node) -> bool:
    """Does:    tests whether a node is an integer literal.
    When:    _crossing_shape_of_ir, for the literal side of a `BAND`, `BOR` or `BXOR`.
    Expects: node: an IR expression.
    Returns: True for any of ir.IR_INTEGER_LITERALS; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return isinstance(node, ir.IR_INTEGER_LITERALS)


def _crossing_shape_of_ir(value: "ir.IrExpr") -> coercion.CrossingShape:
    """Does:    builds the `coercion.CrossingShape` for one VALUE expression read off the IR —
             the build_ir-side twin of `analyze/expr_diagnostics._crossing_shape_of`, which
             `coercion.py` serves for the analyzer.
    When:    _wrap_for_slot and _wrap_char_offset; also tests/test_coerce_pass.py.
    Expects: value: an IR expression.
    Returns: the CrossingShape. Its operator facts (octet, char and mixed-sign operands, a
             literal mask) are set only for an IrBinary; `folded_const`, `value_bits`,
             `is_literal` and `literal_is_bit_pattern` for any value, the operand of a unary
             `-` being the one tested as a literal.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Mirrors it clause for clause; see that function for the derivation this
    reproduces.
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
    if isinstance(value, ir.IrBinary):
        op = value.op
        left_name = _prim_name(getattr(value.left, "type", None))
        right_name = _prim_name(getattr(value.right, "type", None))
        left_prim = primitives.get(left_name) if left_name else None
        right_prim = primitives.get(right_name) if right_name else None
        left_is_octet = left_prim is not None and left_prim.kind == "binary"
        right_is_octet = right_prim is not None and right_prim.kind == "binary"
        octet_operands = int(left_is_octet) + int(right_is_octet)
        octet_on_left = left_is_octet
        if octet_operands == 1:
            partner_prim = right_prim if left_is_octet else left_prim
            partner_kind = partner_prim.kind if partner_prim is not None else None
        # I.D.i(b.ii)'s char offset — the analyzer's twin stamps the same three.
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
        # MIXED-SIGN `+ - *` — the analyzer's twin stamps the same two facts.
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
            left, right = value.left, value.right
            lit, other = (left, right) if _is_bit_literal_ir(left) else (right, left)
            if _is_bit_literal_ir(lit) and not _is_bit_literal_ir(other):
                other_name = _prim_name(getattr(other, "type", None))
                other_prim = primitives.get(other_name) if other_name else None
                if other_prim is not None and other_prim.kind in ("signed_int", "unsigned_int"):
                    masked_by_literal_fitting_octet = True
    node = value
    if isinstance(node, ir.IrUnary) and node.op == "-":
        node = node.operand
    is_literal = isinstance(node, ir.IR_INTEGER_LITERALS)
    literal_is_bit_pattern = isinstance(node, ir.IrBinaryLit)
    return coercion.CrossingShape(
        op=op,
        octet_operands=octet_operands,
        octet_on_left=octet_on_left,
        char_operands=char_operands,
        char_on_left=char_on_left,
        char_width=char_width,
        partner_kind=partner_kind,
        folded_const=_fold_const_ir(value),
        is_literal=is_literal,
        literal_is_bit_pattern=literal_is_bit_pattern,
        value_bits=_value_upper_bound_bits_ir(value),
        masked_by_literal_fitting_octet=masked_by_literal_fitting_octet,
        mixed_sign_operands=mixed_sign_operands,
        mixed_sign_max_width=mixed_sign_max_width,
    )


# ── the one wrap decision, every gated position funnels through this ─────────
def _wrap_for_slot(
    value: "ir.IrExpr",
    slot_type: "ResolvedType | None",
    u,
    *,
    declaring_target: str | None = None,
    pos: str = "",
) -> "ir.IrExpr":
    """Does:    wraps `value` in an `IrCoerce` targeting `slot_type` when both are scalar
             primitives (or the source an ENUM) with different names and
             `coercion.coercion_kind` can name which clause admits the crossing.
    When:    every gated position funnels through it: _wrap_expr_position (call and CREATE
             arguments, an array CREATE's capacity, array-literal elements) and _walk_body
             (Let, Assign, IndexAssign, Return, FOR-range bounds, MultiReturn).
    Expects: value: an IR expression. slot_type: the destination type, or None. u: the
             TypeUniverse, for the value-shape stamp. declaring_target: the primitive a
             conversion operator declares it returns, or None. pos: the position's name,
             for the debug line and the strict-mode error.
    Returns: a new IrCoerce of the admitted kind with `value_shape` stamped; `value`
             UNCHANGED for no slot type, identical names, a non-primitive/wrapper on either
             side, an `opaque` slot, a crossing `coercion_kind` refuses to answer on the IR's
             narrower shape, and a DEFER_UPSTREAM or CONST_ADOPTS answer.
    Mutates: the fallback census: `coerce.unstated`, `coerce.adopted` or `coerce.stamped`.
             Under EV_COERCE_DEBUG it writes an EV_COERCE_UNSTATED line to stderr per
             unstated crossing.
    Fails:   leaves `value` unwrapped as above: the old, already-green lowering runs
             untouched, which is what makes the pass byte-identical by construction rather
             than by inspection.
    Errors:  IrBuildError for an unstated crossing under EV_COERCE_STRICT; for an IDENTITY
             answer on name-differing types; and for a WIDEN that narrows an integer. Each
             is a compiler bug, never a user error.
    """
    if slot_type is None:
        return value
    src_type = getattr(value, "type", None)
    src_name = _prim_name(src_type)
    src_is_enum = False
    if (
        src_name is None
        and src_type is not None
        and not src_type.is_wrapper
        and src_type.kind is TypeKind.ENUM
        and src_type.decl is not None
    ):
        # `_prim_name`'s "scalar PRIMITIVE" gate excludes ENUM by design (an
        # enum names no primitive) — `ENUM_TO_INT` needs this
        # source admitted anyway, so ask the ENUM question directly rather
        # than widening `_prim_name` itself (which every OTHER caller in this
        # module still wants to answer "not a primitive" for).
        src_is_enum = True
        src_name = src_type.decl.name
    dst_name = _prim_name(slot_type)
    if src_name is None or dst_name is None or src_name == dst_name:
        return value
    # AN `opaque` SLOT IS TYPE-ERASED, NOT A SCALAR DESTINATION. It
    # is the variadic `format(...)` parameter: the value is packed as itself and
    # the Formatter renders it by its own type, so there is no width or sign to
    # cross into — `coercion_kind` rightly names no clause, and the emitter's
    # `_maybe_cast_octet` (the only re-derivation an unstated crossing falls to)
    # acts only when one side is `binary`, which `opaque` never is. Counting it
    # as `coerce.unstated` recorded a refused crossing that does not exist.
    if dst_name == "opaque":
        return value
    shape = _crossing_shape_of_ir(value)
    if src_is_enum:
        shape = dc.replace(shape, src_is_enum=True)
    kind = coercion.coercion_kind(src_name, dst_name, shape, declaring_target=declaring_target)
    if kind is None:
        _census.note("coerce.unstated")
        if _DEBUG:
            import sys as _sys

            print(
                f"EV_COERCE_UNSTATED {pos or '?'} {src_name} -> {dst_name} "
                f"at {getattr(value, 'span', None)!r}",
                file=_sys.stderr,
            )
        if _STRICT:
            raise IrBuildError(
                f"unstated scalar coercion {src_name} -> {dst_name} at "
                f"{getattr(value, 'span', None)!r} (shape={shape!r}) — the "
                f"analyzer admitted this crossing but coercion_kind refuses "
                f"it on the IR's narrower shape; find the missing clause "
                f"before shipping EV_COERCE_STRICT clean.",
                node=value,
            )
        return value
    if kind is coercion.CoerceKind.IDENTITY:
        # Unreachable: `src_name == dst_name` already returned above, and that
        # is the ONLY path `coercion_kind` returns IDENTITY from (its own
        # `admitted == "identity"` arm is marked unreachable in its docstring
        # for the same reason). A real hit here is a coercion.py invariant
        # break, not a decision this pass can make.
        raise IrBuildError(
            f"coercion_kind returned IDENTITY for a name-differing crossing "
            f"{src_name} -> {dst_name} — a coercion.py invariant broke",
            node=value,
        )
    if kind is coercion.CoerceKind.DEFER_UPSTREAM:
        # Arrays / N-D / non-primitive / C-ABI boundary — not this node's
        # question to answer (see coercion.py's DEFER_UPSTREAM docstring).
        # `_prim_name` already excludes wrapper/non-PRIMITIVE types on both
        # sides, so this fires only for the C-ABI arm in practice.
        return value
    if kind is coercion.CoerceKind.CONST_ADOPTS:
        # A folded constant landing in a non-numeric slot (boolean/char*/
        # opaque) is NOT a crossing (coercion.py's CONST_ADOPTS docstring) —
        # a literal adopts its slot, so there is nothing to wrap: the value
        # is already emitted at the slot's type by the existing, un-touched
        # lowering. Censused separately from `coerce.stamped` (a real
        # IrCoerce) and from `coerce.unstated` (a refused crossing) so the
        # ratchet can see this shape on its own — it is neither.
        _census.note_covered("coerce.adopted")
        return value
    if kind is coercion.CoerceKind.WIDEN:
        # A WIDEN kind promises a reader of the IR that no value is lost by the
        # width; a typed backend picks its instruction from it. A WIDEN onto a
        # narrower integer is a coercion.py clause labelled wrong, never a
        # program error.
        src_prim, dst_prim = primitives.get(src_name), primitives.get(dst_name)
        if (
            src_prim is not None
            and dst_prim is not None
            and src_prim.bit_width is not None
            and dst_prim.bit_width is not None
            and src_prim.kind in ("signed_int", "unsigned_int")
            and dst_prim.kind in ("signed_int", "unsigned_int")
            and src_prim.bit_width > dst_prim.bit_width
        ):
            raise IrBuildError(
                f"a WIDEN coerce narrows {src_name} -> {dst_name} at "
                f"{getattr(value, 'span', None)!r} — coercion_kind labelled a "
                f"narrowing crossing as a widening",
                node=value,
            )
    _census.note_covered("coerce.stamped")
    node = ir.IrCoerce(
        value=value, kind=kind, type=slot_type, span=getattr(value, "span", None) or ir.Span()
    )
    return dc.replace(node, value_shape=classify_value_shape(node, u))


# ── expr-level gated positions (reachable anywhere via map_exprs): CALL args,
#    CREATE args, ARRAY LITERAL elements ─────────────────────────────────────
class _StructInits(tuple):
    """A STRUCT presented as a one-candidate INIT list, so `_resolve_create_params`
    reads field types through the same `(.params[i].type)` shape it uses for a
    class INIT. Positional construction over the declared fields IS the struct's
    only signature, so there is exactly one candidate and no overload question."""

    __slots__ = ()

    def __new__(cls, st):
        """Does:    builds a STRUCT's one-candidate INIT list: a single signature whose params are
                 the struct's fields.
        When:    _build_init_index, for each top-level and nested struct.
        Expects: st: an IrStruct.
        Returns: a _StructInits holding one signature.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """

        class _Sig:
            __slots__ = ("params",)

            def __init__(self, fields):
                """Does:    holds a struct's fields as the signature's `params`, so
                         `.params[i].type` reads a field's type.
                When:    _StructInits.__new__.
                Expects: fields: the struct's IrFields.
                Returns: nothing.
                Mutates: self.params.
                Fails:   never.
                Errors:  never.
                """
                self.params = tuple(fields)

        return super().__new__(cls, (_Sig(st.fields),))


def _build_init_index(root: "IrModule", deps) -> dict:
    """Does:    indexes every declared INIT (the primary + `extra_inits`) by TypeId over root +
             deps, so a CREATE's arity can be matched against candidates of the same shape
             `_init_params` resolves against, at least for the common single-candidate case
             (see `_resolve_create_params`).
    When:    coerce_stamp, once per module.
    Expects: root: the module's IrModule. deps: the dependency IrModules, or None.
    Returns: {TypeId: (IrInit, ...)} for each class with an INIT; a _StructInits for each
             top-level struct and each struct nested in a class, namespace or struct; and
             under the key "__structs_by_name__", {name: IrStruct} for the struct names that
             are unique across the build.
    Mutates: nothing.
    Fails:   leaves an ambiguous struct name out of the name map; a class with no INIT has
             no entry.
    Errors:  never.

    The build_ir-side stand-in for the emitter's `_class_inits`
    (cxx_emit/emitter/decl_init.py), which build_ir has no equivalent of.
    """
    idx: dict = {}
    # A CREATE's TypeId may carry no module (`TypeId('FirstUnitInfo', None, None)`)
    # while the declaration's does, so an exact-id lookup misses. A NAME-keyed
    # side map closes that, and only for names that are UNIQUE across the build —
    # an ambiguous name resolves to nothing, because a WRONG slot type here would
    # wrap with the wrong coercion (the module docstring's own caution).
    by_name: dict = {}
    _dupe: set = set()
    for mod in (root, *(deps or ())):
        # STRUCTS TOO. A STRUCT has no INIT — construction is
        # POSITIONAL OVER ITS FIELDS — so `init_idx` never held one and every
        # struct CREATE landed in `coerce.unslotted`, unwrapped. Two structs
        # alone (`FirstUnitInfo`, `Pow5Entry`) accounted for 284 of the kernel's
        # 397 unresolved CREATEs. The field types ARE the slot types, exactly as
        # an INIT's params would be, so they index the same way.
        for st in getattr(mod, "structs", None) or ():
            idx.setdefault(st.id, _StructInits(st))
            _n = getattr(st.id, "name", None)
            if _n in by_name and by_name[_n] is not st:
                _dupe.add(_n)
            by_name.setdefault(_n, st)
        # PRIVATE NESTED structs too — `IrClass.nested_types`. `FirstUnitInfo`
        # (nested in UTFCodec) alone was 256 of the kernel's 397 unresolved
        # CREATEs, and a module-level sweep never sees it.
        # NESTED decls hang off CLASSES, NAMESPACES and STRUCTS alike — every
        # node kind the emitter reads `nested_types` from. Walking only classes
        # missed `UTFCodec.FirstUnitInfo` entirely (UTFCodec is a NAMESPACE),
        # which alone was 256 of the kernel's 397 unresolved CREATEs — the
        # `PRIVATE CONSTANT FirstUnitInfo[256] firstUnitTable` initialiser.
        for _owner in (
            tuple(mod.classes)
            + tuple(getattr(mod, "namespaces", None) or ())
            + tuple(getattr(mod, "structs", None) or ())
        ):
            for nt in getattr(_owner, "nested_types", None) or ():
                if isinstance(nt, ir.IrStruct):
                    idx.setdefault(nt.id, _StructInits(nt))
                    _n = getattr(nt.id, "name", None)
                    if _n in by_name and by_name[_n] is not nt:
                        _dupe.add(_n)
                    by_name.setdefault(_n, nt)
        for c in mod.classes:
            lst = []
            if c.init is not None:
                lst.append(c.init)
            lst.extend(c.extra_inits or ())
            if lst:
                idx[c.id] = tuple(lst)
    idx["__structs_by_name__"] = {k: v for k, v in by_name.items() if k and k not in _dupe}
    return idx


def _resolve_create_params(node: "ir.IrCreate", init_idx: dict):
    """Does:    finds the declared parameter types of the INIT a CREATE calls (a struct's field
             types).
    When:    _wrap_expr_position, for each IrCreate that is not an array CREATE.
    Expects: node: the IrCreate. init_idx: the index _build_init_index built.
    Returns: the types, as a tuple, from the first rule that decides: the INIT the upstream
             overload decision chose (`shape_queries.chosen_init`); for a TypeId with no
             entry, the fields of a uniquely named struct with as many fields as arguments;
             the one same-arity candidate; among several, the one taking every argument at
             its own type, else the one viable candidate (_viable).
    Mutates: nothing.
    Fails:   returns None when it cannot be resolved on the IR alone: no indexed class, no
             arity match, or several viable same-arity candidates. An unresolved position is
             safe (see `_wrap_for_slot` — no slot type means no wrap), where a WRONG
             resolution would not be.
    Errors:  none of its own; an error from shape_queries propagates.

    Unlike the emitter's `_init_params`, which ranks by ARG TYPE when several
    same-arity overloads exist, it does not reimplement `_param_viable` /
    `_param_key_matches`'s ranking a second time on the IR.
    """
    inits = init_idx.get(node.cls)
    if inits and not isinstance(inits, _StructInits):
        decided = sq.chosen_init(node, inits)  # the overload decision, made upstream
        if decided is not None:
            return tuple(p.type for p in decided.params)
    if not inits:
        _st = (init_idx.get("__structs_by_name__") or {}).get(getattr(node.cls, "name", None))
        if _st is not None and len(_st.fields) == len(node.args):
            return tuple(f.type for f in _st.fields)
        return None
    n = len(node.args)
    candidates = [i for i in inits if len(i.params) == n]
    if len(candidates) > 1:
        # AN EXACT MATCH IS NOT A RANKING. When exactly one same-arity INIT takes
        # every argument at its OWN type, that is the constructor — no judgment is
        # made between candidates. build_ir's own `_widen_into_number` writes
        # `CREATE Number(<int64 cast>)` against Number's int64 / uint64 / float64
        # INITs, and the scalar arm below admits all three (372 unresolved CREATEs
        # in one smoke, fallback census). The analyzer's choice belongs ON
        # IrCreate; until it is, identity is decided here and nothing else is.
        exact = [
            i
            for i in candidates
            if all(
                sq._same_type(p.type, getattr(a, "type", None)) for p, a in zip(i.params, node.args)
            )
        ]
        if len(exact) == 1:
            return tuple(p.type for p in exact[0].params)

        # SAME-ARITY OVERLOADS resolve when exactly ONE is viable by its argument
        # types: a position matches when the types are the same
        # (`shape_queries._same_type`, the matcher `normalize_arg_ops` already
        # uses) or when both are bare scalars — a scalar crossing is this pass's
        # own business, decided per slot below. `DynamicString(int64)` beside
        # `DynamicString(REFERENCE String)` is the common shape. Two or more
        # viable candidates still resolve to nothing, as before: the ranking
        # that separates them is the analyzer's, not something to re-derive.
        def _viable(init):
            """Does:    tests whether a same-arity INIT can take every argument: at each position
                     the types are the same (`shape_queries._same_type`) or both are bare
                     scalars.
            When:    _resolve_create_params, when no single candidate takes every argument at its
                     own type.
            Expects: init: a candidate IrInit.
            Returns: True or False.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return all(
                sq._same_type(p.type, getattr(a, "type", None))
                or (
                    _prim_name(p.type) is not None
                    and _prim_name(getattr(a, "type", None)) is not None
                )
                for p, a in zip(init.params, node.args)
            )

        candidates = [i for i in candidates if _viable(i)]
    if len(candidates) != 1:
        return None
    return tuple(p.type for p in candidates[0].params)


_ARRAY_CREATE_KINDS = (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.FIXED_ARRAY)


def _array_create_slot(node):
    """Does:    finds the slot of an ARRAY `CREATE(x)` (`binary[] out := CREATE(n)`).
    When:    _wrap_expr_position, before an INIT is looked up.
    Expects: node: an IrCreate.
    Returns: `int64` for a scalar argument, a CAPACITY (the 1-D array surface is 64-bit,
             I.J.i); the array type itself for an array or REFERENCE argument, an array to
             COPY.
    Mutates: nothing.
    Fails:   returns None when the CREATE's type is not an array, sso or fixed array, when
             it has other than one argument, and when the argument is untyped or of another
             kind; it then resolves as before.
    Errors:  never.

    Such a node's `cls` is the ELEMENT type, so there is no INIT to look up — the
    array constructor is the language's, not a class's.
    """
    t = getattr(node, "type", None)
    if t is None or t.kind not in _ARRAY_CREATE_KINDS or len(node.args) != 1:
        return None
    at = getattr(node.args[0], "type", None)
    if at is None:
        return None
    if _prim_name(at) is not None:
        return prim("int64")
    if at.kind in _ARRAY_CREATE_KINDS or at.kind is TypeKind.REFERENCE:
        return t
    return None


def _variadic_tail(callee, method_idx) -> bool:
    """Does:    tests whether the callee's LAST declared parameter is variadic (`opaque...
             args`).
    When:    _wrap_expr_position, when a call has more arguments than declared parameters.
    Expects: callee: the call's MethodId. method_idx: the index shape_queries.index_methods
             built, or None.
    Returns: True when the declaring IrParam is marked `variadic`; False otherwise.
    Mutates: nothing.
    Fails:   answers False when `method_idx` is None or the parameters do not resolve.
    Errors:  none of its own; an error from shape_queries.resolve_params propagates.

    Arguments past the declared count then all take that parameter as their slot —
    the rule `normalize_arg_ops` already applies when it stamps them. `MethodId`
    carries parameter TYPES only, so the flag is read off the declaring IrParam.
    """
    params = sq.resolve_params(callee, method_idx) if method_idx is not None else None
    if not params:
        return False
    return bool(getattr(params[-1], "variadic", False))


def _ops_after_wrap(ops, old_args, new_args):
    """Does:    recomputes the argument ops once some arguments are wrapped in an IrCoerce: a
             wrapped argument's `MOVE` becomes `MOVE_EXPR`, and its `DEREF_SLOT` becomes
             `PASS`.
    When:    _wrap_expr_position, after wrapping a call's or a CREATE's arguments.
    Expects: ops: the node's `arg_ops`, or an empty/None value. old_args: the arguments
             before wrapping. new_args: the same arguments after it.
    Returns: a new tuple of ops; `ops` itself when it is empty or None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A `MOVE` names the variable it moves (`std::move(d)`, `normalize_arg_ops`); a
    coerced argument is no longer that variable but a fresh value converted from it,
    so its op becomes `MOVE_EXPR`, the move of the expression. Without it
    `fs->append(d)` with a float32 `d` into a float64[] failed in the backend (E9039),
    naming a variable that was no longer the argument.

    A `DEREF_SLOT` reads the success slot of an Array-wrapper subscript's tuple. A
    coerced subscript is a converted value, not that tuple: the coercion reads the
    element itself, so the op is `PASS`. Without it `wide(xs[0])` with an int32 `xs[0]`
    at an int64 parameter emitted `*_EvGet<0>(static_cast<int64_t>(…))`, which clang
    refused (E9028).
    """
    if not ops:
        return ops
    out = list(ops)
    for i, (a, w) in enumerate(zip(old_args, new_args)):
        if w is not a and i < len(out) and out[i] == "MOVE":
            out[i] = "MOVE_EXPR"
        elif w is not a and i < len(out) and out[i] == "DEREF_SLOT":
            out[i] = "PASS"
    return tuple(out)


def _wrap_expr_position(node, u, init_idx: dict, method_idx=None):
    """Does:    wraps the scalar crossings at the three expr-level gated positions, dispatched
             by node kind: call arguments, CREATE arguments (an array CREATE's capacity
             included) and array-literal elements.
    When:    coerce_stamp, through a single `map_exprs` bottom-up walk that reaches every one
             of these anywhere in the tree, mirroring `normalize_shapes.py`'s `fn` shape.
    Expects: node: an IR expression. u: the TypeUniverse. init_idx: the index
             _build_init_index built. method_idx: the index shape_queries.index_methods
             built, or None.
    Returns: a copy with the wrapped arguments or elements (and, for a call or CREATE, the
             ops _ops_after_wrap recomputes); `node` itself when nothing wraps or it is
             another kind.
    Mutates: the fallback census: `coerce.unslotted` for an argument with no known slot,
             plus whatever _wrap_for_slot records.
    Fails:   leaves an argument unwrapped when its slot is unknown: a callee whose params are
             not declared, an argument past the declared count with no variadic tail, a
             CREATE whose INIT does not resolve.
    Errors:  none of its own; an IrBuildError from _wrap_for_slot propagates.
    """
    if isinstance(node, ir.IrCall):
        callee = node.callee
        if not getattr(callee, "params_declared", False) or not node.args:
            if node.args:
                _census.note("coerce.unslotted")
            return node
        params = callee.params
        new_args = list(node.args)
        changed = False
        variadic = len(node.args) > len(params) and _variadic_tail(callee, method_idx)
        for i, a in enumerate(node.args):
            if i >= len(params) and not variadic:
                _census.note("coerce.unslotted")
                continue
            slot = params[i] if i < len(params) else params[-1]
            w = _wrap_for_slot(a, slot, u, pos="CallArg")
            if w is not a:
                new_args[i] = w
                changed = True
        if not changed:
            return node
        return dc.replace(
            node, args=tuple(new_args), arg_ops=_ops_after_wrap(node.arg_ops, node.args, new_args)
        )
    if isinstance(node, ir.IrCreate):
        if not node.args:
            return node
        cap = _array_create_slot(node)
        if cap is not None:
            w = _wrap_for_slot(node.args[0], cap, u, pos="ArrayCapacity")
            return (
                dc.replace(node, args=(w,) + tuple(node.args[1:]))
                if w is not node.args[0]
                else node
            )
        params = _resolve_create_params(node, init_idx)
        if params is None:
            _census.note("coerce.unslotted")
            return node
        new_args = list(node.args)
        changed = False
        for i, a in enumerate(node.args):
            if i >= len(params):
                _census.note("coerce.unslotted")
                continue
            w = _wrap_for_slot(a, params[i], u, pos="CreateArg")
            if w is not a:
                new_args[i] = w
                changed = True
        if not changed:
            return node
        return dc.replace(
            node, args=tuple(new_args), arg_ops=_ops_after_wrap(node.arg_ops, node.args, new_args)
        )
    if isinstance(node, ir.IrArrayLit):
        t = node.type
        if t is None or not t.is_wrapper or not node.elements:
            return node
        inner = t.inner
        new_elems = list(node.elements)
        changed = False
        for i, el in enumerate(node.elements):
            w = _wrap_for_slot(el, inner, u, pos="ArrayLitElem")
            if w is not el:
                new_elems[i] = w
                changed = True
        return dc.replace(node, elements=tuple(new_elems)) if changed else node
    return node


# ── statement-level gated positions (need method/scope context) ─────────────
def _multi_slot_crosses(rhs, slots) -> bool | None:
    """Does:    decides whether a destructure `a, b := f()` crosses a scalar width in any slot.
    When:    _walk_body, for each IrMultiAssign; also tests/test_coerce_slots.py.
    Expects: rhs: the destructured expression; its callee's `returns` are the sources.
             slots: the IrMultiAssign's slots, each carrying its DESTINATION type.
    Returns: False when every non-discard slot receives exactly its own type, so the
             position is fully decided and nothing needs stating. True when some slot
             receives a different scalar, a crossing this pass has no node to state (the
             value is a tuple element, not an expression).
    Mutates: nothing.
    Fails:   returns None when the sources are not known: no callee returns, or a count
             that differs from the slots'.
    Errors:  never.

    The source of position i is the callee's declared return i (`MethodId.returns`,
    multi-returns included).
    """
    callee = getattr(rhs, "callee", None)
    returns = tuple(getattr(callee, "returns", ()) or ())
    if not returns or len(returns) != len(slots):
        return None
    for src, slot in zip(returns, slots):
        if slot.is_discard or slot.type is None:
            continue
        a, b = _prim_name(src), _prim_name(slot.type)
        if a is not None and b is not None and a != b:
            return True
    return False


def _walk_body(body, return_type, plain_ret: bool, declaring_target, u, multi_types: tuple = ()):
    """Does:    wraps the scalar crossings at the statement-level gated positions of one body
             and every body nested in it: an IrLet's init, an IrAssign's or IrIndexAssign's
             value, a plain-value RETURN, a FOR-range loop's bounds against its counter, and
             each value of a multi-value RETURN. It counts a destructure's slots.
    When:    _map_method, _map_init, _map_conversion_op, and coerce_stamp (a class's
             cleanup body); itself, through _rebuild_nested, for each nested body.
    Expects: body: a tuple of statements, or None or empty. return_type: the enclosing
             method's return type, or None. plain_ret: whether a single-value RETURN fills a
             plain value slot. declaring_target: the primitive a conversion operator declares
             it returns, or None. u: the TypeUniverse. multi_types: the declared return slots
             (`return_type`, then each `extra_returns` type), or () for a single return.
    Returns: a new tuple of the statements; `body` itself when it is None or empty.
    Mutates: the fallback census: `coerce.multi_slot` per non-discard slot of a decided
             destructure, else `coerce.unslotted` per slot, and `coerce.unslotted` per value
             of a multi-value RETURN whose slots do not line up.
    Fails:   leaves a value with no known slot unwrapped. A pipe return drops its STATUS
             slot before the values are lined up.
    Errors:  none of its own; an IrBuildError from _wrap_for_slot propagates.
    """
    if not body:
        return body
    out = []
    for s in body:
        if isinstance(s, ir.IrLet):
            w = _wrap_for_slot(s.init, s.type, u, declaring_target=declaring_target, pos="Let")
            if w is not s.init:
                s = dc.replace(s, init=w)
        elif isinstance(s, ir.IrAssign):
            tt = getattr(s, "target_type", None)
            if tt is not None:
                w = _wrap_for_slot(s.value, tt, u, declaring_target=declaring_target, pos="Assign")
                if w is not s.value:
                    s = dc.replace(s, value=w)
        elif isinstance(s, ir.IrIndexAssign):
            tt = getattr(s, "target_type", None)
            if tt is not None:
                w = _wrap_for_slot(
                    s.value, tt, u, declaring_target=declaring_target, pos="IndexAssign"
                )
                if w is not s.value:
                    s = dc.replace(s, value=w)
        elif isinstance(s, ir.IrReturn) and plain_ret and s.value is not None:
            w = _wrap_for_slot(
                s.value, return_type, u, declaring_target=declaring_target, pos="Return"
            )
            if w is not s.value:
                s = dc.replace(s, value=w)
        elif (
            isinstance(s, ir.IrLoop)
            and s.form is ir.LoopForm.FOR_RANGE
            and s.counter_type is not None
        ):
            # Each bound is compared against the counter, which is its slot: a
            # narrower `to` (`FOR i = 1 TO e`, e int32) is a widening the EvIR
            # states, as every other implicit widening is (for_range_bounds).
            bounds = {k: getattr(s, k) for k in ("from_expr", "to_expr", "step")}
            wrapped: dict[str, Any] = {
                k: (
                    _wrap_for_slot(
                        v, s.counter_type, u, declaring_target=declaring_target, pos="ForRange"
                    )
                    if v is not None
                    else None
                )
                for k, v in bounds.items()
            }
            if any(wrapped[k] is not bounds[k] for k in bounds):
                s = dc.replace(s, **wrapped)
        elif isinstance(s, ir.IrMultiAssign):
            # Each slot carries its DESTINATION type and the callee states each
            # SOURCE (`MethodId.returns`). Where they agree in every slot the
            # position is decided and there is nothing to state. A crossing, or
            # an unknown source, stays counted: no IR node states it yet.
            crosses = _multi_slot_crosses(s.rhs, s.slots)
            for _slot in s.slots:
                if _slot.is_discard:
                    continue
                if crosses is False:
                    _census.note_covered("coerce.multi_slot")
                else:
                    _census.note("coerce.unslotted")
        elif isinstance(s, ir.IrMultiReturn):
            # Position i of a multi-value RETURN is the method's declared return
            # i: `return_type`, then each `extra_returns` param — the same slot a
            # single-value RETURN gets from `return_type`.
            slots = multi_types
            if len(slots) == len(s.values) + 1 and slots and slots[-1].kind is TypeKind.STATUS:
                # A pipe return `(K key, V value | STATUS s)`: the success arm
                # RETURNs the value positions, never the STATUS alternative.
                slots = slots[:-1]
            if slots and len(slots) == len(s.values):
                vals = tuple(
                    _wrap_for_slot(v, t, u, declaring_target=declaring_target, pos="MultiReturn")
                    for v, t in zip(s.values, slots)
                )
                if any(w is not v for w, v in zip(vals, s.values)):
                    s = dc.replace(s, values=vals)
            else:
                for _ in s.values:
                    _census.note("coerce.unslotted")
        out.append(
            _rebuild_nested(
                s,
                lambda b, _r: _walk_body(
                    b, return_type, plain_ret, declaring_target, u, multi_types
                ),
            )
        )
    return tuple(out)


def _map_method(m, u, *, declaring_target=None):
    """Does:    wraps the scalar crossings in one method body.
    When:    coerce_stamp, for each class method, namespace method and conversion helper.
    Expects: m: an IrMethod. u: the TypeUniverse. declaring_target: handed to _walk_body; no
             caller passes it, so it is always None.
    Returns: a copy with the new body; `m` itself when it has no body.
    Mutates: the fallback census, through _walk_body.
    Fails:   never.
    Errors:  none of its own; an IrBuildError from _wrap_for_slot propagates.
    """
    body = getattr(m, "body", None)
    if body is None:
        return m
    extra = tuple(getattr(m, "extra_returns", ()) or ())
    multi = ((m.return_type,) + tuple(p.type for p in extra)) if extra else ()
    return dc.replace(
        m, body=_walk_body(body, m.return_type, _plain_value_return(m), declaring_target, u, multi)
    )


def _map_init(ii, u):
    """Does:    wraps the scalar crossings in one INIT body, with no return slot.
    When:    coerce_stamp, for each class's primary and extra INITs.
    Expects: ii: an IrInit. u: the TypeUniverse.
    Returns: a copy with the new body; `ii` itself when it has no body.
    Mutates: the fallback census, through _walk_body.
    Fails:   never.
    Errors:  none of its own; an IrBuildError from _wrap_for_slot propagates.
    """
    body = getattr(ii, "body", None)
    if body is None:
        return ii
    # An INIT never returns a value (a void RETURN has none), so plain_ret is
    # irrelevant — mirrors `normalize_value_derefs.normalize_value_derefs`'s
    # own `False` for init/cleanup bodies.
    return dc.replace(ii, body=_walk_body(body, None, False, None, u))


def _map_conversion_op(op, u):
    """Does:    wraps the scalar crossings in an `IrConversionOp` body, with the operator's own
             declared return type as `declaring_target`.
    When:    coerce_stamp, for each operator of each conversion host.
    Expects: op: an IrConversionOp. u: the TypeUniverse.
    Returns: a copy with the new body; `op` itself when it has no body. A single-value
             RETURN is a plain slot unless the operator has extra returns, returns a
             REFERENCE or returns a class-shaped type.
    Mutates: the fallback census, through _walk_body.
    Fails:   never.
    Errors:  none of its own; an IrBuildError from _wrap_for_slot propagates.

    `IrConversionOp` is ALREADY its own distinct node type (never `IrMethod`), so it
    is its own unambiguous "is this a conversion operator" mark — no extra field on
    `IrMethod` (such as an `is_conversion_operator` flag) is needed to ask the question.

    `declaring_target` is the operator's own declared return type. Inside a
    conversion operator, a crossing INTO the type the operator declares it
    RETURNS is admitted as `NARROW_BY_OPERATOR` — the operator IS the
    language's door for that narrowing, and its own preceding range check is
    the proof. It is the TARGET, not the declared pair: the
    source of the final write is usually an intermediate, never the FROM type.

    What this changes, measured: `PrimitiveConversions`'s eight
    `AS … RETURNS (binary | STATUS)` operators write `value = v` after their own
    `IF (v < 0) OR (v > UINT8_MAX)` guard. Left `coerce.unstated`, that write would
    be re-derived by the emitter's `_maybe_cast_octet` as
    `static_cast<binary>(ENVZN::ev_check_binary_<w>(v))` — a runtime range shim
    on a value the operator has ALREADY range-checked one line above. With the
    target threaded it stamps NARROW_BY_OPERATOR and lowers to
    `static_cast<binary>(v)`. Behaviour-identical (the guard has already
    returned FAILURE for every value the shim would have rejected), and it is
    what lets `_maybe_cast_octet` retire. It rests on the analyzer walking
    operator bodies and verifying these crossings: `expr_diagnostics`,
    `octet_diagnostics` and `callsite_conformance` all enumerate
    `_operator_scopes(c)`.
    """
    body = getattr(op, "body", None)
    if body is None:
        return op
    plain_ret = (
        not op.extra_returns
        and not (op.return_type is not None and op.return_type.kind is TypeKind.REFERENCE)
        and not sq.is_class_shaped(op.return_type)
    )
    extra = tuple(getattr(op, "extra_returns", ()) or ())
    multi = ((op.return_type,) + tuple(p.type for p in extra)) if extra else ()
    return dc.replace(
        op, body=_walk_body(body, op.return_type, plain_ret, _prim_name(op.return_type), u, multi)
    )


# ── the octet's C++ PROMOTION, stated ────────────────────────────────────────
def _wrap_octet_result(node, u):
    """Does:    wraps an octet-typed (`binary`) `IrBinary`/`IrUnary` in
             `IrCoerce(OCTET_RESULT)`.
    When:    coerce_stamp, in a `map_exprs` walk that runs LAST, after every slot wrap.
    Expects: node: an IR expression. u: the TypeUniverse, for the value-shape stamp.
    Returns: the IrCoerce, with `value_shape` stamped; `node` itself when it is not an
             IrBinary or IrUnary, or its type is not `binary`.
    Mutates: the fallback census: `coerce.stamped`, as covered.
    Fails:   never.
    Errors:  none of its own; an error from classify_value_shape propagates.

    This is the octet-result cast the emitter used to apply for itself at the
    operator's point of emission, moved upstream (the emitter's helper is
    deleted; the `kind` on this node is what decides now). `_wrap_for_slot`
    cannot see this crossing: source and destination PRIMITIVE NAMES are both
    `binary`, so its `src_name == dst_name` early return fires and nothing is
    stamped — yet the C++ built-in has promoted the result to `int` and it must
    be narrowed back. That is a MATERIALIZATION fact, which is why it is a kind
    rather than a slot wrap; see `CoerceKind.OCTET_RESULT`.

    UNCONDITIONAL on `node.type is binary`, deliberately — not gated on operand
    octet-ness — because that is exactly what the emitter-side helper did, and
    the cast is inert (an identity `static_cast`) on an already-`binary` C++
    result. Reproducing it one-for-one is what keeps golden byte-identical,
    INCLUDING the documented double cast on `_checked_arith`'s two-octet
    `+`/`-`/`*` branch (which wraps its own result in `static_cast<binary>`
    and then receives this outer one on top).

    RUN ORDER — this pass runs LAST, AFTER every slot wrap, and the ordering is
    load-bearing in the opposite direction from the rest of the module. Running
    it FIRST would put an `IrCoerce` between `_wrap_for_slot` and the
    `IrBinary` it reads the CROSSING SHAPE off: `int32 n = word BAND 0xFF` is
    admitted today by `shape.masked_by_literal_fitting_octet` (I.D.i(b.i)'s
    exempted mask shape, WIDEN-by-shape), and `_crossing_shape_of_ir` reads
    that off the `IrBinary`'s own `.op`/operands. Behind a wrapper it reads
    `op=None`, the admission is lost, the crossing becomes `coerce.unstated`,
    and the outer `static_cast<int32_t>` disappears from the emit. Running
    last, the slot wrap sees the raw operator node and this wrap lands INSIDE
    it — `static_cast<int32_t>(static_cast<binary>((word & 0xFF)))`, which is
    byte-for-byte what the two emitter helpers produced between them.
    """
    if not isinstance(node, (ir.IrBinary, ir.IrUnary)):
        return node
    t = getattr(node, "type", None)
    if _prim_name(t) != "binary":
        return node
    out = ir.IrCoerce(
        value=node,
        kind=coercion.CoerceKind.OCTET_RESULT,
        type=t,
        span=getattr(node, "span", None) or ir.Span(),
    )
    _census.note_covered("coerce.stamped")
    return dc.replace(out, value_shape=classify_value_shape(out, u))


# ── the code point's OFFSET, stated ──────────────────────────────────────────
def _wrap_char_offset(node, u):
    """Does:    wraps a char-typed OFFSET `IrBinary` in `IrCoerce(CHAR_OFFSET_ADD/SUB)`.
    When:    coerce_stamp, in a `map_exprs` walk that runs LAST, after the
             _wrap_octet_result walk.
    Expects: node: an IR expression. u: the TypeUniverse, for the value-shape stamp.
    Returns: the IrCoerce of the kind `coercion._char_offset_kind` names, with
             `value_shape` stamped.
    Mutates: the fallback census: `coerce.stamped`, as covered.
    Fails:   returns `node` itself when it is not an IrBinary, its type is not a char, or
             _char_offset_kind names no kind.
    Errors:  none of its own; an error from _char_offset_kind or classify_value_shape
             propagates.

    I.D.i(b.ii): `c + n` yields the CHAR operand's own type, so at the SLOT the
    crossing is an identity and `_wrap_for_slot`'s `src_name == dst_name` early
    return fires — nothing would ever be stamped, and the emitter would fall
    back to a plain C++ `+` with no range check at all. Same reason
    `_wrap_octet_result` exists: the fact the emitter must be told is a
    LOWERING fact, not a name crossing. So the wrap goes on the operator node
    itself, exactly as the octet's offset does, and the emitter reads the shim
    off `kind`.

    Runs LAST, beside `_wrap_octet_result`, for the same reason its docstring
    gives: a wrapper between `_wrap_for_slot` and the `IrBinary` would hide the
    crossing SHAPE that `_crossing_shape_of_ir` reads off the operator.
    """
    if not isinstance(node, ir.IrBinary):
        return node
    t = getattr(node, "type", None)
    tname = _prim_name(t)
    tprim = primitives.get(tname) if tname else None
    if tprim is None or tprim.kind != "char":
        return node
    kind = coercion._char_offset_kind(tprim, _crossing_shape_of_ir(node))
    if kind is None:
        return node
    out = ir.IrCoerce(value=node, kind=kind, type=t, span=getattr(node, "span", None) or ir.Span())
    _census.note_covered("coerce.stamped")
    return dc.replace(out, value_shape=classify_value_shape(out, u))


# ── the public entry point ────────────────────────────────────────────────────
def coerce_stamp(root: "IrModule", universe: "TypeUniverse", deps=()) -> "IrModule":
    """Does:    stamps every scalar crossing `build_ir` already constructed with the
             `CoerceKind` that admits it.
    When:    build_ir's driver, immediately AFTER `normalize_arg_ops` and before
             stamp_param_slots, so BEFORE `insert_module_drops` — see the module header for
             why the ordering is load-bearing.
    Expects: root: the module's IrModule. universe: the TypeUniverse. deps: the dependency
             IrModules, or None.
    Returns: a new root: the expr-level positions wrapped across the module; the
             statement-level positions in every class's INITs, methods and cleanup, every
             namespace's methods, and every conversion host's operators and helpers; then the
             octet-result and char-offset wraps.
    Mutates: the fallback census.
    Fails:   leaves a crossing it cannot name unwrapped.
    Errors:  none of its own; an IrBuildError from _wrap_for_slot (EV_COERCE_STRICT, or a
             coercion.py invariant break) propagates.

    Deps are NOT rewritten (they are already-lowered `.headers` signatures, never
    re-emitted), but ARE read for `_build_init_index` (and the method index) so a
    CREATE targeting a dep class still resolves.
    """
    init_idx = _build_init_index(root, deps)
    method_idx = sq.index_methods((root, *(deps or ())))
    root = map_exprs(root, lambda n: _wrap_expr_position(n, universe, init_idx, method_idx))
    new_classes = []
    for c in root.classes:
        new_classes.append(
            dc.replace(
                c,
                init=(_map_init(c.init, universe) if c.init is not None else None),
                extra_inits=tuple(_map_init(ii, universe) for ii in c.extra_inits),
                methods=tuple(_map_method(m, universe) for m in c.methods),
                cleanup=_walk_body(c.cleanup, None, False, None, universe),
            )
        )
    root = dc.replace(root, classes=tuple(new_classes))
    if root.namespaces:
        new_ns = tuple(
            dc.replace(ns, methods=tuple(_map_method(m, universe) for m in ns.methods))
            for ns in root.namespaces
        )
        root = dc.replace(root, namespaces=new_ns)
    if root.conversions:
        new_conv = tuple(
            dc.replace(
                cv,
                operators=tuple(_map_conversion_op(op, universe) for op in cv.operators),
                helpers=tuple(_map_method(m, universe) for m in cv.helpers),
            )
            for cv in root.conversions
        )
        root = dc.replace(root, conversions=new_conv)
    # LAST — see `_wrap_octet_result`'s docstring for why this cannot run
    # before the slot wraps.
    root = map_exprs(root, lambda n: _wrap_octet_result(n, universe))
    root = map_exprs(root, lambda n: _wrap_char_offset(n, universe))
    return root
