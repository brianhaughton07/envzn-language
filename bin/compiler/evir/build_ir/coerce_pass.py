# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/coerce_pass.py — Phase 4d.1 (Part B): stamp every
# scalar crossing the analyzer admitted with the CoerceKind that admitted it.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# `docs/specifications-drafted/literal-typing-authority-design.md`, "Phase 4d —
# the coercion is stated on the IR". Part A (`compiler/common/coercion.py`) already
# names WHICH clause of the default-deny conversion check admits a `src -> dst`
# scalar crossing; this pass is the SECOND caller that design promised — it
# reads the slot type off the IR itself at each gated position (`IrLet.type`,
# `IrAssign.target_type`, `IrIndexAssign.target_type`, the enclosing method's
# `return_type`, `IrCall.callee.params`, a resolved INIT's param types,
# `IrArrayLit.type.inner`) and wraps the value in `IrCoerce` when both the slot
# and the value's own `.type` are scalar primitives with different names.
#
# WHY A SEPARATE PASS, NOT A LINE IN `lower_expr`. The risk-3 audit (design doc
# §Phase 4d, "the measurements") found that inserting the wrapper at the
# `builder.py` stamp point blinds four deref edges in `normalize_value_derefs.py`
# to the mirror-accessor `IrIndex` they pattern-match for. So this pass runs
# from `driver.py` immediately AFTER `normalize_arg_ops` and BEFORE
# `insert_module_drops` — after every other #48 shape-transition pass has
# already run its own pattern matches against the UN-wrapped tree.
#
# THE 4d.1 INVARIANT: byte-identical emit. `coerce_stamp` never REJECTS a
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
# census counts `run_literal_fallback_census.sh` (Phase 5) will ratchet;
# never armed in an ordinary build.
_DEBUG = bool(_os.environ.get("EV_COERCE_DEBUG"))


# ── shape-reading helpers — the IR-side twin of expr_diagnostics's AST-side
#    `_crossing_shape_of` / `_fold_const` / `_value_upper_bound_bits` /
#    `_is_bit_literal`. Mirrors those functions clause for clause, reading an
#    `IrExpr`'s own `.type`/`.op`/operand fields instead of `expr_types`. ─────
def _prim_name(t: "ResolvedType | None") -> str | None:
    """The canonical primitive name of a bare scalar `ResolvedType`, or None
    when `t` is not a gated position — absent, a structural wrapper
    (array/N-D/optional/reference/pipe/multi), a non-PRIMITIVE kind
    (class/interface/struct/enum/group/status/lambda/…), or unresolved. IR
    primitive names are ALREADY canonical (`resolved_type.py`'s `prim()`
    contract — build_ir canonicalizes before minting), unlike the AST side,
    which calls `primitives.canonical(...)` because a TypeRef spelling may be
    an alias."""
    if t is None or t.kind is not TypeKind.PRIMITIVE or t.is_wrapper or t.decl is None:
        return None
    return t.decl.name


def _fold_const_ir(expr):
    """Fold a compile-time-constant numeric IR expression to its Python value,
    or None when not foldable. Mirrors `expr_diagnostics._fold_const` minus the
    postfix-factorial arm (no IR op spells `!post` — `IrUnary`/`IrBinary`'s op
    vocabulary at this altitude has nothing to peel there; omitting it is
    conservative; see the module docstring's "the 4d.1 invariant" — an
    under-fold can only ever leave a value UNSTAMPED, never wrongly cast)."""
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
    """Mirrors `expr_diagnostics._value_upper_bound_bits`: the provable upper
    bound on `expr`'s significant bits from a constant mask/modulo/right-shift,
    or None."""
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
    return isinstance(node, ir.IR_INTEGER_LITERALS)


def _crossing_shape_of_ir(value: "ir.IrExpr") -> coercion.CrossingShape:
    """Build the `coercion.CrossingShape` for one VALUE expression read off the
    IR — the build_ir-side twin of `analyze/expr_diagnostics._crossing_shape_of`
    Part A already built for the analyzer. Mirrors it clause for clause; see
    that function for the derivation this reproduces."""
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
    """Wrap `value` in an `IrCoerce` targeting `slot_type` iff both are scalar
    primitives with different names and `coercion.coercion_kind` can name which
    clause admits the crossing. Every other case — no slot type, identical
    names, a non-primitive/wrapper on either side, or a crossing
    `coercion_kind` refuses to answer on the IR's narrower shape — returns
    `value` UNCHANGED: the old, already-green lowering runs untouched, which is
    what makes 4d.1 byte-identical by construction rather than by inspection."""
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
        # enum names no primitive) — Phase 4d.2's `ENUM_TO_INT` needs this
        # source admitted anyway, so ask the ENUM question directly rather
        # than widening `_prim_name` itself (which every OTHER caller in this
        # module still wants to answer "not a primitive" for).
        src_is_enum = True
        src_name = src_type.decl.name
    dst_name = _prim_name(slot_type)
    if src_name is None or dst_name is None or src_name == dst_name:
        return value
    # AN `opaque` SLOT IS TYPE-ERASED, NOT A SCALAR DESTINATION (2026-09-23). It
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
        # program error (the translate request bitwise_literal_adoption).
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
        class _Sig:
            __slots__ = ("params",)

            def __init__(self, fields):
                self.params = tuple(fields)

        return super().__new__(cls, (_Sig(st.fields),))


def _build_init_index(root: "IrModule", deps) -> dict:
    """`{TypeId: (IrInit, ...)}` over root + deps — the build_ir-side stand-in
    for the emitter's `_class_inits` (decl_init.py), which build_ir has no
    equivalent of. Every declared INIT (the primary + `extra_inits`), so a
    CREATE's arity can be matched against candidates the same shape as
    `_init_params` resolves against, at least for the common single-candidate
    case (see `_resolve_create_params`)."""
    idx: dict = {}
    # A CREATE's TypeId may carry no module (`TypeId('FirstUnitInfo', None, None)`)
    # while the declaration's does, so an exact-id lookup misses. A NAME-keyed
    # side map closes that, and only for names that are UNIQUE across the build —
    # an ambiguous name resolves to nothing, because a WRONG slot type here would
    # wrap with the wrong coercion (the module docstring's own caution).
    by_name: dict = {}
    _dupe: set = set()
    for mod in (root, *(deps or ())):
        # STRUCTS TOO (2026-09-17). A STRUCT has no INIT — construction is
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
    """The resolved INIT's declared param types for `node`, or None when it
    cannot be resolved on the IR alone (no indexed class, no arity match, or —
    unlike the emitter's `_init_params`, which additionally ranks by ARG TYPE
    when several same-arity overloads exist — more than one same-arity
    candidate here). The multi-overload case is deliberately left unresolved
    rather than reimplementing `_param_viable`/`_param_key_matches`'s ranking a
    second time on the IR: an unresolved position is safe (see `_wrap_for_slot`
    — no slot type means no wrap), where a WRONG resolution would not be."""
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

        # SAME-ARITY OVERLOADS resolve when exactly ONE is viable by argument
        # type (2026-09-23): a position matches when the types are the same
        # (`shape_queries._same_type`, the matcher `normalize_arg_ops` already
        # uses) or when both are bare scalars — a scalar crossing is this pass's
        # own business, decided per slot below. `DynamicString(int64)` beside
        # `DynamicString(REFERENCE String)` is the common shape. Two or more
        # viable candidates still resolve to nothing, as before: the ranking
        # that separates them is the analyzer's, not something to re-derive.
        def _viable(init):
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
    """The slot of an ARRAY `CREATE(x)` (`binary[] out := CREATE(n)`), or None.

    Such a node's `cls` is the ELEMENT type, so there is no INIT to look up — the
    array constructor is the language's, not a class's. Its one argument is
    either a CAPACITY, whose slot is `int64` (the 1-D array surface is 64-bit,
    I.J.i), or an array to COPY, whose slot is the array type itself. Anything
    else is not this shape and resolves as before."""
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
    """True when the callee's LAST declared parameter is variadic (`opaque... args`).

    Arguments past the declared count then all take that parameter as their slot —
    the rule `normalize_arg_ops` already applies when it stamps them. `MethodId`
    carries parameter TYPES only, so the flag is read off the declaring IrParam."""
    params = sq.resolve_params(callee, method_idx) if method_idx is not None else None
    if not params:
        return False
    return bool(getattr(params[-1], "variadic", False))


def _ops_after_wrap(ops, old_args, new_args):
    """The argument ops once some arguments are wrapped in an IrCoerce. A `MOVE`
    names the variable it moves (`std::move(d)`, `normalize_arg_ops`); a coerced
    argument is no longer that variable but a fresh value converted from it, so its
    op becomes `MOVE_EXPR`, the move of the expression. Without it `fs->append(d)`
    with a float32 `d` into a float64[] failed in the backend (E9039), naming a
    variable that was no longer the argument (2026-11-06)."""
    if not ops:
        return ops
    out = list(ops)
    for i, (a, w) in enumerate(zip(old_args, new_args)):
        if w is not a and i < len(out) and out[i] == "MOVE":
            out[i] = "MOVE_EXPR"
    return tuple(out)


def _wrap_expr_position(node, u, init_idx: dict, method_idx=None):
    """The three expr-level gated positions, dispatched by node kind — a
    single `map_exprs` bottom-up walk reaches every one of these anywhere in
    the tree (call/CREATE args, array-literal elements), mirroring
    `normalize_shapes.py`'s `fn` shape."""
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
    """Whether a destructure `a, b := f()` crosses a scalar width in any slot.

    Each slot already carries its DESTINATION type; the source of position i is
    the callee's declared return i (`MethodId.returns`, multi-returns included).
    False: every non-discard slot receives exactly its own type, so the position
    is fully decided and nothing needs stating. True: some slot receives a
    different scalar, a crossing this pass has no node to state (the value is a
    tuple element, not an expression). None: the sources are not known."""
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
    body = getattr(m, "body", None)
    if body is None:
        return m
    extra = tuple(getattr(m, "extra_returns", ()) or ())
    multi = ((m.return_type,) + tuple(p.type for p in extra)) if extra else ()
    return dc.replace(
        m, body=_walk_body(body, m.return_type, _plain_value_return(m), declaring_target, u, multi)
    )


def _map_init(ii, u):
    body = getattr(ii, "body", None)
    if body is None:
        return ii
    # An INIT never returns a value (a void RETURN has none), so plain_ret is
    # irrelevant — mirrors `normalize_value_derefs.normalize_value_derefs`'s
    # own `False` for init/cleanup bodies.
    return dc.replace(ii, body=_walk_body(body, None, False, None, u))


def _map_conversion_op(op, u):
    """An `IrConversionOp` body. `IrConversionOp` is ALREADY its own distinct
    node type (never `IrMethod`), so it is its own unambiguous "is this a
    conversion operator" mark — no extra field on `IrMethod` is needed to ask
    the question (a deviation from the design doc's suggested
    `is_conversion_operator` flag; see the report).

    `declaring_target` is the operator's own declared return type (Phase 4d.3,
    the one-line change 4d.1's version of this docstring deferred). Inside a
    conversion operator, a crossing INTO the type the operator declares it
    RETURNS is admitted as `NARROW_BY_OPERATOR` — the operator IS the
    language's door for that narrowing, and its own preceding range check is
    the proof (Brian, 2026-09-09). It is the TARGET, not the declared pair: the
    source of the final write is usually an intermediate, never the FROM type.

    What this changes, measured: `PrimitiveConversions`'s eight
    `AS … RETURNS (binary | STATUS)` operators write `value = v` after their own
    `IF (v < 0) OR (v > UINT8_MAX)` guard. Until now that write was
    `coerce.unstated`, and the emitter's `_maybe_cast_octet` re-derived it as
    `static_cast<binary>(ENVZN::ev_check_binary_<w>(v))` — a runtime range shim
    on a value the operator had ALREADY range-checked one line above. With the
    target threaded it stamps NARROW_BY_OPERATOR and lowers to
    `static_cast<binary>(v)`. Behaviour-identical (the guard has already
    returned FAILURE for every value the shim would have rejected), and it is
    what lets `_maybe_cast_octet` retire. The precondition the 4d.1 docstring
    said had to hold first — that the analyzer walk operator bodies and verify
    these crossings — is Step 4, and it holds now: `expr_diagnostics`,
    `octet_diagnostics` and `callsite_conformance` all enumerate
    `_operator_scopes(c)`."""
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
    """Wrap an octet-typed `IrBinary`/`IrUnary` in `IrCoerce(OCTET_RESULT)`.

    This is the octet-result cast the emitter used to apply for itself at the
    operator's point of emission, moved upstream (the emitter's helper is
    deleted; the `kind` on this node is what decides now). `_wrap_for_slot` cannot see this crossing: source and destination
    PRIMITIVE NAMES are both `binary`, so its `src_name == dst_name` early
    return fires and nothing is stamped — yet the C++ built-in has promoted the
    result to `int` and it must be narrowed back. That is a MATERIALIZATION
    fact, which is why it is a kind rather than a slot wrap; see
    `CoerceKind.OCTET_RESULT`.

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
    byte-for-byte what the two emitter helpers produced between them."""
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
    """Wrap a char-typed OFFSET `IrBinary` in `IrCoerce(CHAR_OFFSET_ADD/SUB)`.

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
    crossing SHAPE that `_crossing_shape_of_ir` reads off the operator."""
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
    """Stamp every scalar crossing `build_ir` already constructed with the
    `CoerceKind` that admits it (Phase 4d.1, Part B). Runs from `driver.py`
    immediately AFTER `normalize_arg_ops` and BEFORE `insert_module_drops` —
    see the module docstring for why the ordering is load-bearing. Deps are
    NOT rewritten (they are already-lowered `.headers` signatures, never
    re-emitted), but ARE read for `_build_init_index` so a CREATE targeting a
    dep class still resolves."""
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
