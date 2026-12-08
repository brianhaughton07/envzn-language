# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/normalize_value_derefs.py — inserts the BORROW→VALUE
# deref transition at value-consuming edges of a raw-pointer reference.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A post-lowering NORMALIZATION pass (sibling of normalize_reference_sources.py)
# that inserts the BORROW→VALUE deref transition (`IrDeref`, `(*x)`) at every
# VALUE-consuming edge of a raw-pointer reference — so the emitter stops DECIDING
# the deref (`_emit_ref_value` / `_emit_value_operand`) and just lowers what it is
# handed.
#
# A raw-pointer reference is one of the deref TRIPLE (the emitter's former
# `_ref_derefs_to_value` ∪ ref-call ∪ mirror):
#   • a `=@` reference LOCAL  — IrVarRef, BORROW, LOCAL       (raw `const T*`)
#   • a REFERENCE-returning call — IrCall.returns_reference    (raw `const T*`)
#   • a user mirror accessor  — `vec[i]` whose op[] RETURNS MUTABLE REFERENCE T
# In a VALUE context each derefs to its value; in a reference-SOURCE / borrow-arg
# context it stays a pointer (owned by normalize_reference_sources / _shapes).
#
# The value-consuming edges covered — exactly the former call sites of the two
# retired emitter adapters (`_emit_ref_value`, deleted; `_emit_value_operand`,
# collapsed to its value-array proxy-decay residue):
#   • array-literal elements            (expr_literal.py)
#   • a PLAIN-value RETURN               (stmt_return.py — not ref/class-shaped/multi)
#   • an IF / loop / MATCH condition     (stmt_control.py `_emit_cond` sites)
#   • the operands of a value-shaped     (expr_operator.py `_binary_infix` +
#     BINARY / any UNARY                  checked-arith; bitwise/function-form excluded)
# The binary/unary operand derefs moved here out of normalize_shapes (which now
# owns only the borrow-ARGUMENT transitions).
#
# Byte-identical: `_deref` no-ops on every non-triple node, and each IrDeref emits
# the SAME `(*x)` the emitter's deref branch produced.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses as dc
from typing import TYPE_CHECKING

from compiler.evir import nodes as ir
from compiler.evir import shape_queries as sq
from compiler.common.resolved_type import ValueShape, TypeKind
from compiler.evir.value_shape import param_value_shape
from compiler.evir.ir_walker import map_exprs
from .drop_insertion import _rebuild_nested

if TYPE_CHECKING:
    from ..module import IrModule
    from compiler.common.type_universe import TypeUniverse


def _is_ref_local_borrow(e) -> bool:
    """A `=@` reference LOCAL — a raw `const T*` that derefs to its value in a
    value context (the emitter's `_ref_derefs_to_value`)."""
    if not (isinstance(e, ir.IrVarRef) and e.value_shape is ValueShape.BORROW):
        return False
    if e.binding is ir.Binding.LOCAL:
        return True
    # A `REFERENCE T[]` PARAMETER is the same raw `const EvArray*` (param-modes
    # Phase 1): `.argv = argv` copies the array it points at. Arrays only — a
    # class borrow is never consumed as a value (`=` on a class is rejected).
    t = e.type
    return (
        e.binding is ir.Binding.PARAM
        and t is not None
        and t.kind is TypeKind.REFERENCE
        and t.inner.kind
        in (
            TypeKind.ARRAY,
            TypeKind.FIXED_ARRAY,
            TypeKind.SSO_ARRAY,
            TypeKind.NDARRAY,
            TypeKind.FIXED_NDARRAY,
        )
    )


def _is_ref_pipe_read(e) -> bool:
    """A `$=` pipe-slot read whose SLOT TYPE is a reference — a raw pointer.

    The fourth member of what used to be the deref "triple". A pipe producer can
    return a reference slot (`lookup` RETURNS `(MUTABLE REFERENCE V | STATUS)`), so
    `$=` emits `_EvGet<0>(__pipe_N)` of type `V*`. It is neither an `IrVarRef`
    BORROW local nor an `IrCall` with `returns_reference` — the read is a separate
    node reading a temp the pipe already bound — so the original triple did not
    recognize it and nothing derefed it in a value context."""
    return (
        isinstance(e, ir.IrPipeRead)
        and e.slot_kind is ir.PipeSlotKind.SLOT
        and e.type is not None
        and e.type.kind is TypeKind.REFERENCE
    )


def _derefs_to_value(e, u) -> bool:
    """A raw-pointer reference consumed as a value."""
    return (
        _is_ref_local_borrow(e)
        or (isinstance(e, ir.IrCall) and getattr(e, "returns_reference", False))
        or _is_ref_pipe_read(e)
        or sq.is_mirror_ref_index(e, u)
    )


def _deref(e, u):
    """Wrap `e` in the BORROW→VALUE transition iff it is a raw-pointer reference;
    a no-op (returns `e` by identity) on every other node, so a body with no
    reference locals stays `is`-equal → golden byte-identical."""
    if not _derefs_to_value(e, u):
        return e
    # The VALUE a reference points at: the referent of a REFERENCE type, or the
    # type itself where the node already carries the value type (a call that
    # returns a reference records its value type plus `returns_reference`).
    # Left untyped, the deref hid an integer operand from the emitter, which
    # then dropped the overflow check on arithmetic over it (envzn-internals #377).
    reference_type = e.type
    value_type = (
        reference_type.inner
        if reference_type is not None and reference_type.kind is TypeKind.REFERENCE
        else reference_type
    )
    return ir.IrDeref(inner=e, type=value_type, span=e.span)


# A binary whose operands are VALUE-consuming (route through the emitter's former
# `_emit_value_operand` — `_binary_infix`'s final infix path + the checked-arith
# helper). Bitwise (`_BIT_BINARY`) emit operands bare, and the function-form ops
# (`# ^ ?? ~/ *ROTATE B*QUALS` / set-ops / power) lower their own way — all excluded.
_VALUE_OPS = frozenset(
    {"+", "-", "*", "/", "%", "==", "!=", "<", ">", "<=", ">=", "AND", "OR", "XOR"}
)
# The subset for which a CLASS operand routes to an operator-method / raises (the
# emitter's `_binary_infix` class-operand guard) — so its operands never
# reach the value-operand path. The others (`< > <= >= AND OR`) have no such guard.
_CLASS_GUARDED_OPS = frozenset({"+", "-", "*", "/", "%", "==", "!="})


def _param_wants_value(p, u) -> bool:
    """Does callee param `p` receive a BARE VALUE (so a raw-pointer reference
    argument must deref), as opposed to a pointer/handle?

    DELEGATES to `param_value_shape` — documented as "the SINGLE definition of
    what shape is a param" — rather than re-deriving it from type kinds here. A
    mirrored copy is how this predicate and `lower_param` would drift apart, and
    the deref decision has to agree with the slot the emitter actually generates.

      • VALUE      — a primitive: takes the value          → deref a pointer
      • VALUE_REF  — value-class / struct via `const X&`   → deref a pointer
      • BORROW     — `const T*` / `T*` under the unified ABI → keep the pointer
      • OWNING     — an owning handle (owning/MODIFY/handle-const-ref) → keep it

    NOTE this is a SHAPE question, deliberately NOT the blittability verdict.
    `DynamicString` is exactly where the two diverge: it is a VALUE CLASS, so a
    param takes it BY VALUE and a pointer argument must deref (VALUE_REF), yet it
    is NOT copyable (its SSO backing self-references). Keying the deref on
    copyability would skip it and pass a pointer into a value slot — the same
    conflation of value-semantics with memcpy-safety that E1134 exists to keep
    apart. Blittability answers "may these bytes be copied/moved"; this answers
    "is the slot a value or a pointer".

    An UNRESOLVED param (`None`) keeps today's behaviour: no deref inserted here,
    leaving the emitter's own handling in place."""
    if p is None:
        return False
    if getattr(p, "owns", False):
        # An owning slot CONSUMES its argument (`T&&` for a value class), so it is
        # never a deref edge — the call site hands ownership over with
        # `std::move(x)`. VALUE_CLASS reports VALUE_REF for both `T&` and `T&&`,
        # which made this predicate true for an owning slot and emitted
        # `insertAt(i, (*node))` against a `CollisionNode&&` slot. Keyed on the
        # binding rather than widening the shape taxonomy: a value class has no
        # owning handle, so calling that slot OWNING would be a category error.
        return False
    # A `REFERENCE <TYPE_PARAM>` slot is NOT a deref edge, whatever it is
    # stamped (2026-09-16). `param_value_shape` deliberately reports VALUE_REF
    # for it — its own comment explains why: the concrete form is not decided
    # until instantiation, and VALUE_REF is the permissive stamp that accepts
    # every producer shape. But permissive-for-the-verifier is not the same
    # question as "does this slot take a bare value", and answering the second
    # from the first derefs a pointer into a slot that wanted the pointer:
    # `_ev_borrow_t<K>` is `const T*` when K binds a VALUE CLASS, so
    # `other->contains(k)` on a `Dictionary[BinaryWord, …]` emitted
    # `contains((*k))` against a `const BinaryWord*` parameter.
    #
    # Unresolved shape → no deref, which is exactly what this predicate already
    # does for an unresolved PARAM: leave it to the emitter, which knows the
    # instantiation. Latent until a consumer called an interface method whose
    # K bound a value class — nothing did before the dictionaries went HIDDEN.
    _pt = getattr(p, "type", None)
    if (
        _pt is not None
        and _pt.kind is TypeKind.REFERENCE
        and getattr(_pt, "inner", None) is not None
        and _pt.inner.kind is TypeKind.TYPE_PARAM
    ):
        return False
    return param_value_shape(p, u) in (ValueShape.VALUE, ValueShape.VALUE_REF)


def _referent_is_class(v) -> bool:
    """Is this operand's (referent) type a heap class or interface?

    A borrowed CLASS stays a POINTER at every consumer under the unified borrow
    ABI — that is the point of the ABI — so it must never be derefed at a value
    edge. Only a borrowed NON-class (primitive / enum / struct / value-class)
    derefs. Both consumers that pushed back confirm the rule:

      • a CONVERSIONS host takes `const String*` for a class source
        (`_cv_into__String__ByteBuffer(const String* s)`) but a primitive BY
        VALUE — derefing the class form broke `Process.ev:74`;
      • the variadic-`opaque` formatter has a DEDICATED branch for exactly this
        shape (`_opq_pack_one`, EV_opaque.hpp:130 — "a raw class-pointer BORROW
        … a variadic-`opaque` call (format) receives such a borrow"), so
        derefing a borrowed String sent a bare `String` into `_opq_detail::clone`
        and hit the branch that wrongly assumes `.clone()` returns T by value."""
    t = getattr(v, "type", None)
    if t is None:
        return False
    inner = t.inner if t.kind is TypeKind.REFERENCE and t.args else t
    return inner.head.kind in (TypeKind.CLASS, TypeKind.INTERFACE)


def _deref_call_args(node, u, idx):
    """The CALL-ARGUMENT value edge — the one this pass was missing.

    `IF d->lookup(20) THEN { r->expectInt64("…", $=, 200) }`: `lookup` returns
    `MUTABLE REFERENCE V`, so `$=` is an `int64_t*` while `expectInt64` takes an
    `int64_t`. Nothing derefed it, and clang rejected the call. The dev should not
    have to write a `MUTABLE REFERENCE int64 v =@ $=` rebinding dance to spell
    something the compiler already knows both halves of — the producer shape is on
    the node and the consumer shape is on the callee's param.

    Deciding it HERE (rather than by an emitter default) is also what fixes the
    opposite error. `_emit_call_arg` derefs a `=@` local BY DEFAULT, which is
    wrong whenever the target param is a borrow — the shape the unified pointer
    ABI made the common case, not the rare one."""
    params = sq.resolve_params(node.callee, idx)
    if params is None or not node.args:
        return node
    new = []
    changed = False
    for i, a in enumerate(node.args):
        if i < len(params):
            p = params[i]
        elif params and getattr(params[-1], "variadic", False):
            p = params[-1]
        else:
            p = None
        # A borrowed CLASS stays a pointer (see _referent_is_class); only a
        # borrowed non-class derefs into a value slot.
        na = _deref(a, u) if (_param_wants_value(p, u) and not _referent_is_class(a)) else a
        changed = changed or na is not a
        new.append(na)
    return dc.replace(node, args=tuple(new)) if changed else node


# ── Family A: expr-level value positions (reachable anywhere via map_exprs) ────
def _expr_deref(node, u, idx=None):
    """The value-consuming expression edges — array-literal elements and the
    operands of a value-shaped binary / any unary — deref a
    raw-pointer reference (the emitter's former `_emit_value_operand` deref triple)."""
    if isinstance(node, ir.IrArrayLit) and node.elements:
        new = tuple(_deref(el, u) for el in node.elements)
        if any(a is not b for a, b in zip(new, node.elements)):
            return dc.replace(node, elements=new)
    elif isinstance(node, ir.IrBinary):
        if node.op in _VALUE_OPS and not (
            node.op in _CLASS_GUARDED_OPS and sq.has_class_operand(node)
        ):
            ch = {}
            lo, ro = _deref(node.left, u), _deref(node.right, u)
            if lo is not node.left:
                ch["left"] = lo
            if ro is not node.right:
                ch["right"] = ro
            if ch:
                return dc.replace(node, **ch)
    elif isinstance(node, ir.IrUnary):
        o = _deref(node.operand, u)
        if o is not node.operand:
            return dc.replace(node, operand=o)
    elif isinstance(node, ir.IrConvert):
        # An AS / INTO operand is a VALUE edge: the resolved conversion is a free
        # function taking the source type BY VALUE (`_cv_into__int64__String(v)`),
        # so a borrowed operand must deref. `("…$2")->format(brv INTO String)` with
        # `REFERENCE int64 brv =@ …` emitted `_cv_into__int64__String(brv)` —
        # passing `const int64_t*` into an `int64_t` slot. The call-argument edge
        # cannot catch this: the argument IS the conversion, and the borrow sits
        # one level down inside it.
        # ONLY for a non-class referent. A CONVERSIONS host for a class source
        # takes a BORROW (`const String*`) under the unified ABI, so derefing
        # there hands it a value and breaks the call — `Process.ev:74` regressed
        # exactly that way when this arm derefed unconditionally. A primitive /
        # enum / struct / value-class source is taken by value and must deref.
        if not _referent_is_class(node.value):
            v = _deref(node.value, u)
            if v is not node.value:
                return dc.replace(node, value=v)
    elif isinstance(node, ir.IrCall) and idx is not None:
        return _deref_call_args(node, u, idx)
    return node


# ── Family B: statement-level value positions (need scope / method context) ────
def _walk_body(body, plain_ret: bool, u):
    if not body:
        return body
    out = []
    for s in body:
        if isinstance(s, ir.IrReturn) and plain_ret and s.value is not None:
            s = dc.replace(s, value=_deref(s.value, u))
        elif (
            isinstance(s, ir.IrAssign)
            and s.kind is ir.AssignKind.VALUE
            and isinstance(s.value, ir.IrVarRef)
            and s.value.binding is ir.Binding.PARAM
            and _is_ref_local_borrow(s.value)
        ):
            # `.argv = argv` from a `REFERENCE String[]` param copies the array it
            # points at (epm Main, param-modes Phase 1). PARAM only: a `=@` LOCAL
            # read on the right of `=` is dereferenced by the emitter already.
            s = dc.replace(s, value=_deref(s.value, u))
        elif (
            isinstance(s, ir.IrLet)
            and s.kind is ir.AssignKind.VALUE
            and s.init is not None
            and sq.is_mirror_ref_index(s.init, u)
        ):
            # `int32 g = col[1]` where Column's `operator [](i) RETURNS MUTABLE
            # REFERENCE T`: the accessor yields a raw `T*`, and a VALUE local takes
            # the element it points at. Without this the pointer was copied into
            # the primitive local, which clang rejects.
            s = dc.replace(s, init=_deref(s.init, u))
        elif (
            isinstance(s, ir.IrAssign)
            and s.kind is ir.AssignKind.VALUE
            and sq.is_mirror_ref_index(s.value, u)
        ):
            s = dc.replace(s, value=_deref(s.value, u))
        elif isinstance(s, ir.IrIf):
            s = dc.replace(
                s, clauses=tuple(dc.replace(cl, cond=_deref(cl.cond, u)) for cl in s.clauses)
            )
        elif isinstance(s, ir.IrLoop) and s.cond is not None:
            s = dc.replace(s, cond=_deref(s.cond, u))
        elif isinstance(s, ir.IrMatch):
            s = _deref_match_conds(s, u)
        out.append(_rebuild_nested(s, lambda b, _r: _walk_body(b, plain_ret, u)))
    return tuple(out)


def _deref_match_conds(s, u):
    """A MATCH arm condition routes through `_emit_cond` (stmt_control.py:217/259):
    `arm.cond` when set (implicit-subject WHEN), else — for the subject-less
    CONDITION form — `arm.pattern`. VALUE-form patterns stay untouched (they emit
    via `subj == emit_expr(pattern)`, not the deref path)."""
    new_arms = []
    changed = False
    for a in s.arms:
        if a.cond is not None:
            na = dc.replace(a, cond=_deref(a.cond, u))
        elif s.subject_kind is ir.MatchSubject.CONDITION and a.pattern is not None:
            na = dc.replace(a, pattern=_deref(a.pattern, u))
        else:
            na = a
        changed = changed or na is not a
        new_arms.append(na)
    return dc.replace(s, arms=tuple(new_arms)) if changed else s


def _plain_value_return(m) -> bool:
    """True iff the method's RETURN lands on stmt_return.py's plain-value path —
    NOT multi/pipe (extra_returns), NOT a REFERENCE return, NOT class-shaped. The
    emitter's `_cur_slots is None and not _cur_ret_reference and not
    _cur_ret_class_shaped` gate, read off the method decl."""
    if getattr(m, "extra_returns", None):
        return False
    rt = getattr(m, "return_type", None)
    if rt is not None and rt.kind is TypeKind.REFERENCE:
        return False
    if getattr(m, "ref_return_positions", None) and m.ref_return_positions[0]:
        return False
    return not sq.is_class_shaped(rt)


def _map_method(m, u):
    body = getattr(m, "body", None)
    if body is None:
        return m
    return dc.replace(m, body=_walk_body(body, _plain_value_return(m), u))


def normalize_value_derefs(root: "IrModule", u: "TypeUniverse", deps=()) -> "IrModule":
    """Insert the BORROW→VALUE deref at every value-consuming edge (array
    elements, plain-value return, conditions, binary/unary
    operands, and CALL ARGUMENTS). INIT / cleanup bodies never return a value
    (plain_ret irrelevant — a void RETURN has no value), but their conditions are
    still normalized.

    `deps` is needed for the call-argument edge: the callee is very often a DEP
    method (`r->expectInt64(…)` on evTest), and without the deps indexed its params
    do not resolve, so the edge would silently skip exactly the calls that need
    it."""
    idx = sq.index_methods((root, *(deps or ())))
    # Family A — expr positions, everywhere.
    root = map_exprs(root, lambda n: _expr_deref(n, u, idx))
    # Family B — statement positions, per method/init/cleanup body.
    new_classes = []
    for c in root.classes:
        new_classes.append(
            dc.replace(
                c,
                init=(
                    dc.replace(c.init, body=_walk_body(c.init.body, False, u))
                    if c.init is not None
                    else None
                ),
                extra_inits=tuple(
                    dc.replace(ii, body=_walk_body(ii.body, False, u)) for ii in c.extra_inits
                ),
                methods=tuple(_map_method(m, u) for m in c.methods),
                cleanup=_walk_body(c.cleanup, False, u),
            )
        )
    if getattr(root, "namespaces", None):
        new_ns = tuple(
            dc.replace(ns, methods=tuple(_map_method(m, u) for m in ns.methods))
            for ns in root.namespaces
        )
        return dc.replace(root, classes=tuple(new_classes), namespaces=new_ns)
    return dc.replace(root, classes=tuple(new_classes))
