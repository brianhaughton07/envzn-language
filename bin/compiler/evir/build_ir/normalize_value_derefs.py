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
    """Does:    tests whether `e` is a `=@` reference LOCAL, a raw `const T*` that derefs to its
             value in a value context (the emitter's `_ref_derefs_to_value`), or a `REFERENCE
             T[]` parameter, which is the same raw pointer.
    When:    _derefs_to_value, on every value edge; _walk_body, at a VALUE assignment from a
             parameter.
    Expects: e: an IR expression.
    Returns: True for a BORROW IrVarRef bound LOCAL, and for a BORROW IrVarRef bound PARAM whose
             type is a REFERENCE to an ARRAY, FIXED_ARRAY, SSO_ARRAY, NDARRAY or FIXED_NDARRAY;
             False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A `REFERENCE T[]` PARAMETER is the same raw `const EvArray*`: `.argv = argv`
    copies the array it points at. Arrays only — a
    class borrow is never consumed as a value (`=` on a class is rejected).
    """
    if not (isinstance(e, ir.IrVarRef) and e.value_shape is ValueShape.BORROW):
        return False
    if e.binding is ir.Binding.LOCAL:
        return True
    # A `REFERENCE T[]` PARAMETER is the same raw `const EvArray*`: `.argv = argv`
    # copies the array it points at. Arrays only — a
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


def _is_scalar_ref_local(e) -> bool:
    """Does:    tests whether `e` is a `=@` reference LOCAL to a scalar: a primitive or an enum.
    When:    _walk_body, at a VALUE IrAssign or IrLet.
    Expects: e: an IR expression.
    Returns: True for a BORROW IrVarRef bound LOCAL whose type is a REFERENCE to a PRIMITIVE or
             an ENUM; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Scalars only, because a scalar is what the coercion contract widens: an `int32` read
    through a reference into an `int64` slot. An array or value class read through a
    reference keeps the copy the emitter already lowers for it.
    """
    if not (
        isinstance(e, ir.IrVarRef)
        and e.binding is ir.Binding.LOCAL
        and e.value_shape is ValueShape.BORROW
    ):
        return False
    t = e.type
    return (
        t is not None
        and t.kind is TypeKind.REFERENCE
        and bool(t.args)
        and not t.inner.is_wrapper
        and t.inner.kind in (TypeKind.PRIMITIVE, TypeKind.ENUM)
    )


def _is_ref_pipe_read(e) -> bool:
    """Does:    tests whether `e` is a `$=` pipe-slot read whose SLOT TYPE is a reference, a raw
             pointer.
    When:    _derefs_to_value.
    Expects: e: an IR expression.
    Returns: True for an IrPipeRead of a SLOT whose type is a REFERENCE; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The fourth member of what used to be the deref "triple". A pipe producer can
    return a reference slot (`lookup` RETURNS `(MUTABLE REFERENCE V | STATUS)`), so
    `$=` emits `_EvGet<0>(__pipe_N)` of type `V*`. It is neither an `IrVarRef`
    BORROW local nor an `IrCall` with `returns_reference` — the read is a separate
    node reading a temp the pipe already bound — so the original triple did not
    recognize it and nothing derefed it in a value context.
    """
    return (
        isinstance(e, ir.IrPipeRead)
        and e.slot_kind is ir.PipeSlotKind.SLOT
        and e.type is not None
        and e.type.kind is TypeKind.REFERENCE
    )


def _derefs_to_value(e, u) -> bool:
    """Does:    tests whether `e` is a raw-pointer reference, which must deref when consumed as a
             value.
    When:    _deref, before it wraps anything.
    Expects: e: an IR expression. u: the TypeUniverse, for the mirror-accessor test.
    Returns: True for a `=@` local or `REFERENCE T[]` parameter (_is_ref_local_borrow), a
             reference-returning IrCall, a reference pipe-slot read, or a user mirror accessor
             subscript; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        _is_ref_local_borrow(e)
        or (isinstance(e, ir.IrCall) and getattr(e, "returns_reference", False))
        or _is_ref_pipe_read(e)
        or sq.is_mirror_ref_index(e, u)
    )


def _deref(e, u):
    """Does:    wraps `e` in the BORROW→VALUE transition, an IrDeref, iff it is a raw-pointer
             reference.
    When:    every value edge of this pass: _expr_deref, _deref_call_args, _walk_body and
             _deref_match_conds.
    Expects: e: an IR expression. u: the TypeUniverse.
    Returns: an IrDeref of `e` typed as the value it points at: the referent of a REFERENCE type,
             or the type itself where the node already carries the value type (a call that
             returns a reference records its value type plus `returns_reference`). On every other
             node, `e` by identity, so a body with no reference locals stays `is`-equal and
             golden byte-identical.
    Mutates: nothing.
    Fails:   returns `e` unchanged, as above.
    Errors:  never.
    """
    if not _derefs_to_value(e, u):
        return e
    # The VALUE a reference points at: the referent of a REFERENCE type, or the
    # type itself where the node already carries the value type (a call that
    # returns a reference records its value type plus `returns_reference`).
    # Left untyped, the deref hid an integer operand from the emitter, which
    # then dropped the overflow check on arithmetic over it.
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
    """Does:    tests whether callee parameter `p` receives a BARE VALUE, so a raw-pointer reference
             argument must deref, as opposed to a pointer or handle.
    When:    _deref_call_args, for each argument.
    Expects: p: the callee's resolved IrParam, or None when it did not resolve. u: the
             TypeUniverse.
    Returns: True when param_value_shape gives VALUE or VALUE_REF; False for None (an UNRESOLVED
             param keeps today's behaviour: no deref here, leaving the emitter's own handling in
             place), for an owning slot (`owns`), and for a `REFERENCE <TYPE_PARAM>` slot
             whatever it is stamped.
    Mutates: nothing.
    Fails:   returns False, as above.
    Errors:  never.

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
    """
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
    # stamped. `param_value_shape` deliberately reports VALUE_REF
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
    """Does:    tests whether an operand's referent type is a heap class or interface.
    When:    _deref_call_args, for each argument; _expr_deref, on an AS / INTO operand.
    Expects: v: an IR expression.
    Returns: True when the type, seen through a REFERENCE that has arguments, has a CLASS or
             INTERFACE head; False otherwise, and for an untyped operand.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A borrowed CLASS stays a POINTER at every consumer under the unified borrow
    ABI — that is the point of the ABI — so it must never be derefed at a value
    edge. Only a borrowed NON-class (primitive / enum / struct / value-class)
    derefs. Both consumers that pushed back confirm the rule:

      • a CONVERSIONS host takes `const String*` for a class source
        (`_cv_into__String__ByteBuffer(const String* s)`) but a primitive BY
        VALUE — derefing the class form broke `Process.ev:74`;
      • the variadic-`opaque` formatter had a DEDICATED branch for exactly this
        shape (`_opq_pack_one`, then in EV_opaque.hpp — "a raw class-pointer BORROW
        … a variadic-`opaque` call (format) receives such a borrow"), so
        derefing a borrowed String sent a bare `String` into `_opq_detail::clone`
        and hit the branch that wrongly assumes `.clone()` returns T by value.
    """
    t = getattr(v, "type", None)
    if t is None:
        return False
    inner = t.inner if t.kind is TypeKind.REFERENCE and t.args else t
    return inner.head.kind in (TypeKind.CLASS, TypeKind.INTERFACE)


def _deref_call_args(node, u, idx):
    """Does:    derefs each raw-pointer reference argument a callee takes as a value: the
             CALL-ARGUMENT value edge, the one this pass was missing.
    When:    _expr_deref, on every IrCall.
    Expects: node: an IrCall. u: the TypeUniverse. idx: the method index from sq.index_methods,
             covering the root and its deps.
    Returns: a copy of the call with the derefed arguments; `node` itself when its parameters do
             not resolve, it has no arguments, or nothing changed. An argument past the last
             parameter takes a variadic last parameter's shape, else none.
    Mutates: nothing.
    Fails:   returns `node` unchanged when the callee's parameters do not resolve.
    Errors:  never.

    `IF d->lookup(20) THEN { r->expectInt64("…", $=, 200) }`: `lookup` returns
    `MUTABLE REFERENCE V`, so `$=` is an `int64_t*` while `expectInt64` takes an
    `int64_t`. Nothing derefed it, and clang rejected the call. The dev should not
    have to write a `MUTABLE REFERENCE int64 v =@ $=` rebinding dance to spell
    something the compiler already knows both halves of — the producer shape is on
    the node and the consumer shape is on the callee's param.

    Deciding it HERE (rather than by an emitter default) is also what fixes the
    opposite error. `_emit_call_arg` derefs a `=@` local BY DEFAULT, which is
    wrong whenever the target param is a borrow — the shape the unified pointer
    ABI made the common case, not the rare one.
    """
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
    """Does:    derefs a raw-pointer reference at each value-consuming expression edge:
             array-literal elements, the operands of a value-shaped binary or any unary, an AS /
             INTO operand with a non-class referent, and call arguments (the emitter's former
             `_emit_value_operand` deref triple).
    When:    map_exprs, bottom-up on every expression, from normalize_value_derefs.
    Expects: node: an IR expression. u: the TypeUniverse. idx: the method index, or None to skip
             the call-argument edge.
    Returns: a copy of the node with its derefed children; `node` itself when nothing changed. A
             binary is touched only when its op is in _VALUE_OPS and it is not a class-guarded op
             (`+ - * / % == !=`) with a class operand.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    derefs a raw-pointer reference at each statement-level value edge of one body and of
             every body nested in it.
    When:    normalize_value_derefs, on each INIT, extra INIT and CLEANUP body (plain_ret False);
             _map_method; itself, through _rebuild_nested.
    Expects: body: a tuple of IR statements, or None or empty. plain_ret: whether a RETURN's
             value lands on the plain-value path (_plain_value_return). u: the TypeUniverse.
    Returns: the rebuilt body as a tuple, with a deref on: a plain-value RETURN; a VALUE
             assignment from a `REFERENCE T[]` parameter (`.argv = argv`, epm Main); a
             VALUE IrAssign or IrLet from a `=@` LOCAL whose referent is a scalar
             (_is_scalar_ref_local); a VALUE IrLet
             or IrAssign from a user mirror accessor (`int32 g = col[1]`); each IF clause
             condition, a loop condition, and the MATCH arm conditions. A None or empty body as
             given.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
            # points at (epm Main).
            s = dc.replace(s, value=_deref(s.value, u))
        elif (
            isinstance(s, ir.IrAssign)
            and s.kind is ir.AssignKind.VALUE
            and _is_scalar_ref_local(s.value)
        ):
            # `before = seen` with `REFERENCE int32 seen =@ …`: the value is read
            # through the reference, and the read is stated (an IrDeref typed
            # `int32`) so coerce_pass, which runs after this pass, can state the
            # widening into an `int64` slot. Left bare, the only facts on the node
            # were the two types (translate/REQUEST_reference_widening).
            s = dc.replace(s, value=_deref(s.value, u))
        elif (
            isinstance(s, ir.IrLet)
            and s.kind is ir.AssignKind.VALUE
            and s.init is not None
            and _is_scalar_ref_local(s.init)
        ):
            # `int64 b = seen`: the same edge, at a declaration.
            s = dc.replace(s, init=_deref(s.init, u))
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
    """Does:    derefs the conditions of a MATCH's arms.
    When:    _walk_body, on each IrMatch.
    Expects: s: an IrMatch. u: the TypeUniverse.
    Returns: a copy with derefed arms; `s` itself when nothing changed. An arm's `cond` is
             derefed when set (implicit-subject WHEN); else, for the subject-less CONDITION form,
             its `pattern`. VALUE-form patterns stay untouched (they emit via `subj ==
             emit_expr(pattern)`, not the deref path).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A MATCH arm condition routes through the emitter's `_emit_cond`
    (cxx_emit/emitter/stmt_control.py), which is why it is a value edge.
    """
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
    """Does:    tests whether a method's RETURN lands on stmt_return.py's plain-value path: the
             emitter's `_cur_slots is None and not _cur_ret_reference and not
             _cur_ret_class_shaped` gate, read off the method declaration.
    When:    _map_method, once per method.
    Expects: m: an IR method.
    Returns: False for a multi or pipe return (`extra_returns`), a REFERENCE return (by type or
             by the first `ref_return_positions` entry), or a class-shaped return type; True
             otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(m, "extra_returns", None):
        return False
    rt = getattr(m, "return_type", None)
    if rt is not None and rt.kind is TypeKind.REFERENCE:
        return False
    if getattr(m, "ref_return_positions", None) and m.ref_return_positions[0]:
        return False
    return not sq.is_class_shaped(rt)


def _map_method(m, u):
    """Does:    walks one method's body with its own return context.
    When:    normalize_value_derefs, on each class and namespace method.
    Expects: m: an IR method. u: the TypeUniverse.
    Returns: a copy with the walked body; `m` itself when it has no body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    body = getattr(m, "body", None)
    if body is None:
        return m
    return dc.replace(m, body=_walk_body(body, _plain_value_return(m), u))


def normalize_value_derefs(root: "IrModule", u: "TypeUniverse", deps=()) -> "IrModule":
    """Does:    inserts the BORROW→VALUE deref at every value-consuming edge: array elements,
             plain-value return, conditions, binary and unary operands, conversion operands, and
             CALL ARGUMENTS.
    When:    build_ir, after normalize_reference_sources and before normalize_receivers.
    Expects: root: the IrModule. u: the TypeUniverse. deps: the lowered dependency modules, or
             empty. They are needed for the call-argument edge: the callee is very often a DEP
             method (`r->expectInt64(…)` on evTest), and without the deps indexed its params do
             not resolve, so the edge would silently skip exactly the calls that need it.
    Returns: a new module, with every class, and every namespace when there are any, rebuilt.
             INIT and CLEANUP bodies never return a value (a void RETURN has none), but their
             conditions are still normalized.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
