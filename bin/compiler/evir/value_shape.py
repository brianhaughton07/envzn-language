# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/value_shape.py — the ONE place that decides an
# expression's C++ representation shape (ValueShape), stamped onto the node at
# build_ir so the emitter READS it instead of re-deriving it at ~40 scattered
# sites.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# TOTALITY (P0-b): this function must never raise — it is called on EVERY lowered
# expression. Every TypeKind resolves to a shape (VALUE is the safe default for
# the value-shaped kinds; the 9 kinds P0-b flagged as "unmapped" — CXX_RESERVED,
# FOREIGN_CONCRETE, FOREIGN_OPAQUE, LAMBDA, MULTI, PIPE_XOR, OPTIONAL, STATUS,
# VOID — all fall through to VALUE, which is correct: they are bare C++ values or
# void, never owning handles or borrows).
#
# SCOPE of #1a sub-step A (this file, INERT): only the TYPE-DERIVABLE shapes are
# stamped —
#   • a REFERENCE type (ref_shape IMMUT/MUTABLE) → BORROW (`const T*` / `T*`)
#   • a SHARED/WEAK reference or an owned CLASS/INTERFACE → OWNING
#   • an `IrCall` whose callee RETURNS REFERENCE (returns_reference) → BORROW
#   • everything else (primitive/struct/value-class/enum/group/status/void/…) → VALUE
# The BINDING-dependent BORROW cases — a *borrowed* String/ByteBuffer param that
# lowers to `const T*` rather than `_ev_unique<T>` — are NOT decided here yet:
# that predicate (is_handle_abi_class) lives in cxx_emit today and evir must not
# import cxx_emit (import cycle). Sub-step B relocates the predicate to a shared
# home (type_universe) and refines the CLASS/INTERFACE arm; until a reader exists
# the field is inert, so an owning-vs-borrow imprecision here changes no emit.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common.resolved_type import TypeKind, RefShape, ValueShape
from compiler.evir import nodes as ir
from compiler.evir.nodes import Binding

if TYPE_CHECKING:
    from compiler.common.type_universe import TypeUniverse


# The nominal kinds whose value is carried as an OWNING handle (`_ev_unique<T>` /
# `_ev_shared<T>`) when NOT behind a reference. Everything not here and not a
# reference is a bare C++ value (VALUE).
_OWNING_KINDS = frozenset({TypeKind.CLASS, TypeKind.INTERFACE})


def _varref_shape(node, u, ctx) -> "ValueShape | None":
    """Does:    decides the binding-dependent shape of an IrVarRef from build_ir's per-method
             context.
    When:    classify_value_shape, before its type-based rules, when it is given a context.
    Expects: node: an IrVarRef. u: the type universe. ctx: the builder, or a _StampCtx; its
             `_param_by_name`, `_ref_locals` and `_scope` are read when present.
    Returns: for a PARAM, its param_value_shape (borrow / handle / value-ref / value); BORROW for an
             `=@`-flipped handle local or a declared REFERENCE local (already a raw `const T*`),
             when the node's own type agrees; OWNING for an owned bare CLASS/INTERFACE local (an
             `_ev_unique<T>` handle). None otherwise.
    Mutates: nothing.
    Fails:   None to fall through to the generic type-based classification (CONSTANT, SINGLETON,
             ENUM_CASE bindings, a parameter the context does not know, ...).
    Errors:  never.

    The node's OWN evidence outranks the name: the context's tables are keyed by NAME
    over a body with no block scoping, so a `=@` borrow can shadow a later owning local
    spelled the same. A plain nominal type on the node means THIS reference is the
    owning binding.
    """
    name = node.name
    binding = getattr(node, "binding", None)
    if binding is Binding.PARAM:
        p = getattr(ctx, "_param_by_name", {}).get(name)
        if p is not None:
            return param_value_shape(p, u)
    if name in getattr(ctx, "_ref_locals", ()):  # =@ flipped handle → raw const T*
        # `_ref_locals` is keyed by NAME over a body with no block scoping, so a
        # `=@` borrow SHADOWS a later owning local of the same name.
        # `HashBucket.insert` does exactly that: `MUTABLE REFERENCE ... node =@
        # .data[j]` inside a loop, then an owning `CollisionNode node := CREATE ...`
        # after it. The owning `node` inherited BORROW and was passed to a
        # `CollisionNode` slot, which the shape verifier rightly rejects
        # ("argument #1 to `insertAt` has representation shape BORROW ... required
        # OWNING"). It went unseen for as long as statement-position calls were
        # invisible to the passes — CallKind made them visible.
        #
        # The node's OWN evidence outranks the name: a real borrow is either
        # REFERENCE-typed or an L-8 flipped handle (`flipped_handle`).
        # A plain nominal type means THIS reference is the owning binding.
        _t0 = node.type
        if (
            _t0 is None
            or _t0.kind is TypeKind.REFERENCE
            or getattr(_t0, "ref_shape", RefShape.NONE) in (RefShape.IMMUT, RefShape.MUTABLE)
            or getattr(node, "flipped_handle", False)
        ):
            return ValueShape.BORROW
    st = getattr(ctx, "_scope", {}).get(name)
    if (
        st is not None
        and st.kind is TypeKind.REFERENCE
        and st.ref_shape in (RefShape.IMMUT, RefShape.MUTABLE)
        # Same shadowing guard as `_ref_locals` above, and the branch that
        # actually bit: `_StampCtx._scope` is built by a FLAT walk keyed by
        # NAME, so a `=@` REFERENCE local shadows a later owning local spelled
        # the same. THIS node's type is the evidence that settles it — a
        # nominal (non-REFERENCE) type means this reference is the owning
        # binding, whatever a name-keyed side table says.
        and (node.type is None or node.type.kind is TypeKind.REFERENCE)
    ):
        return ValueShape.BORROW  # declared REFERENCE local
    t = node.type
    if binding is Binding.LOCAL and t is not None and not t.is_wrapper and t.kind in _OWNING_KINDS:
        return ValueShape.OWNING  # owned class/interface local handle
    return None


def classify_value_shape(node: "ir.IrExpr", u: "TypeUniverse", ctx=None) -> ValueShape:
    """Does:    decides the representation shape of `node`'s result value. Total: it never raises.
    When:    build_ir's per-node stamp (builder.py, lower_expr, coerce_pass, auto_clone,
             normalize_constant_reads), debug_dump, and _stamp_body's re-stamp of synthesized nodes.
    Expects: node: an IR expression; `node.type` is guaranteed non-None at the stamp site
             (builder.py's THE contract). u: the type universe. ctx: the builder, which supplies the
             per-method param/local context an IrVarRef's shape depends on; when absent, an IrVarRef
             falls back to type-based classification.
    Returns: the binding-dependent shape for an IrVarRef (_varref_shape) when it has one; else
             BORROW for an IMMUT / MUTABLE reference type or a call that RETURNS REFERENCE; OWNING
             for a SHARED / WEAK reference or a bare CLASS/INTERFACE; VALUE for a wrapper,
             everything else, and a node with no type.
    Mutates: nothing.
    Fails:   VALUE for a node with no type (defensive; the stamp site guarantees one).
    Errors:  never.
    """
    t = getattr(node, "type", None)  # IrExpr base is fieldless; leaves carry `type`
    if t is None:  # defensive; the stamp site guarantees non-None
        return ValueShape.VALUE

    # 0. IrVarRef — binding-dependent (a borrowed param is a raw pointer, not the
    #    owning handle its bare CLASS type would suggest). Falls through when the
    #    binding is not a param/local (CONSTANT/SINGLETON/ENUM_CASE).
    if ctx is not None and isinstance(node, ir.IrVarRef):
        sh = _varref_shape(node, u, ctx)
        if sh is not None:
            return sh

    # 1. A REFERENCE type is a borrow/handle regardless of its referent kind.
    rs = getattr(t, "ref_shape", RefShape.NONE)
    if rs is RefShape.IMMUT or rs is RefShape.MUTABLE:
        return ValueShape.BORROW  # `const T*` / `T*`
    # A SHARED MUTABLE REFERENCE is a STRONG handle, `_ev_shared<T>`: the holder
    # co-owns its SHARED CLASS referent (shared-arc-design.md R3). WEAK stays the
    # `_ev_weak<T>` observer.
    if rs is RefShape.SHARED or rs is RefShape.WEAK:
        return ValueShape.OWNING  # `_ev_shared<T>` / `_ev_weak<T>`

    # 2. A call that RETURNS REFERENCE yields a raw `T*` result (the one case
    #    P0-b flagged where shape is not a pure function of the result type).
    if isinstance(node, ir.IrCall) and getattr(node, "returns_reference", False):
        return ValueShape.BORROW

    # 3. An array/wrapper is a value container (bare value); only a bare nominal
    #    class/interface is an owning handle.
    if getattr(t, "is_wrapper", False):
        return ValueShape.VALUE
    if t.kind in _OWNING_KINDS:
        # NOTE (sub-step B): a *borrowed* handle-ABI class (String/ByteBuffer
        # param) is really BORROW; refined once the predicate is relocated.
        return ValueShape.OWNING

    # 4. Everything else — primitive/struct/value-class/enum/group/status/lambda/
    #    void/foreign/… — is a bare C++ value.
    return ValueShape.VALUE


class _StampCtx:
    """The per-method context `_varref_shape` needs, reconstructed for the synth-
    node stamp pass: params by name (from the method/init/conversion signature),
    the `=@` REFBIND local names, and the declared-REFERENCE locals in scope. The
    duck-typed attribute names match what `_varref_shape` reads off the builder."""

    __slots__ = ("_param_by_name", "_ref_locals", "_scope")

    def __init__(self, params, body):
        """Does:    rebuilds the per-method context _varref_shape reads, for the synth-node stamp
                 pass: params by name, the `=@` REFBIND local names, and the declared-REFERENCE
                 locals.
        When:    _stamp_body, once per body.
        Expects: params: the method's parameters (plus a conversion operator's `from_param`). body:
                 its statements.
        Returns: nothing.
        Mutates: the new context's `_param_by_name`, `_ref_locals` and `_scope`.
        Fails:   never.
        Errors:  never.

        This walk is FLAT — `iter_nodes` yields every IrLet in the method with no notion of
        block scope — so `_ref_locals` and `_scope` are keyed by NAME across the whole
        body. _varref_shape's own-type guard is what keeps a name bound both ways
        (`HashBucket.insert`: a `=@` REFERENCE `node` in a loop, then an owning
        `CollisionNode node := CREATE ...`) from being stamped BORROW.
        """
        import compiler.evir.nodes as _ir
        from compiler.evir.ir_walker import iter_nodes

        self._param_by_name = {p.name: p for p in params}
        self._ref_locals: set = set()
        self._scope: dict = {}
        # This walk is FLAT — `iter_nodes` yields every IrLet in the method with no
        # notion of block scope — so `_ref_locals` is keyed by NAME across the whole
        # body. A name bound BOTH ways in one method therefore cannot be decided
        # here: `HashBucket.insert` binds `MUTABLE REFERENCE ... node =@ .data[j]`
        # inside a loop and then an OWNING `CollisionNode node := CREATE ...` after
        # it, and stamping the second as a BORROW emitted `insertAt(i, (*node))`
        # against a `CollisionNode&&` slot.
        #
        # So collect both sides and stamp only the UNAMBIGUOUS names. A shadowed
        # name keeps whatever shape its own node already carries, which is the
        # conservative answer: this pass exists to fill in UNSTAMPED synth nodes,
        # not to overrule a node that knows its own shape. Proper block scoping
        # here would be better still and is worth doing separately.
        for s in body:
            for nd in iter_nodes(s):
                if isinstance(nd, _ir.IrLet):
                    if nd.kind is _ir.AssignKind.REFBIND:
                        self._ref_locals.add(nd.name)
                    if nd.type is not None and nd.type.kind is TypeKind.REFERENCE:
                        self._scope[nd.name] = nd.type


def _stamp_body(body, params, u):
    """Does:    re-stamps every IrExpr of a body still at the VALUE default from its reconstructed
             context.
    When:    _stamp_method_like, for each method, INIT, conversion operator and cleanup.
    Expects: body: a tuple of IrStmt, or empty. params: the body's parameters. u: the type universe.
    Returns: the restamped body; `body` itself by identity when nothing needed a stamp (golden
             byte-identical), and when it is empty.
    Mutates: nothing; changed nodes are rebuilt with dataclasses.replace.
    Fails:   never.
    Errors:  never.

    VALUE-only: a correctly stamped main-path node is never touched, and a genuine VALUE
    (primitive) node re-classifies to VALUE and is returned by identity.
    """
    from compiler.evir.ir_walker import map_exprs

    if not body:
        return body
    ctx = _StampCtx(params, body)

    def _fn(node):
        """Does:    re-stamps one IrExpr when it still carries the VALUE default and classifies as
                 something else.
        When:    map_exprs, applied bottom-up to every IrExpr of the body.
        Expects: node: an IR expression.
        Returns: `node` by identity when it is already stamped or genuinely VALUE; otherwise a copy
                 with the classified `value_shape`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if node.value_shape is not ValueShape.VALUE:
            return node  # already stamped — never re-touch
        sh = classify_value_shape(node, u, ctx=ctx)
        if sh is ValueShape.VALUE:
            return node  # genuinely a value — no change (identity)
        import dataclasses as _dc

        return _dc.replace(node, value_shape=sh)

    return tuple(map_exprs(s, _fn) for s in body)


def _stamp_method_like(m, u):
    """Does:    stamps the body of an IrMethod / IrInit / IrConversionOp / cleanup.
    When:    stamp_synth_shapes' nested _stamp_class, _stamp_ns and _stamp_conv.
    Expects: m: a method-like node. u: the type universe.
    Returns: the same object when nothing changed (identity, so the parent is not rebuilt) or it has
             no body; otherwise a copy with the restamped body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses as _dc

    params = list(getattr(m, "params", None) or ())
    fp = getattr(m, "from_param", None)  # IrConversionOp carries from_param
    if fp is not None:
        params.append(fp)
    body = getattr(m, "body", None)
    if body is None:
        return m
    new_body = _stamp_body(body, params, u)
    return m if new_body is body else _dc.replace(m, body=new_body)


def _tuple_map(seq, fn):
    """Does:    maps `fn` over a sequence, keeping the original when every element comes back
             unchanged.
    When:    stamp_synth_shapes and its nested _stamp_class, _stamp_ns and _stamp_conv.
    Expects: seq: a tuple (or empty / None). fn: the per-element rewrite.
    Returns: `seq` itself when it is empty or `fn` returned every element by identity; otherwise a
             new tuple.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an exception from `fn` propagates.
    """
    if not seq:
        return seq
    out = tuple(fn(x) for x in seq)
    return seq if all(a is b for a, b in zip(out, seq)) else out


def stamp_synth_shapes(root, u: "TypeUniverse"):
    """Does:    stamps value_shape on IrExpr nodes still at the VALUE default across every class,
             namespace and conversion of the module (#48 #1a POST-PASS).
    When:    build_ir's driver (evir/build_ir/driver.py), after normalize_constant_reads. The
             `synthesize_codecs` call it once followed is commented out there as a DEAD-CANDIDATE
             (2026-10-21).
    Expects: root: the module's IR. u: the type universe.
    Returns: `root` itself when nothing changed; otherwise a copy with the restamped classes,
             namespaces and conversions.
    Mutates: nothing; changed nodes are rebuilt with dataclasses.replace.
    Fails:   never.
    Errors:  never.

    Written for the IrExpr nodes codec_synthesis built directly, which bypass build_ir's
    per-node stamp and so still carry the VALUE default. VALUE-only (see `_stamp_body`):
    main-path emit is untouched and golden stays byte-identical; only nodes that missed
    the stamp gain their shapes, which lets the field-driven emitter reach them (removes
    the `_emit_borrow_arg` VALUE fallback).
    """
    import dataclasses as _dc

    def _stamp_class(c):
        """Does:    stamps a class's INIT, extra INITs, methods and cleanup.
        When:    stamp_synth_shapes, for each class.
        Expects: c: an IR class.
        Returns: `c` itself when nothing changed; otherwise a copy with the changed members.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        ch = {}
        if c.init is not None:
            ni = _stamp_method_like(c.init, u)
            if ni is not c.init:
                ch["init"] = ni
        for fld in ("extra_inits", "methods"):
            seq = getattr(c, fld, None) or ()
            nseq = _tuple_map(seq, lambda m: _stamp_method_like(m, u))
            if nseq is not seq:
                ch[fld] = nseq
        if getattr(c, "cleanup", None) is not None:
            nc = _stamp_method_like(c.cleanup, u)
            if nc is not c.cleanup:
                ch["cleanup"] = nc
        return _dc.replace(c, **ch) if ch else c

    def _stamp_ns(n):
        """Does:    stamps a namespace's methods.
        When:    stamp_synth_shapes, for each namespace.
        Expects: n: an IR namespace.
        Returns: `n` itself when nothing changed; otherwise a copy with the restamped methods.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        seq = getattr(n, "methods", None) or ()
        nseq = _tuple_map(seq, lambda m: _stamp_method_like(m, u))
        return _dc.replace(n, methods=nseq) if nseq is not seq else n

    def _stamp_conv(cv):
        """Does:    stamps a conversions block's operators.
        When:    stamp_synth_shapes, for each conversions block.
        Expects: cv: an IR conversions block.
        Returns: `cv` itself when nothing changed; otherwise a copy with the restamped operators.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        seq = getattr(cv, "operators", None) or ()
        nseq = _tuple_map(seq, lambda op: _stamp_method_like(op, u))
        return _dc.replace(cv, operators=nseq) if nseq is not seq else cv

    ch = {}
    for fld, fn in (
        ("classes", _stamp_class),
        ("namespaces", _stamp_ns),
        ("conversions", _stamp_conv),
    ):
        seq = getattr(root, fld, None) or ()
        nseq = _tuple_map(seq, fn)
        if nseq is not seq:
            ch[fld] = nseq
    return _dc.replace(root, **ch) if ch else root


def param_value_shape(p, u: "TypeUniverse") -> ValueShape:
    """Does:    decides the representation shape a PARAMETER's value takes inside the method body:
             the binding-dependent shape the type alone cannot decide.
    When:    _varref_shape and arg_ops.param_is_borrow_slot here; build_ir's lower_stmt,
             normalize_shapes, normalize_value_derefs and normalize_receivers; verify's shape_flow;
             the C++ emitter's type_lowering. Also tests/test_shape_invariant.py.
    Expects: p: an IR parameter with a type. u: the type universe, for `is_heap_class`.
    Returns: for a REFERENCE / MUTABLE REFERENCE param: BORROW for a heap class or interface
             referent (`const T*` / `T*`), OWNING for a non-heap one (a handle by const-ref), BORROW
             for a value-class or array referent, VALUE_REF for a primitive or type parameter.
             Otherwise: OWNING for a LOAD param; VALUE for a variadic one; VALUE_REF for a value
             class; OWNING for an owning class or interface param, BORROW for a plain one
             (Bug #292/#302 borrow ABI); VALUE_REF for a non-owning type parameter; VALUE for
             everything else.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The SINGLE definition of "what shape is a param". It is a HAND-MAINTAINED MIRROR of
    `cxx_emit/type_lowering.lower_param`, which already asks it for a plain REFERENCE
    param (#48 #3 is to have `lower_param` delegate here wholly, so the two cannot
    drift). gh #151 moved a REFERENCE to a heap class to BORROW and a `REFERENCE K` on a
    type parameter to VALUE_REF; arrays joined BORROW in lockstep with `lower_param`
    (Brian, 2026-09-16).
    """
    t = p.type
    # REFERENCE param — MIRRORS lower_param's IMMUT/MUTABLE branch precisely
    # (type_lowering.py:225-262), so the stamped shape matches the emitter's
    # `_cur_ref_var_names` / `.get()` partition byte-for-byte:
    #   • MUTABLE ref, OR a ref to a NON-heap-class → `const _ev_unique<T>&`
    #     (a handle by const-ref, is_ref_var=False) → OWNING (`.get()`-able);
    #   • a plain ref to a ROOT concrete (heap) class → bare `const T&`
    #     (is_ref_var=True) → VALUE_REF (`&name`);
    #   • an array / primitive / value-class referent → `const X&` → VALUE_REF.
    if p.ref_shape in (RefShape.IMMUT, RefShape.MUTABLE):
        inner = t.inner if t.kind is TypeKind.REFERENCE else t
        if inner.kind in _OWNING_KINDS:
            tid = inner.head.decl
            # gh #151 borrow-ABI unification: a REFERENCE to a HEAP class now
            # lowers to `const T*` / `T*` (mutable), not `const T&` / a handle
            # const-ref — so the stamped shape is BORROW for both. That is what
            # routes `DUPLICATE key` to `_ev_duplicate_ref<T>` and stops
            # `_emit_borrow_arg` taking the address of something already a
            # pointer. A NON-heap (wrapper/dep) class still binds the by-value
            # storage shape by const-ref → OWNING, unchanged.
            if tid is not None and not u.is_heap_class(tid):
                return ValueShape.OWNING  # const handle& → `.get()`
            return ValueShape.BORROW  # const T* / T* → pass through
        if inner.kind is TypeKind.VALUE_CLASS:
            # A VALUE CLASS referent borrows as `const T*` too (lower_param's
            # VALUE_CLASS branch), so BORROW — which is what makes _recv_form pick
            # `->` instead of the value-dot default.
            return ValueShape.BORROW
        # gh #151 — a `REFERENCE K` param lowers to `_ev_borrow_t<K>`, whose
        # concrete shape is not decided until instantiation (`const C*` for a heap
        # class, `const K&` for a primitive / VALUE CLASS). It stays VALUE_REF,
        # which is the honest stamp: VALUE_REF accepts EVERY producer shape
        # (shape_flow._bridgeable), which is exactly right for a consumer whose
        # form is unknown. Stamping BORROW instead would claim more than is known
        # and the verifier correctly rejected a primitive key — "argument #0 to
        # `hash` has representation shape VALUE which cannot be lowered into the
        # parameter's required BORROW shape". The one consumer that must
        # discriminate is `DUPLICATE`, and it keys on the operand's TYPE rather
        # than its shape (expr_operator._e_IrDuplicate).
        # ARRAY / ND-ARRAY referent → BORROW (Brian, 2026-09-16), in lockstep with
        # `lower_param`'s array arm becoming `const EvArray<T>*`. This function is a
        # HAND-MAINTAINED MIRROR of that branch — its own docstring says so — and a
        # mirror that moves on only one side is the defect, not the fix: leaving
        # VALUE_REF here would make `_emit_borrow_arg` emit `&name` on something
        # already a pointer, which is precisely the `const String**` failure gh
        # #151 already paid for once.
        if inner.kind in (
            TypeKind.ARRAY,
            TypeKind.FIXED_ARRAY,
            TypeKind.SSO_ARRAY,
            TypeKind.NDARRAY,
            TypeKind.FIXED_NDARRAY,
        ):
            return ValueShape.BORROW
        return ValueShape.VALUE_REF  # primitive / type-param
    if getattr(p, "is_load", False):
        return ValueShape.OWNING  # LOAD param (rare/deferred) — handle-backed
    if getattr(p, "variadic", False):
        return ValueShape.VALUE  # initializer_list / EvArray by value
    if t.kind is TypeKind.VALUE_CLASS:
        return ValueShape.VALUE_REF  # DynamicString/DynamicByteBuffer → `T&`/`T&&`
    if t.kind in _OWNING_KINDS:
        if p.owns:
            return ValueShape.OWNING  # by-value handle / `handle&` — _ev_ref_of-able
        return ValueShape.BORROW  # plain borrow → `T*` / `const T*` (raw pointer)
    if t.kind is TypeKind.TYPE_PARAM and not p.owns:
        # A bare non-owning type-param param lowers to `_ev_borrow_t<T>` — the SAME
        # spelling a REFERENCE type parameter takes — so it takes the SAME
        # stamp. It reported VALUE here and VALUE_REF there, one C++ form with two
        # shapes: the only remaining form-contradiction the phase-0 sweep found
        # after the VALUE_CLASS fix.
        #
        # VALUE_REF, not BORROW, deliberately. `_ev_borrow_t<T>` is `const C*` for
        # a heap class and `const T&` for a primitive / VALUE CLASS, so the form is
        # not known until instantiation, and VALUE_REF is the stamp that accepts
        # EVERY producer shape (`shape_flow._bridgeable`). BORROW was tried and is
        # documented above as rejected on evidence — it made the verifier reject a
        # primitive key ("argument #0 to `hash` has representation shape VALUE
        # which cannot be lowered into the parameter's required BORROW shape").
        #
        # This does NOT retire `normalize_shapes`'s `_tp_borrow` bypass
        # (normalize_shapes.py:101): that site needs the param treated AS a borrow,
        # which only a BORROW stamp would give it. Unifying here removes the
        # contradiction, not that workaround.
        return ValueShape.VALUE_REF
    return ValueShape.VALUE
