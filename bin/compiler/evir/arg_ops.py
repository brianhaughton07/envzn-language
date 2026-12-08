# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/arg_ops.py — the per-argument OWNERSHIP OPERATION: one decision,
# read by build_ir (which stamps it) and by the C++ emitter (which materializes it).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# `classify` answers, for one argument at one resolved parameter, WHICH ownership
# operation passes it: BORROW, BORROW_OF, MOVE, DUPLICATE, ADDRESS_OF, PASS, … It
# was `_argop_classify` in `cxx_emit/emitter/call_args.py`, where the emitter
# re-derived it for every argument `normalize_arg_ops` left unstamped — 114,382
# times over the census corpus once template instances were emitted (#76). The
# decision is portable: every input is on the IR or follows from a parameter's
# modes. Only its MATERIALIZATION (`.get()`, `&x`, `std::move`) is C++, and that
# stays in the emitter's `_argop_materialize`.
#
# The emitter's facts are explicit inputs, so both callers ask one function:
#   borrowed / ref_vars   the enclosing body's borrowed and value-reference names
#   is_borrow_target      "does this parameter receive a borrow": build_ir reads
#                         `IrParam.borrow_slot`; the emitter passes
#                         `type_lowering.param_is_borrow_target`
#   adopt                 the WHEN-bound clone adoption (`_ev_adopt_clone<T>`) only
#                         the emitter tracks; None = abstain, return None
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from collections.abc import Callable

from compiler.common import primitives
from compiler.common.resolved_type import RefShape, TypeKind, ValueShape
from compiler.evir import nodes as ir
from compiler.evir import shape_queries as sq
from compiler.evir.value_shape import param_value_shape

_ARRAY_KINDS = (
    TypeKind.ARRAY,
    TypeKind.FIXED_ARRAY,
    TypeKind.SSO_ARRAY,
    TypeKind.NDARRAY,
    TypeKind.FIXED_NDARRAY,
)
_HANDLE_ABI_CLASSES = frozenset({"String", "ByteBuffer"})


def _is_handle_abi(t) -> bool:
    """Does:    tests whether a type is the bare String or ByteBuffer class, the two handle-ABI
             classes.
    When:    classify, on the DEREF_REF arm for a handle-class argument into a value-reference slot.
    Expects: t: a resolved type (never None).
    Returns: True for an unwrapped `String` or `ByteBuffer` with a declaration; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(t.decl is not None and not t.is_wrapper and t.decl.name in _HANDLE_ABI_CLASSES)


def _ref_shaped(t) -> bool:
    """Does:    tests whether a type is a REFERENCE type.
    When:    classify, deciding whether an owning variable argument is a `=@` local that derefs
             rather than moves.
    Expects: t: a resolved type, or None.
    Returns: True when `t` is a REFERENCE; False for None or any other kind.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return t is not None and t.kind is TypeKind.REFERENCE


def _could_adopt(a) -> bool:
    """Does:    tests whether an argument could be a WHEN-bound clone adoption: a call on a
             type-parameter receiver.
    When:    classify, before the type-parameter arms, to decide whether to ask `adopt` or abstain.
    Expects: a: an IR argument expression.
    Returns: True for an IrCall whose receiver's type head is a TYPE_PARAM; False for anything else,
             which never adopts. It is the only shape the emitter's `_parametric_adopt_tparam` can
             answer for.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not isinstance(a, ir.IrCall) or a.recv is None:
        return False
    rt = getattr(a.recv, "type", None)
    return rt is not None and rt.head.kind is TypeKind.TYPE_PARAM


def is_borrow_class_param(param) -> bool:
    """Does:    tests whether a parameter is a plain heap-class or interface parameter, one that
             lowers to a borrow pointer.
    When:    classify (the BORROW arm, when `borrow_ptr` is set) and body_param_sets.
    Expects: param: an IR parameter, or None.
    Returns: True for a CLASS or INTERFACE parameter that is not a wrapper, not REFERENCE-shaped,
             not owning, not LOAD and not variadic; False otherwise, and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if param is None:
        return False
    t = getattr(param, "type", None)
    return bool(
        t is not None
        and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
        and not t.is_wrapper
        and getattr(param, "ref_shape", RefShape.NONE) is RefShape.NONE
        and not getattr(param, "owns", False)
        and not getattr(param, "is_load", False)
        and not getattr(param, "variadic", False)
    )


def _ref_inner(p):
    """Does:    peels one REFERENCE layer off a parameter's type.
    When:    param_is_borrow_slot, param_is_ref_var and body_param_sets, on REFERENCE-shaped
             parameters.
    Expects: p: an IR parameter whose `type` is not None.
    Returns: the referent type for a REFERENCE type; the type itself otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    t = p.type
    return t.inner if t.kind is TypeKind.REFERENCE else t


def param_is_borrow_slot(p, u) -> bool:
    """Does:    decides whether a parameter RECEIVES A BORROW: a caller hands it a pointer to an
             object that stays where it is, never the object or a copy.
    When:    build_ir's normalize_arg_ops: stamp_param_borrow_slots stamps it as
             `IrParam.borrow_slot`, and normalize_arg_ops passes it to classify as
             `is_borrow_target`. Also tests/test_arg_ops_upstream.py.
    Expects: p: an IR parameter. u: the type universe, for the parameter's value shape.
    Returns: True for a REFERENCE / MUTABLE REFERENCE over a class or interface (unless the
             parameter's value shape is the owning handle itself), a value class, an array or a type
             parameter; for a plain, non-owning class or interface parameter (a READ borrow); and
             for a plain, non-owning type parameter (gh #151). False for a LOAD parameter, an
             untyped one, a variadic one, and everything else.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Stated from the parameter's modes and type, which is all the language needs. It is
    the fact `type_lowering.param_is_borrow_target` reads off the lowered C++ text,
    stamped as `IrParam.borrow_slot` so a backend reads it instead.
    """
    if getattr(p, "is_load", False) or p.type is None:
        return False
    if p.ref_shape in (RefShape.IMMUT, RefShape.MUTABLE):
        inner = _ref_inner(p)
        if inner.kind in (TypeKind.CLASS, TypeKind.INTERFACE):
            return param_value_shape(p, u) is not ValueShape.OWNING
        return inner.kind in (TypeKind.VALUE_CLASS, TypeKind.TYPE_PARAM, *_ARRAY_KINDS)
    if getattr(p, "variadic", False):
        return False
    t = p.type
    if t.kind in (TypeKind.CLASS, TypeKind.INTERFACE):
        return not p.owns
    return t.kind is TypeKind.TYPE_PARAM and not p.owns


def param_is_ref_var(p) -> bool:
    """Does:    decides whether a parameter is a VALUE REFERENCE in the body: its members are
             reached through `.` and it is never moved.
    When:    body_param_sets, and classify's DEREF_REF arm for a handle-class argument.
    Expects: p: an IR parameter.
    Returns: True for an array parameter, or a REFERENCE / MUTABLE REFERENCE to a value-class-backed
             primitive (`number`, ...). False for a LOAD, untyped or variadic parameter, and
             everything else.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(p, "is_load", False) or p.type is None:
        return False
    if p.ref_shape in (RefShape.IMMUT, RefShape.MUTABLE):
        inner = _ref_inner(p)
        return (
            inner.kind is TypeKind.PRIMITIVE
            and inner.decl is not None
            and primitives.is_value_class_backed(inner.decl.name)
        )
    if getattr(p, "variadic", False):
        return False
    return p.type.kind in _ARRAY_KINDS


def binding_key(ref) -> str | None:
    """Does:    names a variable reference the way the per-body sets (`borrowed`, `ref_vars`, the
             owning params) know it.
    When:    classify, and normalize_arg_ops when it matches arguments against its move and borrow
             sets. Also tests/test_translate_requests_1019.py.
    Expects: ref: an IR variable reference.
    Returns: its Envzn name, or None for an L-8 flipped handle: a different binding from the
             parameter or bound error spelled the same, which no set holds.
    Mutates: nothing.
    Fails:   None for a flipped handle, so a set lookup always misses it.
    Errors:  never.
    """
    return None if getattr(ref, "flipped_handle", False) else ref.name


def body_param_sets(params) -> tuple[frozenset, frozenset]:
    """Does:    builds the (borrowed, ref_vars) name sets for a method or INIT body from its
             parameters: the sets the emitter builds as it lowers each parameter (`_param`).
    When:    normalize_arg_ops, once per method or INIT and once per operator's `from_param`, to
             feed classify. Also tests/test_arg_ops_upstream.py.
    Expects: params: the body's IR parameters, or None.
    Returns: two frozensets: `borrowed` holds the borrowed type-parameter and borrow-class
             parameters, `ref_vars` the value-reference parameters (param_is_ref_var). LOAD and
             untyped parameters are in neither; None gives two empty sets.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    borrowed, ref_vars = set(), set()
    for p in params or ():
        if getattr(p, "is_load", False) or p.type is None:
            continue
        inner_tp = p.ref_shape is RefShape.IMMUT and _ref_inner(p).kind is TypeKind.TYPE_PARAM
        bare_tp = (
            p.ref_shape is RefShape.NONE
            and p.type.kind is TypeKind.TYPE_PARAM
            and not p.owns
            and not getattr(p, "variadic", False)
        )
        if inner_tp or bare_tp:
            borrowed.add(p.name)
        elif param_is_ref_var(p):
            ref_vars.add(p.name)
        elif is_borrow_class_param(p):
            borrowed.add(p.name)
    return frozenset(borrowed), frozenset(ref_vars)


def classify(
    a,
    param,
    *,
    borrowed,
    ref_vars,
    is_borrow_target: Callable,
    borrow_ptr: bool = True,
    adopt: Callable | None = None,
) -> str | None:
    """Does:    decides the ownership operation that passes argument `a` at parameter `param`.
    When:    normalize_arg_ops (which stamps the answer on `IrCall.arg_ops` / `IrCreate.arg_ops`,
             with `adopt=None`) and the C++ emitter's `_argop_classify` (call_args.py), which asks
             for an argument left unstamped. Also tests/test_arg_ops_upstream.py.
    Expects: a: the IR argument. param: the resolved parameter, or None when the callee has no
             declared parameters (e.g. a LAMBDA invocation). borrowed, ref_vars: the enclosing
             body's borrowed and value-reference names. is_borrow_target: answers whether a
             parameter receives a borrow. borrow_ptr: whether a plain class parameter takes the
             BORROW arm. adopt: the emitter's WHEN-bound adoption test, or None to abstain.
    Returns: one of BORROW, MUT_BORROW_OF, MUT_BORROW_OF_DEREF, BORROW_OF, DEREF_REF, ADDRESS_OF,
             DEREF_SLOT, ADOPT, CLONE_BORROWED, DUPLICATE, CLONE_REF, MOVE or PASS (the default).
             None only when `adopt` is None and the argument could be a WHEN-bound clone adoption.
    Mutates: nothing.
    Fails:   None (abstain) when `adopt` is None and _could_adopt holds: build_ir cannot see WHEN
             bounds.
    Errors:  none of its own; an exception from `is_borrow_target` or `adopt` propagates.
    """
    if borrow_ptr and is_borrow_class_param(param):
        _at = getattr(a, "type", None)
        if (
            _at is None
            or _at.kind
            in (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.REFERENCE, TypeKind.TYPE_PARAM)
            or isinstance(a, ir.IrSelf)
        ):
            return "BORROW"
    # gh #151 — an immutable `REFERENCE K` param on a TYPE PARAMETER now lowers
    # to `_ev_borrow_t<K>` (type_lowering), which at a heap-class instantiation
    # is `const C*`. Feed it the same borrow bridge concrete-class borrow params
    # get, so an owning handle yields `.get()`, a value ref `&name`, and an
    # already-borrowed source passes through. Classification keys on the
    # ARGUMENT type, not the param: inside the template the arg is itself a
    # `_ev_borrow_t<K>` param and must pass through untouched, while at a
    # concrete call site the arg type tells us whether K instantiated to a
    # handle (adapt) or a primitive / VALUE CLASS (`const K&`, pass through).
    # param-modes §4.2 — a `MUTABLE REFERENCE K` slot on a TYPE PARAMETER is
    # `_ev_mut_borrow_t<K>`: `X*` at an object instantiation, `K&` at a
    # primitive. Which applies is decided at instantiation, so hand the trait
    # the REFERENT and let `_ev_mut_borrow_of`'s `if constexpr` choose — the
    # mutable twin of BORROW_OF. A `=@` reference local is a raw pointer, so
    # it is dereferenced first; a forwarded `_ev_mut_borrow_t` parameter is
    # already the slot's type and passes bare.
    if (
        param is not None
        and getattr(param, "ref_shape", None) is RefShape.MUTABLE
        and (_mpt := getattr(param, "type", None)) is not None
        and _mpt.kind is TypeKind.REFERENCE
        and getattr(_mpt, "inner", None) is not None
        and _mpt.inner.kind is TypeKind.TYPE_PARAM
    ):
        _mat = getattr(a, "type", None)
        if (
            _mat is not None
            and _mat.kind is TypeKind.REFERENCE
            and isinstance(a, ir.IrVarRef)
            and a.binding is ir.Binding.PARAM
            and getattr(_mat, "inner", None) is not None
            and _mat.inner.kind is TypeKind.TYPE_PARAM
        ):
            return "PASS"
        if _mat is not None and _mat.kind is TypeKind.REFERENCE:
            return "MUT_BORROW_OF_DEREF"
        return "MUT_BORROW_OF"
    if param is not None and not getattr(param, "owns", False):
        _pt = getattr(param, "type", None)
        # A `REFERENCE` param lands on the borrow form, a type parameter's
        # included (`_ev_borrow_t<T>`; Dictionary's
        # `insertCopy(REFERENCE K key, …)`). The latter is why insertCopy used to
        # DUPLICATE at the call site AND clone again inside — the measured
        # double-clone. The callee owns the cloning now; the caller borrows.
        # VALUE_CLASS is admitted as a pre-screen kind so a bare value-class
        # borrow param (`equals(DynamicByteBuffer other)` → `const T*`) reaches
        # the table; the arg-side check below restricts the actual conversion
        # to NAMED LVALUES.
        _borrow_target = (
            _pt is not None
            and _pt.kind in (TypeKind.REFERENCE, TypeKind.TYPE_PARAM, TypeKind.VALUE_CLASS)
            and is_borrow_target(param)
        )
        if _borrow_target:
            _at = getattr(a, "type", None)
            if (
                _at is not None
                and not _at.is_wrapper
                and _at.decl is not None
                and _at.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
            ):
                return "BORROW"
            # A bare VALUE-CLASS argument into a `const T*` slot is bridged
            # UPSTREAM now (normalize_borrow_transitions inserts IrAddressOf)
            # for a NAMED LVALUE — deciding whether an address may be taken is
            # not C++ materialization.
            #
            # A TEMPORARY (`insertCopy("d", CREATE DynamicString("v4"))`) has no
            # name to point at and `&<rvalue>` is ill-formed, so it routes to
            # `_ev_borrow_of`, whose `const T&` parameter binds the temporary and
            # extends its lifetime across the whole call. Safe HERE because this
            # is a container copy-in, which reads and copies during the call; the
            # dangerous shape — a borrow RETAINED past the call via a `=@`
            # field-store — is rejected by the analyzer (E3021) instead.
            if (
                _at is not None
                and not _at.is_wrapper
                and _at.decl is not None
                and _at.kind in (TypeKind.VALUE_CLASS, TypeKind.CLASS, TypeKind.STRUCT)
                and not isinstance(a, (ir.IrVarRef, ir.IrSelf, ir.IrFieldRead))
            ):
                return "BORROW_OF"
            # An owning TYPE-PARAMETER value (a `K` local/field/param) handed
            # to a `_ev_borrow_t<K>` slot. Neither `.get()` nor `&` is right at
            # emit time — which applies depends on whether K instantiates to a
            # handle or a value — so defer to `_ev_borrow_of`'s `if constexpr`.
            # A FIELD read counts as much as a var ref: `lessThan(n.key, key)`
            # in RedBlackTreeDictionary passes `n.key` (a `K` field, i.e.
            # `_ev_unique<String>` at K=String) into a `_ev_borrow_t<K>` slot.
            # Restricting this to IrVarRef left field reads to fall through and
            # hand the owning handle straight to a `const String*` parameter.
            #
            # An ARRAY SLOT counts too (2026-09-24). `result->appendCopy(.keys[s])`
            # in ShallowDictionary.keys() passes a `K[]` element, which reaches
            # here as `IrDeref(IrElementRef)` — build_ir's deref transition over
            # the slot's borrow. Left out, it classified PASS and emitted
            # `(*_ev_ref_of(this->_keys.at(s)))`: the element itself, right for a
            # primitive K and a clang error at K=String ("no viable conversion
            # from 'String' to 'const String *'"). Wrapped in the trait, the
            # dereferenced element decides: `&v` for a class, the value for a
            # primitive — which also leaves every primitive instantiation's
            # meaning unchanged.
            if (
                _at is not None
                and _at.kind is TypeKind.TYPE_PARAM
                and (
                    isinstance(a, (ir.IrVarRef, ir.IrFieldRead))
                    or (isinstance(a, ir.IrDeref) and isinstance(a.inner, ir.IrElementRef))
                )
            ):
                return "BORROW_OF"
            # A `=@` REFERENCE local is ALREADY a raw borrow pointer, so it
            # passes straight through. Without this it falls to
            # `_emit_call_arg`'s deref-by-default (`*elem`), which hands a
            # `const Item` to a `const Item*` slot — the case that function's
            # own docstring flags as unresolvable without the callee param
            # shape. Here we have the param, so we can answer it.
            if _at is not None and _at.kind is TypeKind.REFERENCE:
                return "BORROW_OF"
    if (
        isinstance(a, ir.IrVarRef)
        and binding_key(a) not in ref_vars
        and (at := getattr(a, "type", None)) is not None
        and at.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
        and _is_handle_abi(at)
        and param is not None
        and (pt := getattr(param, "type", None)) is not None
        and pt.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
        and not pt.is_wrapper
        and param_is_ref_var(param)
    ):
        return "DEREF_REF"
    # THE MIRROR BRIDGE: a BORROW reaching a VALUE-REFERENCE slot (2026-09-16).
    #
    # `normalize_borrow_transitions` bridges value -> borrow (`&x`). This is the
    # other direction, and it only became reachable when `REFERENCE T[]` joined
    # the pointer ABI: the caller now holds `const EvArray<T>*` while a PLAIN
    # array parameter — `isAsciiNeedle(char32[] needle)` — is still
    # `const EvArray<T>&`, because a plain array param is a VALUE parameter, not
    # a borrow, and should stay one. Before the change both spellings were
    # `const T&` and the call needed no bridge at all; nine StringView call
    # sites then failed as "reference to type ... could not bind to an lvalue".
    #
    # Deref rather than widen the param: making plain array params pointers too
    # would change what `char32[] needle` MEANS, and the two are deliberately
    # different — `REFERENCE T[]` borrows, `T[]` takes a value.
    if (
        param is not None
        and (_a2 := getattr(a, "type", None)) is not None
        and _a2.kind is TypeKind.REFERENCE
        and (_in2 := getattr(_a2, "inner", None)) is not None
        and _in2.kind in _ARRAY_KINDS
        and (_p2 := getattr(param, "type", None)) is not None
        and _p2.kind in _ARRAY_KINDS
        and getattr(param, "ref_shape", None) in (None, RefShape.NONE)
    ):
        return "DEREF_REF"
    # AN OWNED ARRAY INTO A `REFERENCE T[]` SLOT — take its address (2026-09-16).
    #
    # `normalize_borrow_transitions` inserts this bridge for METHOD CALLS, but
    # that pass walks `IrCall` only; a CREATE's arguments never reach it and are
    # shaped here instead, through the resolved INIT params. So
    # `CREATE BinaryWord(.keyPool, …)` — where `keyPool` is an OWNED
    # `binary[]` field and the ctor takes `const EvArray<binary>*` — had no
    # bridge on either side and failed as "no matching constructor … take the
    # address of the argument with &".
    #
    # Guarded against double-application: when the pass DID run, the arg arrives
    # already wrapped in IrAddressOf and is lowered at the top of
    # `_emit_borrow_arg`, so re-taking the address here would emit `&(&x)`.
    if (
        param is not None
        and not isinstance(a, (ir.IrAddressOf, ir.IrGetPointee))
        and (_p3 := getattr(param, "type", None)) is not None
        and _p3.kind is TypeKind.REFERENCE
        and (_i3 := getattr(_p3, "inner", None)) is not None
        and _i3.kind in _ARRAY_KINDS
        and (_a3 := getattr(a, "type", None)) is not None
        and _a3.kind in _ARRAY_KINDS
    ):
        return "ADDRESS_OF"
    # THE SAME BRIDGE FOR A VALUE-CLASS REFERENT (2026-09-16). The array arm
    # above is the only one that existed, so `REFERENCE K` with K bound to a
    # VALUE CLASS had no bridge: `_ev_borrow_t<BinaryWord>` is
    # `const BinaryWord*` and the named value was passed straight in
    # ("no viable conversion from 'BinaryWord'"). Latent until a consumer
    # held a `Dictionary[BinaryWord, …]` through the INTERFACE and called
    # `lookupFast`/`contains` — nothing did until DataFrame's group-by moved
    # off the concrete class.
    #
    # A NAMED LVALUE ONLY, for the reason the array arm gives: `&<temporary>`
    # is ill-formed. An argument already BORROW-shaped is a pointer and needs
    # nothing.
    if (
        param is not None
        and not isinstance(a, (ir.IrAddressOf, ir.IrGetPointee))
        and isinstance(a, (ir.IrVarRef, ir.IrFieldRead, ir.IrSelf))
        and getattr(a, "value_shape", None) is not ValueShape.BORROW
        and (_p4 := getattr(param, "type", None)) is not None
        and _p4.kind is TypeKind.REFERENCE
        and (_i4 := getattr(_p4, "inner", None)) is not None
        and _i4.kind in (TypeKind.VALUE_CLASS, TypeKind.TYPE_PARAM)
        and (_a4 := getattr(a, "type", None)) is not None
        and (
            _a4.kind is TypeKind.VALUE_CLASS
            # A `=@` REFERENCE LOCAL of a value class binds as
            # `const T&` — a value reference, so its TYPE is REFERENCE
            # while its storage is still a referent needing `&`.
            or (
                _a4.kind is TypeKind.REFERENCE
                and getattr(_a4, "inner", None) is not None
                and _a4.inner.kind is TypeKind.VALUE_CLASS
            )
        )
    ):
        # A TYPE-PARAMETER slot spells `_ev_borrow_t<K>`, which is a pointer
        # for a NON-blittable value class (BinaryWord) and the VALUE for a
        # blittable one (Money). Let the trait decide: `_ev_borrow_of` yields
        # whichever form it resolves to. `&` was right only for the first —
        # `appendCopy(REFERENCE T)` on `Array[Money]` got `&part` (Phase 1).
        if _i4.kind is TypeKind.TYPE_PARAM:
            return "BORROW_OF"
        return "ADDRESS_OF"
    if sq.is_array_subscript(a):
        return "DEREF_SLOT"
    if _could_adopt(a):
        if adopt is None:
            return None  # build_ir cannot see WHEN bounds: abstain
        if adopt(a) is not None:
            return "ADOPT"
    pt = getattr(param, "type", None) if param is not None else None
    if (
        pt is not None
        and pt.kind is TypeKind.TYPE_PARAM
        and isinstance(a, ir.IrVarRef)
        and binding_key(a) in borrowed
        and (at := getattr(a, "type", None)) is not None
        and not at.is_wrapper
        and at.decl is not None
        and at.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
    ):
        return "CLONE_BORROWED"
    if (
        pt is not None
        and pt.kind is TypeKind.TYPE_PARAM
        and isinstance(a, ir.IrVarRef)
        and a.binding in (ir.Binding.LOCAL, ir.Binding.PARAM)
        and not getattr(param, "owns", False)
        and (at := getattr(a, "type", None)) is not None
        and at.decl is not None
        and at.kind
        in (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.VALUE_CLASS, TypeKind.TYPE_PARAM)
    ):
        return "DUPLICATE"
    if (
        pt is not None
        and pt.kind is TypeKind.TYPE_PARAM
        and not getattr(param, "owns", False)
        and isinstance(a, ir.IrVarRef)
        and (at := getattr(a, "type", None)) is not None
        and at.kind is TypeKind.REFERENCE
        and at.inner is not None
        and not at.inner.is_wrapper
        and at.inner.decl is not None
        and at.inner.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
    ):
        return "CLONE_REF"
    if param is not None and getattr(param, "owns", False) and isinstance(a, ir.IrVarRef):
        base = binding_key(a)
        # non-emitting structural form of `_emit_call_arg(a) == base`: an owning
        # var emits bare unless it is a deref-ing `=@` ref-shaped LOCAL. (Inline-
        # rename mismatch — `base` vs `_inl_N_base` — is EMIT-DEP and unmodelled;
        # the sweep reports it.)
        _derefs = (
            _ref_shaped(getattr(a, "type", None))
            and a.binding is ir.Binding.LOCAL
            and base not in ref_vars
        )
        if base not in ref_vars and not _derefs:
            return "MOVE"
    return "PASS"
