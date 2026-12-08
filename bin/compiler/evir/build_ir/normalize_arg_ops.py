# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/normalize_arg_ops.py — stamps the per-argument
# ownership operation onto each method call.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A post-lowering pass that STAMPS the per-arg OWNERSHIP OPERATION on each method
# call (`IrCall.arg_ops`), so the emitter reads the portable decision instead of
# re-deriving it. The ownership ops — MOVE / CLONE_BORROWED / DUPLICATE / CLONE_REF
# — are the portable half of `_emit_call_arg_with_param`'s tree (a language-level
# transfer/copy choice any backend rebuilds); the C++-ABI shaping (BORROW / DEREF,
# `.get()`/`&`/`(*x)`, keyed on `is_handle_abi`/`is_ref_var`) STAYS emitter-side
# materialization (the #7 verdict) and is left unstamped. ADOPT (a Self-clone CALL
# arg gated on WHEN-implements bounds) also stays classify-side for now.
#
# Precedence is decidable WITHOUT the type_lowering predicates build_ir cannot
# import: for a bare `IrVarRef` at a TYPE_PARAM param, every higher-precedence op is
# disjoint — BORROW/DEREF_REF need a concrete-class / const-T& param, DEREF_SLOT and
# ADOPT need a non-VarRef arg. The one datum needed is the enclosing method's
# BORROWED-CLASS-PARAM set (a borrowed param cannot be moved, only cloned →
# CLONE_BORROWED outranks DUPLICATE/MOVE), so this is a BODY-WALK: `_borrowed_set`
# per method (≈ the emitter's `_cur_borrowed_class_params`).
#
# Byte-identical: the stamped op equals what `_argop_classify` computes for that arg.
# Where the callee is unresolvable (the #7 gap — namespace/foreign/free), arg_ops is
# left short and the emitter's classify fallback fills in.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses as dc
from typing import TYPE_CHECKING

from compiler.evir import nodes as ir
from compiler.common.resolved_type import TypeKind, RefShape, is_move_only_value
from compiler.common.dataclass_fields import fields_of, is_dataclass
from compiler.evir.ir_walker import map_exprs
from compiler.evir import shape_queries as sq
from compiler.evir import arg_ops

if TYPE_CHECKING:
    from ..module import IrModule
    from compiler.common.type_universe import TypeUniverse

_CLONE_DUP_KINDS = (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.VALUE_CLASS, TypeKind.TYPE_PARAM)


def _is_borrow_class(p) -> bool:
    """A plain borrow heap-class/interface param (≈ the emitter's `_is_borrow_class_
    param` / `_cur_borrowed_class_params` membership) — computed from param modes,
    no type_lowering."""
    t = getattr(p, "type", None)
    return bool(
        t is not None
        and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
        and not t.is_wrapper
        and getattr(p, "ref_shape", RefShape.NONE) is RefShape.NONE
        and not getattr(p, "owns", False)
        and not getattr(p, "is_load", False)
        and not getattr(p, "variadic", False)
    )


_ARRAY_KINDS = (
    TypeKind.ARRAY,
    TypeKind.FIXED_ARRAY,
    TypeKind.SSO_ARRAY,
    TypeKind.NDARRAY,
    TypeKind.FIXED_NDARRAY,
)
_MOVE_LVALUE_KINDS = (
    TypeKind.CLASS,
    TypeKind.INTERFACE,
    TypeKind.VALUE_CLASS,
    TypeKind.TYPE_PARAM,
    TypeKind.GROUP,
)
# The kernel classes whose parameters use the HANDLE ABI. A NAME fact the IR can
# read; which C++ shape that implies stays in type_lowering.
_HANDLE_ABI_CLASSES = frozenset({"String", "ByteBuffer"})


def _is_move_lvalue(e, move_params) -> bool:
    """IR-side mirror of the emitter's `_is_move_lvalue` (cxx_emit/emitter/
    reference.py): a move-only OWNING lvalue consumed in a transfer position.
    Everything it reads — node kind, binding, type kind, `is_wrapper`, pipe slot
    kind — is on the IR; the only ambient input is the enclosing method's owning
    param names, which this pass already gathers for `borrowed`."""
    t = getattr(e, "type", None)
    if t is None:
        return False
    if (
        isinstance(e, ir.IrVarRef)
        and e.binding is ir.Binding.PARAM
        and arg_ops.binding_key(e) in move_params
        and t.kind in _ARRAY_KINDS
    ):
        return True
    if t.is_wrapper or (t.kind not in _MOVE_LVALUE_KINDS and not is_move_only_value(t)):
        return False
    if isinstance(e, ir.IrPipeRead):
        return e.slot_kind is ir.PipeSlotKind.SLOT
    if isinstance(e, ir.IrVarRef):
        if e.binding is ir.Binding.LOCAL:
            return True
        if e.binding is ir.Binding.PARAM and arg_ops.binding_key(e) in move_params:
            return True
    return False


def _create_arg_op(arg, p, move_params) -> str:
    """The stamped ownership op for a CREATE argument at resolved INIT param `p`.

    This is the PORTABLE half of what `cxx_emit`'s `_emit_create_arg` used to
    decide on its own — a second backend would otherwise have to re-derive the
    identical rule. The branch ORDER is that function's, one for one; only the
    materialization (`.get()` vs `&` vs `std::move`) stays behind, in
    `_argop_materialize`.

    Returns "" for the residual case, which the emitter still shapes through
    `_emit_call_arg_with_param` — that one is genuinely C++-ABI work.
    """
    pt = getattr(p, "type", None) if p is not None else None
    at = getattr(arg, "type", None)
    owns = bool(getattr(p, "owns", False)) if p is not None else False
    ref_shape = getattr(p, "ref_shape", RefShape.NONE) if p is not None else RefShape.NONE

    # (0) A PLAIN PRIMITIVE PARAM TAKES ITS ARGUMENT BY VALUE (2026-09-23) — the
    #     same arm `_arg_op` stamps first for a method call, and for the same
    #     reason: kind plus param modes decide it, both already on the IR. It was
    #     missing here, so every primitive CREATE argument (~230 in the kernel
    #     alone) fell to the emitter's residual path and was re-derived there.
    #     The ARGUMENT must be primitive too: `resolve_init_params` falls back
    #     to the first same-arity INIT when no overload matches by type, and a
    #     guessed primitive slot must never decide a non-primitive argument.
    if (
        p is not None
        and pt is not None
        and pt.kind is TypeKind.PRIMITIVE
        and at is not None
        and at.kind is TypeKind.PRIMITIVE
        and not owns
        and ref_shape is RefShape.NONE
    ):
        return "PASS"

    # (0b) AN OWNING PRIMITIVE PARAM (#76 Phase 8). Authored code never declares
    #      one — a plain primitive param is a by-value non-owning slot, arm (0). A
    #      template INSTANCE does: substitution keeps the generic's `owns` on
    #      `INIT(V value)` so a blittable argument is still taken by value
    #      (`templates/substitute.py`), and with V = int32 the slot reads as an
    #      owning int32. No arm covered it, so the emitter re-derived MOVE for every
    #      one (354 in monoChainedHashDictionarySmoke alone, fallback census). MOVE
    #      is what `_argop_classify` answers for exactly this shape — stamped here,
    #      so the decision is in the IR. SAME primitive only: the residual path
    #      also applies `_maybe_cast_octet`, which a stamped arg skips; with the
    #      argument already the slot's type that cast is `static_cast<binary>` of a
    #      `binary` — the one text change, a no-op — and a crossing (any other
    #      pair) stays on the residual path, cast and all.
    if (
        p is not None
        and pt is not None
        and pt.kind is TypeKind.PRIMITIVE
        and at is not None
        and at.kind is TypeKind.PRIMITIVE
        and getattr(getattr(at, "decl", None), "name", None)
        == getattr(getattr(pt, "decl", None), "name", None)
        and owns
        and ref_shape is RefShape.NONE
        and isinstance(arg, ir.IrVarRef)
    ):
        return "MOVE"

    # (1) a handle-ABI class param (String/ByteBuffer), plain and non-owning, takes
    #     the borrow pointer — the same bridge a method borrow param takes.
    if (
        pt is not None
        and pt.decl is not None
        and not pt.is_wrapper
        and pt.decl.name in _HANDLE_ABI_CLASSES
        and not owns
        and ref_shape is RefShape.NONE
    ):
        return "BORROW"

    # (2) a REFERENCE param over a CLASS/INTERFACE referent → borrow pointer.
    #
    #     NOT over an ARRAY referent (#339). `.head` PEELS an array to its element
    #     type, so `REFERENCE Widget[]` read as a CLASS referent and took BORROW —
    #     which lowers to `.get()` on an owning handle, and an `_ObjectArray` has no
    #     `get`: `CREATE WidgetCursor(.items)` emitted `this->items.get()`. The
    #     array's borrow is its ADDRESS, which is branch (3). Inside a template the
    #     element is a TYPE_PARAM, the peel lands on no class, and (3) was reached
    #     by luck — so the defect surfaced for a concrete `REFERENCE C[]` param, and
    #     for every `Array[C]` instance monomorphization emits as a concrete class.
    if (
        p is not None
        and ref_shape in (RefShape.IMMUT, RefShape.MUTABLE)
        and not owns
        and pt is not None
    ):
        _head = pt.inner if (pt.kind is TypeKind.REFERENCE and pt.args) else pt
        _hk = getattr(getattr(_head, "head", None), "kind", None)
        if (
            _hk in (TypeKind.CLASS, TypeKind.INTERFACE)
            and getattr(_head, "kind", None) not in _ARRAY_KINDS
        ):
            return "BORROW"

    # (2b) a REFERENCE param over a TYPE PARAMETER → unstamped. It lowers to
    #      `_ev_borrow_t<T>`, a pointer or a value depending on the instantiation,
    #      so no portable op fits; the emitter's classifier bridges it exactly as
    #      it does the same slot on a method call. `CREATE Holder[Widget](w, 1)`
    #      with `INIT(REFERENCE T v, …)` fell to a later rule and handed the
    #      owning handle to a `const Widget*` (param-modes Phase 1).
    if (
        p is not None
        and ref_shape is RefShape.IMMUT
        and not owns
        and pt is not None
        and pt.kind is TypeKind.REFERENCE
        and pt.args
        and getattr(pt.inner, "kind", None) is TypeKind.TYPE_PARAM
    ):
        return ""

    # (3) a REFERENCE param over an ARRAY referent → the address-of bridge, with
    #     two pass-throughs for an argument that is ALREADY a pointer.
    _ref_inner = (
        pt.inner if (pt is not None and pt.kind is TypeKind.REFERENCE and pt.args) else None
    )
    if (
        p is not None
        and ref_shape in (RefShape.IMMUT, RefShape.MUTABLE)
        and not owns
        and _ref_inner is not None
        and _ref_inner.kind in _ARRAY_KINDS
    ):
        if isinstance(arg, (ir.IrAddressOf, ir.IrGetPointee)):
            return "PASS_EXPR"  # already bridged upstream
        if at is not None and at.kind is TypeKind.REFERENCE:
            return "PASS_EXPR"  # already a `const T*`
        return "ADDRESS_OF"

    # (4) a owning param fed by an owning FIELD read transfers the field out.
    if (
        owns
        and isinstance(arg, ir.IrFieldRead)
        and at is not None
        and at.kind in (*_ARRAY_KINDS, TypeKind.CLASS, TypeKind.INTERFACE)
    ):
        return "MOVE_EXPR"

    # (4b) A owning PARAM FED BY AN OWNING ARRAY LOCAL (2026-09-22). `_is_move_lvalue`
    #      mirrors the emitter and its `_MOVE_LVALUE_KINDS` holds CLASS / INTERFACE /
    #      VALUE_CLASS / TYPE_PARAM / GROUP — no array kind — so `CREATE String(out,
    #      out.length)` over `INIT(char32[] origin, int64 length)` fell through
    #      every arm and was left unstamped for the emitter's residual path to shape.
    #
    #      The emitter's answer there is `make_ev_unique<String>(std::move(out), ...)`,
    #      which is MOVE_EXPR by another route: the ownership of `out` LEAVES. Leaving
    #      it unstamped means the fact is decided in the C++ backend and nowhere else —
    #      so a second backend re-derives it, and `verify/drop_audit.py` cannot tell a
    #      transfer from a leak. It read the kernel's `String.concat`, `toUpper`,
    #      `substring` and nine more as `droppable_never_dropped`, which is the shape
    #      of a LEAK under LLVM, where there is no destructor to cover it.
    #
    #      Everything needed is already on the node: an `IrVarRef`, `Binding.LOCAL`,
    #      an array type kind, and a param whose `owns` is set.
    #      `is_wrapper` is NOT part of the test, and that is the trap: every array
    #      kind IS a wrapper (`_WRAPPER_KINDS` holds all five array kinds plus
    #      OPTIONAL and REFERENCE), so `_is_move_lvalue`'s `t.is_wrapper -> False`
    #      is exactly what excludes arrays. Copying that guard here made this
    #      branch unreachable for the only shape it exists to catch. The kind test
    #      alone is the right one: a `REFERENCE T[]` argument has kind REFERENCE
    #      and is filtered by branch (3) above.
    if (
        owns
        and isinstance(arg, ir.IrVarRef)
        and arg.binding is ir.Binding.LOCAL
        and at is not None
        and at.kind in _ARRAY_KINDS
    ):
        return "MOVE_EXPR"

    # (5) any other move-only owning lvalue transfers ONLY into a by-value slot;
    #     a concrete-class INIT param binds by const-ref, so it passes by name.
    #
    #     A BARE, non-owning TYPE_PARAM slot is not a by-value slot either (#340).
    #     Since gh #151 it is a read-only borrow (`_ev_borrow_t<T>`), and `_arg_op`
    #     leaves it unstamped for the emitter to materialize the borrow. This arm
    #     still counted it as by-value and stamped MOVE_EXPR, so
    #     `CREATE Holder[Widget](w, 1)` against `INIT(T v, int32 start)` emitted
    #     `std::move(w)` into the borrow and clang found no constructor. Same
    #     answer as the method-call twin: leave it unstamped.
    if _is_move_lvalue(arg, move_params):
        if (
            p is not None
            and not owns
            and pt is not None
            and pt.kind is TypeKind.TYPE_PARAM
            and ref_shape is RefShape.NONE
        ):
            return ""  # bare T: a borrow, emitter materializes
        if p is None or owns or not isinstance(arg, ir.IrVarRef):
            return "MOVE_EXPR"
        return "PASS_CALLARG"  # concrete-class const-ref slot

    return ""


def _arg_op(arg, p, borrowed) -> str:
    """The stamped ownership op for `arg` at resolved param `p` (or "" = unstamped,
    emitter decides). Mirrors `_argop_classify`'s branch ORDER for the portable ops;
    only IrVarRef args reach a stampable op (ADOPT is a call arg, BORROW/DEREF are
    C++-ABI materialization)."""
    pt = getattr(p, "type", None) if p is not None else None

    # A PLAIN PRIMITIVE PARAM TAKES ITS ARGUMENT BY VALUE, ALWAYS (2026-09-17).
    #
    # Stamped FIRST and for ANY argument shape, not only an IrVarRef: a primitive
    # slot that does not own, not by-ref and not REFERENCE has exactly one answer,
    # and it needs no C++ knowledge to reach — kind plus param modes, both on the
    # IR. That makes it the portable half of the call-argument decision, and it
    # is by far the larger half: of 2,222 re-derivations over the kernel, 1,651
    # (74%) were this shape, and the emitter classified EVERY one of them PASS.
    #
    # The rest of `_argop_classify` cannot follow yet. Its branch conditions ask
    # `type_lowering.param_is_borrow_target`, which lowers the param to C++ and
    # string-matches for `_ev_borrow_t<` or `*` — an irreducibly C++ question. To
    # move those upstream, "is this param a borrow target" has to become an IR
    # fact stamped on IrParam rather than a property deduced from emitted text.
    if (
        p is not None
        and pt is not None
        and pt.kind is TypeKind.PRIMITIVE
        and not getattr(p, "owns", False)
        and getattr(p, "ref_shape", RefShape.NONE) is RefShape.NONE
    ):
        # An Array-wrapper subscript (`h.tags[0]` on an `Array[int64]`) is a pipe-XOR
        # `subscript()` whose value is its success slot, read as an assignment reads
        # it (`stmt_assign`, gh #356). Passing the tuple itself reached clang.
        if sq.is_array_subscript(arg):
            return "DEREF_SLOT"
        return "PASS"

    if p is None or not isinstance(arg, ir.IrVarRef):
        return ""
    at = getattr(arg, "type", None)
    owns = bool(getattr(p, "owns", False))
    if pt is not None and pt.kind is TypeKind.TYPE_PARAM:
        base = arg_ops.binding_key(arg)
        # gh #151 — a BARE, non-owning type-param param is a read-only BORROW now
        # (`_ev_borrow_t<K>`), not a by-value owning slot. So none of the three
        # copying ops below applies: there is nothing to duplicate INTO. Leave it
        # unstamped and let the emitter materialize the borrow (BORROW / BORROW_OF),
        # which is the C++-ABI half this pass deliberately does not own.
        #
        # This is the stamp that made `insertCopy(k, q)` emit `_ev_duplicate(q)`
        # while the slot wanted `const Payload*` — and, before the ABI change, the
        # call-site half of the *Copy DOUBLE clone (the callee cloned again).
        if not owns:
            return ""
        # CLONE_BORROWED: a borrowed-class-param arg is cloned, never moved.
        if (
            base in borrowed
            and at is not None
            and not at.is_wrapper
            and at.decl is not None
            and at.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
        ):
            return "CLONE_BORROWED"
        # DUPLICATE: an owning local/param (not move) deep-copied into the by-value slot.
        if (
            not owns
            and arg.binding in (ir.Binding.LOCAL, ir.Binding.PARAM)
            and at is not None
            and at.decl is not None
            and at.kind in _CLONE_DUP_KINDS
        ):
            return "DUPLICATE"
        # CLONE_REF: a REFERENCE-T (borrowed referent, not move) cloned into the slot.
        if (
            not owns
            and at is not None
            and at.kind is TypeKind.REFERENCE
            and at.inner is not None
            and not at.inner.is_wrapper
            and at.inner.decl is not None
            and at.inner.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
        ):
            return "CLONE_REF"
        # MOVE: a type-param owns slot with a non-borrowed owning arg.
        if owns:
            return "MOVE"
        return ""
    # A CONCRETE-class owns param: unambiguous MOVE (BORROW/DEREF need not-move).
    if owns:
        return "MOVE"
    return ""


_SUBSTRATE_RECV_KINDS = (
    TypeKind.ARRAY,
    TypeKind.FIXED_ARRAY,
    TypeKind.SSO_ARRAY,
    TypeKind.NDARRAY,
    TypeKind.FIXED_NDARRAY,
)


def _substrate_recv(node) -> bool:
    """A call on an array (the value-array substrate, a REFERENCE to one peeled):
    its arguments are always passed as they are."""
    t = getattr(getattr(node, "recv", None), "type", None)
    if t is not None and t.kind is TypeKind.REFERENCE and t.args:
        t = t.inner
    if t is not None and t.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.NDARRAY):
        return False  # NativeArray's / NativeNdArray's own methods: ordinary arguments (§19.2)
    return t is not None and t.kind in _SUBSTRATE_RECV_KINDS


def _body_names(body) -> frozenset:
    """Names a body binds as VALUE REFERENCES beyond its parameters: each RECOVER's
    bound error, and `currentTask` inside a PARALLEL block."""
    out: set = set()

    def visit(n):
        if isinstance(n, ir.IrRecover):
            out.add(n.bind_name)
        elif isinstance(n, ir.IrParallel):
            out.add("currentTask")
        for c in _children(n):
            visit(c)

    for st in body or ():
        visit(st)
    return frozenset(out)


def _children(n):
    if isinstance(n, (tuple, list)):
        return n
    if not is_dataclass(n):
        return ()
    return tuple(
        v
        for f in fields_of(n)
        if f.name != "span"
        for v in (
            (getattr(n, f.name),)
            if not isinstance(getattr(n, f.name), (tuple, list))
            else getattr(n, f.name)
        )
        if is_dataclass(v) or isinstance(v, (tuple, list))
    )


def _stamp_borrow_slots(m, u):
    """Record `IrParam.borrow_slot` on each parameter of a method or INIT."""
    params = getattr(m, "params", None)
    if not params:
        return m
    new = tuple(
        dc.replace(p, borrow_slot=arg_ops.param_is_borrow_slot(p, u))
        if arg_ops.param_is_borrow_slot(p, u) != p.borrow_slot
        else p
        for p in params
    )
    return dc.replace(m, params=new) if new != params else m


def stamp_param_borrow_slots(root: "IrModule", u: "TypeUniverse") -> "IrModule":
    classes = tuple(
        dc.replace(
            c,
            init=(_stamp_borrow_slots(c.init, u) if c.init is not None else None),
            extra_inits=tuple(_stamp_borrow_slots(ii, u) for ii in c.extra_inits),
            methods=tuple(_stamp_borrow_slots(m, u) for m in c.methods),
        )
        for c in root.classes
    )
    root = dc.replace(root, classes=classes)
    if getattr(root, "interfaces", None):
        root = dc.replace(
            root,
            interfaces=tuple(
                dc.replace(i, methods=tuple(_stamp_borrow_slots(m, u) for m in i.methods))
                for i in root.interfaces
            ),
        )
    if getattr(root, "namespaces", None):
        root = dc.replace(
            root,
            namespaces=tuple(
                dc.replace(ns, methods=tuple(_stamp_borrow_slots(m, u) for m in ns.methods))
                for ns in root.namespaces
            ),
        )
    if getattr(root, "conversions", None):

        def stamp_op(op):
            fp = op.from_param
            slot = arg_ops.param_is_borrow_slot(fp, u)
            return (
                dc.replace(op, from_param=dc.replace(fp, borrow_slot=slot))
                if slot != fp.borrow_slot
                else op
            )

        root = dc.replace(
            root,
            conversions=tuple(
                dc.replace(
                    cv,
                    operators=tuple(stamp_op(op) for op in cv.operators),
                    helpers=tuple(_stamp_borrow_slots(m, u) for m in cv.helpers),
                )
                for cv in root.conversions
            ),
        )
    return root


def normalize_arg_ops(root: "IrModule", deps, u: "TypeUniverse") -> "IrModule":
    """Stamp `IrCall.arg_ops` with the portable ownership op per arg, per enclosing
    method (for its borrowed-class-param set). Runs AFTER the arg-wrapping passes so
    an ownership arg is still the bare node those passes never touch."""
    root = stamp_param_borrow_slots(root, u)
    idx = sq.index_methods((root, *(deps or ())))

    def is_borrow_target(p):
        return arg_ops.param_is_borrow_slot(p, u)

    def classified(arg, p, ctx, *, borrow_ptr=True) -> str:
        # THE DECISION THE EMITTER USED TO RE-DERIVE (`_argop_classify`, now
        # `arg_ops.classify`). Asked only where the arms above left the argument
        # blank; "" when it abstains (a WHEN-bound adoption only the emitter sees).
        cb, rv = ctx
        return (
            arg_ops.classify(
                arg,
                p,
                borrowed=cb,
                ref_vars=rv,
                is_borrow_target=is_borrow_target,
                borrow_ptr=borrow_ptr,
                adopt=None,
            )
            or ""
        )

    def stamp_call(node, borrowed, moves=frozenset(), ctx=(frozenset(), frozenset())):
        # CREATE ARGUMENTS ARE STAMPED TOO (2026-09-17). `IrCreate.arg_ops` has
        # always existed beside `IrCall.arg_ops` and nothing ever filled it, so
        # every CREATE argument's ownership op was decided in the C++ backend.
        # That is a PORTABLE decision sitting in one emitter: a second backend
        # would have to re-derive the same rule from scratch. Stamping it here
        # puts it in the IR, where both backends read it instead.
        if isinstance(node, ir.IrCreate):
            if not node.args or node.arg_ops:
                return node
            # AN UNRESOLVED INIT STILL CLASSIFIES. A STRUCT has no indexed
            # INIT, so `resolve_init_params` returns None — and the legacy
            # emitter path handled exactly that by calling `_emit_create_arg(a,
            # None)`, where the move-only-lvalue branch still fires and emits the
            # transfer. Bailing here instead dropped `std::move` from every
            # struct construction (`ExternalDep(...)`, `NativeDep(...)`,
            # `Resolution(...)` in epm), which clang caught as a call to the
            # deleted copy constructor of `_ev_unique<String>`.
            params = sq.resolve_init_params(node, idx) or ()
            is_struct = u.is_struct(node.cls)
            ops = []
            changed = False
            for i, arg in enumerate(node.args):
                p = params[i] if i < len(params) else None
                op = _create_arg_op(arg, p, moves)
                if not op and (p is not None or is_struct):
                    # The emitter's residual CREATE path classifies with
                    # borrow_ptr=False. Only PASS is stamped from it: PASS rides
                    # that same residual path, every other op would bypass it.
                    # A STRUCT has no INIT, so `p` is None for every one of its
                    # arguments — and the emitter classifies it against None too,
                    # so stamping that answer here is the same decision, made once.
                    # Every `IDENTITY(T)` is built of STRUCTs (Identity /
                    # IdentityField / IdentityMethod / IdentityParameter), and each
                    # AUTO reconstruct reads one; DataNode is a STRUCT as well.
                    op = "PASS" if classified(arg, p, ctx, borrow_ptr=False) == "PASS" else ""
                changed = changed or bool(op)
                ops.append(op)
            return dc.replace(node, arg_ops=tuple(ops)) if changed else node
        if not isinstance(node, ir.IrCall) or not node.args or node.arg_ops:
            return node
        params = sq.resolve_params(node.callee, idx)
        if params is None:
            # A LAMBDA invocation has no declared parameters, and its kind says
            # so: each argument is classified against none, as the emitter did.
            if node.kind is not ir.CallKind.LAMBDA:
                return node
            ops_l = tuple(classified(a, None, ctx) for a in node.args)
            return dc.replace(node, arg_ops=ops_l) if any(ops_l) else node
        substrate = _substrate_recv(node)
        ops = []
        changed = False
        for i, arg in enumerate(node.args):
            if i < len(params):
                p = params[i]
            elif params and params[-1].variadic:
                p = params[-1]
            else:
                p = None
            op = _arg_op(arg, p, borrowed)
            if substrate and op in ("", "ADDRESS_OF"):
                op = "PASS"  # an array receiver takes its arguments as they are
            elif not op and p is not None:
                op = classified(arg, p, ctx)
            changed = changed or bool(op)
            ops.append(op)
        return dc.replace(node, arg_ops=tuple(ops)) if changed else node

    def walk(body, borrowed, moves=frozenset(), ctx=(frozenset(), frozenset())):
        if not body:
            return body
        fn = lambda n: stamp_call(n, borrowed, moves, ctx)
        return tuple(map_exprs(s, fn) for s in body)

    def map_method(m):
        body = getattr(m, "body", None)
        if body is None:
            return m
        borrowed = frozenset(
            p.name for p in (getattr(m, "params", None) or ()) if _is_borrow_class(p)
        )
        moves = frozenset(
            p.name for p in (getattr(m, "params", None) or ()) if getattr(p, "owns", False)
        )
        cb, rv = arg_ops.body_param_sets(getattr(m, "params", None))
        ctx = (cb, rv | _body_names(body))
        return dc.replace(m, body=walk(body, borrowed, moves, ctx))

    new_classes = []
    for c in root.classes:
        new_classes.append(
            dc.replace(
                c,
                init=(map_method(c.init) if c.init is not None else None),
                extra_inits=tuple(map_method(ii) for ii in c.extra_inits),
                methods=tuple(map_method(m) for m in c.methods),
                cleanup=walk(c.cleanup, frozenset()),
            )
        )
    root = dc.replace(root, classes=tuple(new_classes))
    if getattr(root, "namespaces", None):
        new_ns = tuple(
            dc.replace(ns, methods=tuple(map_method(m) for m in ns.methods))
            for ns in root.namespaces
        )
        root = dc.replace(root, namespaces=new_ns)
    # CONVERSIONS bodies too: an operator is emitted as a method whose one
    # parameter is `from_param`, and a helper is a method. Left out, every call
    # inside a conversion was decided by the emitter alone.
    if getattr(root, "conversions", None):

        def map_op(op):
            borrowed = (
                frozenset((op.from_param.name,)) if _is_borrow_class(op.from_param) else frozenset()
            )
            moves = (
                frozenset((op.from_param.name,))
                if getattr(op.from_param, "owns", False)
                else frozenset()
            )
            cb, rv = arg_ops.body_param_sets((op.from_param,))
            return dc.replace(
                op, body=walk(op.body, borrowed, moves, (cb, rv | _body_names(op.body)))
            )

        root = dc.replace(
            root,
            conversions=tuple(
                dc.replace(
                    cv,
                    operators=tuple(map_op(op) for op in cv.operators),
                    helpers=tuple(map_method(m) for m in cv.helpers),
                )
                for cv in root.conversions
            ),
        )
    return root
