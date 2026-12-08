# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/lower_stmt.py — StmtLoweringMixin — statement lowering (assign family, the loop zoo, match, control flow, pipe desugars).
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import dataclasses

from compiler.common import primitives
from compiler.common.pipe_shapes import pipe_slots_of, pipe_cond_leaf, pipe_cond_negated
from compiler.common.ast_nodes import TypeRef as _AstTypeRef
from compiler.common.type_reading import head_name

from compiler.common.resolved_type import (
    ResolvedType,
    TypeId,
    TypeKind,
    RefShape,
    ValueShape,
    LANGUAGE_MODULE,
)
from .. import nodes as ir
from compiler.evir.facts import MethodId
from compiler.evir.ir_walker import iter_nodes
from compiler.evir.shape_queries import is_owning_handle

from .support import _ASSIGN_KIND, _STATUS_KIND, _match_subject_kind, _span
from .index_guards import grows
from compiler.common.type_resolution import resolve_typeref
from compiler.evir.value_shape import param_value_shape

from typing import TYPE_CHECKING
from compiler.common.supertype_edges import class_parent_ref, qualified_edge_name

if TYPE_CHECKING:
    # Type-only base so mypy resolves the cross-mixin `self.*` surface this mixin
    # shares with its siblings via the composed `_Builder` (see _surface.py).
    # Runtime base stays `object` — MRO/behaviour/emit byte-identical.
    from ._surface import _BuilderSurface

    _MixinBase = _BuilderSurface
else:
    _MixinBase = object


def _chain_root_binding(lvalue) -> "ir.Binding":
    """The binding of the name an indexed-field LHS (`arr[i].f = v`) is rooted at,
    read off the lvalue `lower_expr` already resolved rather than resolved again:
    the root `IrVarRef` carries the answer `_resolve_varref` gave it, and a root of
    `IrSelf` is a field of this object."""
    node = lvalue
    while getattr(node, "obj", None) is not None:
        node = node.obj
    if isinstance(node, ir.IrSelf):
        return ir.Binding.SELF_FIELD
    return getattr(node, "binding", ir.Binding.LOCAL)


def _is_place(e) -> bool:
    """A plain place — a local, a parameter, SELF or a field path over one — which
    can be read again with no effect, so a loop over it need not bind it."""
    while isinstance(e, ir.IrFieldRead):
        e = e.obj
    return isinstance(e, (ir.IrVarRef, ir.IrSelf))


class StmtLoweringMixin(_MixinBase):
    def _lower_block(self, stmts) -> tuple:
        """Lower a block, scoping its locals (VarDecls register into _scope; the
        pre-block scope is restored afterward so branch/loop-local names don't
        leak — Phase-1 parity)."""
        saved = dict(self._scope)
        # `_ref_locals` / `_flipped_locals` are BLOCK-SCOPED too. They were not, and
        # a `=@` reference local leaked its BORROW stamp onto a later owning local
        # of the same name in an enclosing scope — `HashBucket.insert` declares
        # `MUTABLE REFERENCE ... node =@ .data[j]` in a nested block, then an owning
        # `CollisionNode node := CREATE ...` after it, and the second `node` was
        # still marked a borrow. That produced `insertAt(i, (*node))` against a
        # `CollisionNode&&` slot. Latent for as long as those calls were invisible
        # to the deref pass; CallKind made them visible, which is the point of it.
        saved_refs = set(self._ref_locals)
        saved_flips = set(self._flipped_locals)
        self._scope_frames.append([])  # innermost lexical frame (SNAPSHOT render order)
        out = self._flat(self.lower_stmt(s) for s in (stmts or []))
        self._scope_frames.pop()
        self._scope = saved
        self._ref_locals = saved_refs
        self._flipped_locals = saved_flips
        return out

    @staticmethod
    def _flat(stmts) -> tuple:
        """The statements in order, a statement that lowers to several (a fixed array
        declared from a value: the cells, then the copy into them) spliced in place."""
        out: list = []
        for st in stmts:
            out.extend(st if isinstance(st, tuple) else (st,))
        return tuple(out)

    def _copy_into_fixed(self, value, dest, span):
        """`value` copied into the fixed N-D array `dest` (an lvalue): the native array's
        `copyInto` from the value — a runtime array, or a view of a fixed one — into a
        view of `dest`'s cells (Brian, 2026-11-05). None when the value needs no copy or
        this program carries no NativeNdArray instance for it."""
        from compiler.common.resolved_type import VOID

        ft = self._fixed_array_type(getattr(dest, "type", None))
        if ft is None or ft.kind is not TypeKind.FIXED_NDARRAY:
            return None
        if isinstance(value, (ir.IrNdAlloc, ir.IrEmpty)) or value is None:
            return None
        owner = self._native_array_owner(self._runtime_form(ft))
        if owner is None:
            return None
        if (
            isinstance(value, ir.IrCall)
            and value.callee.name == "clone"
            and not value.args
            and isinstance(value.recv, ir.IrArrayView)
        ):
            src = value.recv  # `a->clone()`: copy from `a`'s view directly
        elif self._fixed_array_type(getattr(value, "type", None)) is not None:
            src = self._array_view(value)  # `b := a`, `DUPLICATE a`: from `a`'s view
        else:
            src = value  # a runtime result (`p * q`)
        into = self._array_view(dest, mutable=True)
        return ir.IrExprStmt(
            expr=ir.IrCall(
                recv=src,
                kind=ir.CallKind.INSTANCE,
                callee=self.method_id(owner, "copyInto", (into.type,)),
                args=(into,),
                type=VOID,
                span=span,
            ),
            span=span,
        )

    # assignment family ------------------------------------------------------
    def _lower_VarDecl(self, s) -> "ir.IrLet | tuple":
        t = resolve_typeref(
            s.type, self.u, type_params=self._type_params, const_owner=self._const_owner
        )
        if s.init is not None:
            init = self.lower_expr(s.init, t)
        elif t.kind in (TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY):
            init = self._nd_construct(s.type, t, _span(s))  # #31 implicit ND construction
        else:
            init = ir.IrEmpty(type=t, span=_span(s))  # the implicit default init IS the declaration
        self._scope[s.name] = t  # bind for the rest of the block
        if self._scope_frames:
            self._scope_frames[-1].append(s.name)  # record in the current frame (declaration order)
        # A fixed `T[M,N]` declared from a value: its cells, every one zero, then the
        # value copied into them (C's array of cells has no copy-initialization).
        if (
            s.init is not None
            and t.kind is TypeKind.FIXED_NDARRAY
            and not isinstance(init, (ir.IrNdAlloc, ir.IrEmpty))
        ):
            _dest = ir.IrVarRef(name=s.name, binding=ir.Binding.LOCAL, type=t, span=_span(s))
            _copy = self._copy_into_fixed(init, _dest, _span(s))
            if _copy is not None:
                return (
                    ir.IrLet(
                        name=s.name,
                        type=t,
                        init=self._nd_construct(s.type, t, _span(s)),
                        kind=_ASSIGN_KIND[s.op],
                        span=_span(s),
                    ),
                    _copy,
                )
        return ir.IrLet(
            name=s.name,
            type=t,
            init=init,
            kind=_ASSIGN_KIND[s.op],
            is_constant=getattr(s, "is_constant", False),
            is_move=getattr(s, "is_move", False),
            recover=self._is_recovery_downcast(t, getattr(init, "type", None)),
            span=_span(s),
        )

    def _is_recovery_downcast(self, target, init_t) -> bool:
        """True iff binding `init_t`-typed value into a `target`-class binding is
        a concrete-type RECOVERY downcast — `target` is a proper subtype of
        `init_t`. Covers BOTH the move recovery (`C z := a`, Phase 3a) and the
        REFERENCE recovery (`REFERENCE C r =@ a`, Phase 3b): an IMMUT/MUTABLE
        REFERENCE target is unwrapped to its referent, and a reference-typed
        source likewise, so a borrow-downcast is detected the same way. By
        build_ir time the recovery SHAPE is marked; the flow-sensitive verify pass
        proves it legal (or fires E2126/E2127) — this is a pure lowering choice:
        class-from-interface is unambiguous by kind; class-from-class needs the
        EXTENDS chain. The emitter turns a True here into a `static_cast` (on the
        released owning handle for a move, on the borrowed pointer for a ref)."""
        if (
            target is not None
            and target.kind is TypeKind.REFERENCE
            and target.ref_shape in (RefShape.IMMUT, RefShape.MUTABLE)
        ):
            target = target.inner  # REFERENCE C  →  referent C
        if (
            init_t is not None
            and init_t.kind is TypeKind.REFERENCE
            and init_t.ref_shape in (RefShape.IMMUT, RefShape.MUTABLE)
        ):
            init_t = init_t.inner  # source may itself be a borrow
        if (
            target is None
            or init_t is None
            or target.kind is not TypeKind.CLASS
            or target.decl is None
            or init_t.decl is None
            or target.decl == init_t.decl
        ):
            return False
        if init_t.kind is TypeKind.INTERFACE:
            return True  # class ← interface (narrowing)
        if init_t.kind is TypeKind.CLASS:
            return self._class_extends_to(target.decl, init_t.decl)
        return False

    def _class_extends_to(self, sub_id, anc_id) -> bool:
        """True iff class `sub_id` extends `anc_id` transitively (cycle-safe),
        via the universe's ClassInfo.extends chain."""
        seen: set = set()
        cur = sub_id
        while cur is not None and cur not in seen:
            seen.add(cur)
            ci = self.u.classes.get(cur)
            if ci is None:
                return False
            if ci.extends == anc_id:
                return True
            cur = ci.extends
        return False

    def _nd_construct(self, tref, t, span):
        """#31 implicit dense N-D construction for a `float64[m,n]` / `float64[3,4]`
        declaration with no explicit init. Runtime extents come from the TypeRef's
        nd_dim_exprs (lowered); the fixed form's extents are the literal dims on the
        resolved type."""
        exprs = getattr(tref, "nd_dim_exprs", None) or []
        if exprs:  # runtime `float64[m,n]`
            dims = tuple(self.lower_expr(d) for d in exprs)
        elif t.dims and all(d.value is not None for d in t.dims):  # fixed `float64[3,4]`
            dims = tuple(
                ir.IrIntLit(
                    value=d.value,
                    type=self._lit("int64"),  # N-D extents are int64
                    span=span,
                )
                for d in t.dims
            )
        else:  # spine `float64[,]` local → empty
            dims = ()
        return ir.IrNdAlloc(dims=dims, type=t, span=span)

    def _lower_AssignStmt(self, s):
        # L-8 OWNING→HANDLE mode flip: `x =@ source` where `x` is currently an
        # OWNING class local re-declares a fresh borrowed-handle local `x__h`
        # (raw T*); later reads are stamped `flipped_handle` via _flipped_locals. The owning
        # unique_ptr drops at scope exit. emit/emitter.py:5497 (assign-handle-flip).
        if s.op == "=@" and not (s.chain or []):
            cur_t = self._scope.get(s.name)
            if (
                cur_t is not None
                and cur_t.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS)
                and s.name not in self._flipped_locals
            ):
                val = self.lower_expr(s.expr, cur_t)
                ref_t = (
                    val.type
                    if (val.type is not None and val.type.kind is TypeKind.REFERENCE)
                    else cur_t
                )
                self._flipped_locals.add(s.name)
                self._ref_locals.add(s.name)  # #48: borrowed raw T* (BORROW subject)
                self._scope[s.name] = ref_t  # now a borrowed handle
                return ir.IrLet(
                    name=s.name,
                    type=ref_t,
                    init=val,
                    kind=ir.AssignKind.REFBIND,
                    flipped_handle=True,
                    span=_span(s),
                )
        # Thread the LHS local's type as the RHS slot context so a context-typed
        # sentinel (NONE/EMPTY) resolves.
        chain = tuple(s.chain or [])
        ctx = None if chain else self._scope.get(s.name)
        # The destination's binding, from the resolver every READ of a name goes
        # through. The chained base used to hard-code LOCAL, so `p.x = v` through a
        # PARAMETER was labelled a local on the one node that names its root.
        bind, bind_owner, _bind_t = self._resolve_varref(s.name)
        lhs_chain = (
            self._build_lhs_chain(
                ir.IrVarRef(
                    name=s.name,
                    binding=bind,
                    owner=bind_owner,
                    type=self._scope.get(s.name),
                    span=_span(s),
                ),
                chain,
            )
            if chain
            else None
        )
        # The destination type: `ctx` for the bare-name form, the tip of the
        # crystallized chain for `a.b.c = v`. Already computed above; stamped
        # rather than dropped (see IrAssign.target_type).
        tgt_t = getattr(lhs_chain, "type", None) if chain else ctx
        # A whole-array value into a fixed `T[M,N]` local: copied into its cells.
        if not chain and tgt_t is not None and tgt_t.kind is TypeKind.FIXED_NDARRAY:
            _dest = ir.IrVarRef(
                name=s.name, binding=bind, owner=bind_owner, type=tgt_t, span=_span(s)
            )
            _copy = self._copy_into_fixed(self.lower_expr(s.expr, None), _dest, _span(s))
            if _copy is not None:
                return _copy
        in_place = self._owning_union_arm_write(lhs_chain, s)
        return ir.IrAssign(
            name=s.name,
            self_root=False,
            chain=chain,
            value=self.lower_expr(s.expr, self._arm_value_ctx(ctx, tgt_t, chain, s)),
            kind=_ASSIGN_KIND[s.op],
            lhs_chain=lhs_chain,
            target_type=tgt_t,
            binding=bind,
            is_move=getattr(s, "is_move", False),
            init_in_place=in_place,
            span=_span(s),
        )

    def _lower_SelfAssignStmt(self, s):
        # As _lower_AssignStmt, but the LHS is a SELF field (`.next = NONE` in an
        # INIT → NONE types as the field's declared class type).
        chain = tuple(s.chain or [])
        ctx = None if chain else self._fields.get(s.field)
        lhs_chain = (
            self._build_lhs_chain(
                ir.IrFieldRead(
                    obj=ir.IrSelf(type=self._self_type, span=_span(s)),
                    field=s.field,
                    type=self._fields.get(s.field),
                    span=_span(s),
                ),
                chain,
            )
            if chain
            else None
        )
        tgt_t = getattr(lhs_chain, "type", None) if chain else ctx
        in_place = self._owning_union_arm_write(lhs_chain, s)
        value = self.lower_expr(s.expr, self._arm_value_ctx(ctx, tgt_t, chain, s))
        recover = (
            not chain
            and s.op == ":="
            and self._is_recovery_downcast(tgt_t, getattr(value, "type", None))
        )
        return ir.IrAssign(
            name=s.field,
            self_root=True,
            chain=chain,
            recover=recover,
            value=value,
            kind=_ASSIGN_KIND[s.op],
            lhs_chain=lhs_chain,
            target_type=tgt_t,
            binding=ir.Binding.SELF_FIELD,
            is_move=getattr(s, "is_move", False),
            init_in_place=in_place,
            span=_span(s),
        )

    def _owning_union_arm_write(self, lhs_chain, s) -> bool:
        """`init_in_place` for a write to an owning UNION arm (see IrAssign):
        the chain's last link reads an owning arm of a union, the op writes a value
        (`=` / `:=`), and the value is not `EMPTY` — a release drops the live arm."""
        if (
            lhs_chain is None
            or not isinstance(lhs_chain, ir.IrFieldRead)
            or s.op not in ("=", ":=")
            or type(s.expr).__name__ == "NoneLit"
        ):
            return False
        ut = getattr(lhs_chain.obj, "type", None)
        if ut is None or ut.decl is None:
            return False
        return lhs_chain.field in self._union_owning_arms.get(ut.decl.name, ())

    def _arm_value_ctx(self, ctx, tgt_t, chain, s):
        """The slot type the RHS lowers against. A chained `EMPTY` takes the
        chain's tip — `.store.obj = EMPTY` is the owning arm's absence, not an
        untyped `std::nullopt`."""
        if chain and type(s.expr).__name__ == "NoneLit":
            return tgt_t
        return ctx

    def _build_lhs_chain(self, base, segments):
        """Crystallize a chained-LHS path (`base.seg0.seg1…`) into a typed
        IrFieldRead chain so the emitter derives each link's `.`/`->` from the
        intermediate's type (mirrors bin reconstructing a FieldAccess chain)."""
        cur = base
        for seg in segments:
            head = cur.type.head if cur.type is not None else None
            cn = head.decl.name if (head is not None and head.decl is not None) else None
            ft = self._field_type_in_chain(cn, seg) if cn else None
            cur = ir.IrFieldRead(obj=cur, field=seg, type=ft, span=base.span)
        return cur

    def _lower_IndexedAssignStmt(self, s):
        # `arr[i].field[.field…] <op> rhs` — a FieldAccess-terminated target is a
        # FIELD STORE rooted at an indexed cell (a STRUCT / VALUE CLASS element in
        # a value array), NOT a cell store. Lower to the field-store IrAssign path
        # so it inherits every move/clone carve-out from `obj.field <op> rhs`
        # (_s_IrAssign) — only the lhs_chain base differs (IrIndex vs IrVarRef).
        # self_root stays False (parity with the LOCAL object-field path): the
        # written field belongs to the element type, not to *this, so the
        # self-field-name carve-outs must not apply. A plain IndexExpr /
        # MultiIndexExpr target is the ordinary cell store below.
        if type(s.target).__name__ == "FieldAccess":
            lvalue = self.lower_expr(s.target)  # crystallized IrField over IrIndex
            chain: list[str] = []
            node = s.target
            while type(node).__name__ == "FieldAccess":
                chain.append(node.field)
                node = node.obj
            chain.reverse()
            base = node
            while type(base).__name__ in ("IndexExpr", "MultiIndexExpr", "FieldAccess"):
                base = base.obj
            name = getattr(base, "name", "") or (chain[0] if chain else "")
            ctx = getattr(lvalue, "type", None)
            return ir.IrAssign(
                name=name,
                self_root=False,
                chain=tuple(chain),
                value=self.lower_expr(s.expr, ctx),
                kind=_ASSIGN_KIND[s.op],
                lhs_chain=lvalue,
                target_type=ctx,
                binding=_chain_root_binding(lvalue),
                is_move=getattr(s, "is_move", False),
                span=_span(s),
            )
        target = self.lower_expr(s.target)  # an IrIndex
        # C3-fill: the analyzer proved this `dst[dst.length] = e` writes slot `i`
        # of storage CREATE(n) reserved — the target is that proven cell, at the loop
        # variable, written with no grow.
        if (
            getattr(s, "fill_index", None) is not None
            and isinstance(target, ir.IrIndex)
            and grows(target.obj.type)
        ):
            target = ir.IrProvenWriteAt(
                obj=target.obj,
                index=self.lower_expr(s.fill_index),
                type=target.type,
                span=target.span,
            )
        elif (
            isinstance(target, ir.IrIndex)
            and isinstance(target.index, ir.IrIndexGuard)
            and grows(target.obj.type)
        ):
            # #19: the growing write `a[i] = v` may pass the length, so its coordinate
            # is checked only for `i >= 0`; the node does the rest (§19.2, LOCKED).
            target = dataclasses.replace(
                target, index=dataclasses.replace(target.index, check=ir.GuardCheck.NON_NEGATIVE)
            )
        # The ELEMENT type is the value's context, exactly as the self-field
        # chain path above passes `ctx`. Without it a contextually-typed literal
        # on the right — `arr[i] = EMPTY` is the one that bites — reaches
        # `lower_expr` with nothing to resolve against and dies as
        # `IrBuildError: unresolved type for NoneLit`, which is a crash rather
        # than a diagnostic. An already-typed RHS is unaffected: `lower_expr`
        # only consults ctx when the node has no type of its own.
        return ir.IrIndexAssign(
            target=target,
            value=self.lower_expr(s.expr, getattr(target, "type", None)),
            kind=_ASSIGN_KIND[s.op],
            target_type=getattr(target, "type", None),
            is_move=getattr(s, "is_move", False),
            span=_span(s),
        )

    def _lower_MultiAssignStmt(self, s):
        rhs = self.lower_expr(s.rhs)
        # D1: `a, b =@ f()` binds each slot as a non-owning reference. Thread the
        # multi-assign operator so IrMultiSlot.is_reference survives lowering
        # (previously dropped → a multi-return `=@` looked like a value bind).
        is_ref = getattr(s, "op", ":=") == "=@"

        def _slot(name, type_, *, is_existing):
            """`$?` is a DISCARD, not an `existing` local — it declares nothing and has
            no type. Routing it through the existing-kind made `_scope.get("$?")` return
            None silently, and left the emitter matching on the magic string."""
            if name == "$?":  # the parser's DISCARD lexeme
                return ir.IrMultiSlot(name=name, type=None, is_discard=True)
            return ir.IrMultiSlot(
                name=name, type=type_, is_existing=is_existing, is_reference=is_ref
            )

        # The first slot's type: none for a `$?` discard; the local's own type for
        # an EXISTING name (`q, $? = f()`), read from scope exactly as the extra
        # slots below are — its `first_type` is only the parser's `?` placeholder,
        # and resolving that literally minted a type named `?` with no module
        # (nine in the kernel, E9061); and the written type for a declaration.
        _first_existing = getattr(s, "first_is_existing", False)
        if s.first_name == "$?":
            _first_type = None
        elif _first_existing:
            _first_type = self._scope.get(s.first_name)
        else:
            _first_type = resolve_typeref(
                s.first_type, self.u, type_params=self._type_params, const_owner=self._const_owner
            )
        slots = [_slot(s.first_name, _first_type, is_existing=_first_existing)]
        # Extra slots. The per-slot-type form (`T1 a, T2 b := …`) carries an
        # extra_type per name → a fresh decl. The EXISTING form (`a, b = f()`,
        # both pre-declared) has NO extra_types — those slots are bare assignments
        # to locals already in scope (their type comes from _scope), NOT dropped.
        # zip(names, types) silently dropped them when extra_types was empty
        # (Formatter `spec, nextPos = parseSpec(...)` lost the nextPos slot → stale
        # cursor → format mis-parse). Mirrors bin's extra-existing path (emit:6954).
        extra_types = s.extra_types or []
        for idx, nm in enumerate(s.extra_names or []):
            if idx < len(extra_types):
                slots.append(
                    _slot(
                        nm,
                        resolve_typeref(
                            extra_types[idx],
                            self.u,
                            type_params=self._type_params,
                            const_owner=self._const_owner,
                        ),
                        is_existing=False,
                    )
                )
            else:
                slots.append(_slot(nm, self._scope.get(nm), is_existing=True))
        for sl in slots:
            if not sl.is_existing and not sl.is_discard:
                self._scope[sl.name] = sl.type
        return ir.IrMultiAssign(rhs=rhs, slots=tuple(slots), span=_span(s))

    # returns ----------------------------------------------------------------
    def _lower_ReturnStmt(self, s):
        val = (
            self.lower_expr(s.expr, self._return_type)
            if getattr(s, "expr", None) is not None
            else None
        )
        return ir.IrReturn(value=val, span=_span(s))

    def _lower_MultiReturnStmt(self, s):
        return ir.IrMultiReturn(
            values=tuple(self.lower_expr(e) for e in (s.exprs or [])), span=_span(s)
        )

    # control flow -----------------------------------------------------------
    def _lower_IfStmt(self, s):
        # STEP 48 DESUGAR: an IF whose condition is (or ends in) a pipe-returning
        # call → IrPipeIf — bind a deterministic `__pipe_N` temp = the call, and
        # the body's $=/$!/$# (PipeResultExpr) read its slots (IR_DESIGN §2 / U8).
        # The pipe desugar handles a SINGLE condition, so an ELSE-IF chain is
        # first nested into the else branch — `IF c1 THEN b1 ELSE IF c2 THEN b2
        # ELSE e` becomes `IF c1 THEN b1 ELSE { IF c2 THEN b2 ELSE e }` — letting
        # each clause's condition (pipe or plain) desugar individually. Without
        # this, the mere presence of an ELSE IF made the WHOLE chain skip the
        # pipe desugar, emitting a raw pipe tuple as the C++ `if` condition (a
        # `$=` in any branch of an ELSE-IF-pipe chain then failed — Bug #190).
        # Restructure ONLY when a pipe condition actually appears in the chain —
        # a pure-boolean ELSE-IF chain keeps the flat multi-clause IrIf so its
        # emit is unchanged (no golden churn); only a pipe-in-the-chain triggers
        # the nesting that enables the per-clause desugar.
        if s.elif_clauses and (
            self._pipe_cond_info(s.if_clause.cond)[1] is not None
            or any(self._pipe_cond_info(ec.cond)[1] is not None for ec in s.elif_clauses)
        ):
            from compiler.common.ast_nodes import IfStmt as _IfStmt

            first = s.elif_clauses[0]
            from compiler.common.spans import stamp_like

            nested = stamp_like(
                _IfStmt(
                    if_clause=first, elif_clauses=list(s.elif_clauses[1:]), else_body=s.else_body
                ),
                first.cond if getattr(first.cond, "line", 0) else s,
            )
            s = stamp_like(_IfStmt(if_clause=s.if_clause, elif_clauses=[], else_body=[nested]), s)
        if not s.elif_clauses:
            leaf, info = self._pipe_cond_info(s.if_clause.cond)
            if info is not None:
                return self._lower_pipe_if(s, leaf, info)
        clauses = [
            ir.IrClause(
                cond=self._truth(self.lower_expr(s.if_clause.cond)),
                body=self._lower_block(s.if_clause.body),
            )
        ]
        for ec in s.elif_clauses or []:
            clauses.append(
                ir.IrClause(
                    cond=self._truth(self.lower_expr(ec.cond)), body=self._lower_block(ec.body)
                )
            )
        else_body = self._lower_block(s.else_body) if s.else_body is not None else None
        return ir.IrIf(clauses=tuple(clauses), else_body=else_body, span=_span(s))

    def _truth(self, e):
        """A STATUS in a truth position is its SUCCESS test (gh #448). Brian's rule
        (2026-09-22): SUCCESS and FAILURE ARE TRUE and FALSE, so the analyzer admits
        a STATUS as a condition — and the lowering owed the test, or C++ was asked
        to make `_EvStatus` a bool, which it cannot. AND / OR / NOT operands are
        positions too: `IF ready AND save() THEN`."""
        if isinstance(e, ir.IrBinary) and e.op in ("AND", "&&", "OR", "||"):
            return dataclasses.replace(e, left=self._truth(e.left), right=self._truth(e.right))
        if isinstance(e, ir.IrUnary) and e.op in ("NOT", "!"):
            return dataclasses.replace(e, operand=self._truth(e.operand))
        t = getattr(e, "type", None)
        if t is not None and t.kind is TypeKind.STATUS:
            return ir.IrIsStatus(
                subject=e,
                kind=ir.StatusKind.SUCCESS,
                type=self._lit("boolean"),
                span=getattr(e, "span", ir.Span()),
            )
        return e

    # ── pipe-IF desugar helpers (step 48) ────────────────────────────────────
    def _pipe_cond_info(self, cond):
        """If `cond` is (or ends in, via an AND-chain / NOT) a call to a
        pipe-returning method, return (the leaf call AST, its resolved pipe info
        {slot_types, status_idx}); else (None, None). Mirrors the emitter's
        _extract_pipe_compound_parts + _build_pipe_info (pipe.py)."""
        # ONE walk, shared with the analyzer (`analyzer_support.pipe_cond_leaf`).
        # What each phase does with the leaf differs and stays here; finding it
        # does not, and was carried in three places.
        cur = pipe_cond_leaf(cond)
        kind = type(cur).__name__
        if kind == "MethodCallExpr":
            info = self._pipe_info_for_call(cur)
            if info is None and self._is_whole_condition(cond, cur):
                # A call returning a plain STATUS, tested as the WHOLE condition
                # (gh #470): bound to the pipe temp like a pipe's STATUS half, so
                # the ELSE's `$!` / `$#` read the failure. Its one slot is the
                # STATUS (`status_idx` 0); the emitter wraps the bare `_EvStatus`
                # in a one-element tuple so every `_EvGet` stays uniform.
                cur_t = self.resolved_type_of(cur)
                if cur_t is not None and cur_t.kind is TypeKind.STATUS:
                    status_t = ResolvedType(
                        TypeKind.STATUS, TypeId("STATUS", None, LANGUAGE_MODULE)
                    )
                    return cur, {"slot_types": [status_t], "status_idx": 0}
            return (cur, info) if info is not None else (None, None)
        if kind == "ConvertExpr":
            # A fallible `x AS T` / `x INTO T` used as an IF condition is the
            # conversion pipe-XOR: `$=` is the target type T, the trailing slot is
            # STATUS (slot 1).
            target_t = resolve_typeref(
                cur.target, self.u, type_params=self._type_params, const_owner=self._const_owner
            )
            info = {
                "slot_types": [
                    target_t,
                    ResolvedType(TypeKind.STATUS, TypeId("STATUS", None, LANGUAGE_MODULE)),
                ],
                "status_idx": 1,
            }
            return cur, info
        if kind == "IndexExpr":
            # A subscript IS-VALID pipe-IF: `IF arr[i] THEN { $=->… }` — the
            # `arr->subscript(i)` is a fallible producer returning `(element-ref,
            # STATUS)`. The Array[T] subscript is a borrow-propagating ("mirror")
            # accessor: its success slot is a REFERENCE *into* the element (not a
            # copy), so `$=` must be typed REFERENCE-shaped — otherwise a `=@ $=`
            # binds it as a value and takes its address (`int**`, clang reject).
            # The reference mirrors the receiver's mutability (a const REFERENCE
            # receiver yields a read-only REFERENCE, anything else a MUTABLE one).
            idx_ir = self.lower_expr(cur)
            # A primitive value-array (`T[]` / `T[N]` / `T[N+]`) subscript is a
            # DIRECT, bounds-checked (ASSERT!) element access — it is NEVER a
            # fallible `(REF|STATUS)` producer, so a bare `IF valArr[i] THEN` is an
            # ordinary boolean condition, not a pipe-XOR consume (Bug #316). Only
            # the collection `Array[T]` mirror `subscript()` and op-index classes
            # return the pipe. NOTE: the derived ContainerKind is NOT a safe
            # discriminator here — `_container_kind` collapses the `Array[T]`
            # collection into VALUE_ARRAY (default fallthrough), colliding with a
            # true `T[]`; the receiver's raw TypeKind is what distinguishes them.
            recv_t = getattr(idx_ir.obj, "type", None)
            # A BORROWED value-array (`REFERENCE boolean[] keep`, param-modes
            # Phase 1) is still a value-array: peel the reference, or `IF keep[i]`
            # is mistaken for the `Array[T]` pipe and emits `_EvGet` on a bool.
            if recv_t is not None and recv_t.kind is TypeKind.REFERENCE:
                recv_t = recv_t.inner
            if recv_t is not None and recv_t.kind in (
                TypeKind.ARRAY,
                TypeKind.FIXED_ARRAY,
                TypeKind.SSO_ARRAY,
            ):
                return None, None
            elem = getattr(idx_ir, "type", None)
            if elem is not None:
                # Mark the success slot REFERENCE-shaped (kind REFERENCE) so a
                # `=@ $=` binds the pointer directly. The slot's actual const-ness
                # is fixed by C++ overload resolution at the call (the mirror's
                # two forms); a genuine loosening is rejected upstream (E6067), so
                # the IR shape here only needs REFERENCE-kind — MUTABLE is the
                # ceiling and is safe for both the const and mutable receiver.
                if elem.kind is not TypeKind.REFERENCE:
                    elem = ResolvedType(
                        TypeKind.REFERENCE, args=(elem,), ref_shape=RefShape.MUTABLE
                    )
                info = {
                    "slot_types": [
                        elem,
                        ResolvedType(TypeKind.STATUS, TypeId("STATUS", None, LANGUAGE_MODULE)),
                    ],
                    "status_idx": 1,
                }
                return cur, info
        return None, None

    @staticmethod
    def _is_whole_condition(cond, leaf) -> bool:
        """`cond` is `leaf` itself or `NOT leaf` — not one arm of an AND-chain."""
        if cond is leaf:
            return True
        return (
            type(cond).__name__ == "UnaryExpr"
            and getattr(cond, "op", "") in ("NOT", "!")
            and getattr(cond, "expr", None) is leaf
        )

    def _pipe_info_for_call(self, call):
        """Resolve a call's pipe signature: find the called method on the
        receiver's class (program or dep), and if return_is_pipe, return the
        resolved {slot_types, status_idx}. Type-param substitution on parametric
        receivers is best-effort (step-49 emit refines)."""
        # `FOREIGN::name(...)` pipe-XOR producer: a FOREIGN BIND with SETS_ERRNO
        # is fallible — the success slot is the declared return type, the trailing
        # slot is the errno-derived STATUS. (`IF FOREIGN::open(...) THEN { .fd =
        # $RETURNED }` — File.ev:105.)
        if type(call.obj).__name__ == "VarRef" and call.obj.name == "FOREIGN":
            fd = self._foreign_binds.get(call.method)
            if fd is not None and getattr(fd, "sets_errno_sentinel", None) is not None:
                success_t = (
                    resolve_typeref(
                        fd.return_type,
                        self.u,
                        type_params=self._type_params,
                        const_owner=self._const_owner,
                    )
                    if getattr(fd, "return_type", None) is not None
                    else None
                )
                return {
                    "slot_types": [
                        success_t,
                        ResolvedType(TypeKind.STATUS, TypeId("STATUS", None, LANGUAGE_MODULE)),
                    ],
                    "status_idx": 1,
                    "slot_refs": [False, False],
                }
            return None
        # `opaque[T]->unwrap(d)` is a pipe-XOR producer (I.D.v(b)): the success
        # slot is the type argument, the trailing slot the STATUS a tag mismatch
        # or an empty `d` fails with. `opaque` has no class to look the method
        # up on — its two statics are fixed by the language.
        if type(call.obj).__name__ == "OpaqueReceiver":
            if call.method != "unwrap":
                return None
            success_t = resolve_typeref(
                call.obj.type_arg,
                self.u,
                type_params=self._type_params,
                const_owner=self._const_owner,
            )
            return {
                "slot_types": [
                    success_t,
                    ResolvedType(TypeKind.STATUS, TypeId("STATUS", None, LANGUAGE_MODULE)),
                ],
                "status_idx": 1,
                "slot_refs": [False, False],
            }
        # Namespace / singleton STATIC call (recv is a bare or module-qualified
        # namespace like `Json::Codec`): the receiver has no value type to key
        # on, but its methods live in _class_methods under the BARE name (the
        # namespace ClassDecl is indexed there). Resolve via _static_call_owner
        # so an `IF Json::Codec.parse(x) THEN { $= }` is recognized as a pipe and
        # gets the __pipe_N temp + discriminant test (Bug #250 — was emitting
        # `_ev_unique<T>(call)` + bare `std::get<0>()`).
        static_owner = self.recorded_static_owner(call)
        if static_owner is not None:
            recv_name = static_owner.name.rsplit("::", 1)[-1]
        else:
            recv_t = self.resolved_type_of(call.obj)
            recv_name = head_name(recv_t) if recv_t is not None else None
            if recv_name in (None, "?"):
                # The analyzer didn't record the receiver node's type (e.g. a call
                # inside a PARALLEL body) — resolve it via build_ir's own lowering.
                rt = getattr(self.lower_expr(call.obj), "type", None)
                if rt is not None and rt.head is not None and rt.head.decl is not None:
                    recv_name = rt.head.decl.name
        if recv_name in (None, "?"):
            return None
        m = self._class_methods.get(recv_name, {}).get(call.method)
        if m is None or not getattr(m, "return_is_pipe", False):
            return None
        # ONE derivation, shared with the analyzer (`analyzer_support`). What is
        # genuinely evir's is the resolution step below; the slot layout and
        # which index carries the STATUS are the same question both phases ask,
        # and answering it twice is how they come to disagree.
        raw, status_idx = pipe_slots_of(m)
        slot_types = [
            resolve_typeref(t, self.u, type_params=self._type_params, const_owner=self._const_owner)
            if t is not None
            else None
            for t in raw
        ]
        # Which slots are REFERENCEs: slot 0 by the method's own flag, the others by
        # their parameter's. A REFERENCE slot borrows from the callee's owner.
        slot_refs = [
            bool(
                getattr(m, "returns_is_reference", False)
                or getattr(m, "returns_is_mutable_reference", False)
            )
        ]
        slot_refs += [
            bool(getattr(p, "is_reference", False) or getattr(p, "is_mutable_reference", False))
            for p in (getattr(m, "extra_returns", None) or [])
        ]
        return {"slot_types": slot_types, "status_idx": status_idx, "slot_refs": slot_refs}

    @staticmethod
    def _pipe_slot_facts(info, status_slot):
        """`(slot_types, slot_owns)` for an IrPipeIf / IrPipeWhile: which slots the
        success branch owns — a heap class or array by value, never a REFERENCE, a
        value or the STATUS."""
        types = tuple(info["slot_types"])
        refs = list(info.get("slot_refs") or ())
        owns = tuple(
            i != status_slot and not (refs[i] if i < len(refs) else False) and is_owning_handle(t)
            for i, t in enumerate(types)
        )
        return types, owns

    def _lower_pipe_if(self, s, call, info):
        # PRE-increment to match bin's emit counter (pipe.py:431 → first __pipe_1).
        self._pipe_temp_counter += 1
        temp = f"__pipe_{self._pipe_temp_counter}"
        # the pipe call itself; thread the success-slot type so its IrCall is typed
        # even where the analyzer left the pipe return unresolved.
        success_t = info["slot_types"][0] if info["slot_types"] else None
        call_ir = self.lower_expr(call, success_t)
        status_slot = info["status_idx"] if info["status_idx"] is not None else 0
        saved = (self._pipe_temp_name, self._pipe_slot_types, self._pipe_status_idx)
        self._pipe_temp_name, self._pipe_slot_types, self._pipe_status_idx = (
            temp,
            info["slot_types"],
            status_slot,
        )
        then_body = self._lower_block(s.if_clause.body)
        else_body = self._lower_block(s.else_body) if s.else_body is not None else None
        self._pipe_temp_name, self._pipe_slot_types, self._pipe_status_idx = saved
        # Carry the NOT the leaf-walk unwrapped. `pipe_cond_leaf` strips it to
        # find the call, so without asking separately the negation is simply
        # lost — which is exactly what happened until 2026-09-02.
        slot_types, slot_owns = self._pipe_slot_facts(info, status_slot)
        return ir.IrPipeIf(
            temp_name=temp,
            call=call_ir,
            status_slot=status_slot,
            then_body=then_body,
            else_body=else_body,
            negated=pipe_cond_negated(s.if_clause.cond),
            slot_types=slot_types,
            slot_owns=slot_owns,
            span=_span(s),
        )

    # loops (the zoo → one IrLoop, form-tagged) ------------------------------
    def _lower_WhileStmt(self, s):
        # pipe-WHILE desugar (mirror _lower_pipe_if): a WHILE whose condition is a
        # pipe-returning call → IrPipeWhile (binds __pipe_N; body's $=/$!/$# read it).
        leaf, info = self._pipe_cond_info(s.cond)
        if info is not None:
            return self._lower_pipe_while(s, leaf, info)
        # A2-read (analyze/loop_elision): a counted `WHILE i < n` whose read
        # subscripts were proven affine and non-mutated. The bound is the guard's
        # right operand and the start is the loop variable — see IrLoop.hoist_checks
        # for why a WHILE needs a start expression where a FOR does not.
        pre = None
        if (getattr(s, "hoist_plan", None) or getattr(s, "nd_hoist_plan", None)) and getattr(
            s, "hoist_start", None
        ) is not None:
            bound_ir = self.lower_expr(s.hoist_bound)
            start_ir = self.lower_expr(s.hoist_start)
            pre = self._hoisted_guards(s, bound_ir, start_ir)
        loop = ir.IrLoop(
            form=ir.LoopForm.WHILE,
            cond=self._truth(self.lower_expr(s.cond)),
            label=getattr(s, "label", None),
            body=self._lower_block(s.body),
            span=_span(s),
        )
        return loop if pre is None else (pre, loop)

    # DEAD-CANDIDATE 2026-11-05 — #19: a hoisted check is EvIR ahead of the loop
    # (`_hoisted_guards`); IrLoop.nd_hoist_checks is gone. Remove after a clean full run:
    # def _lower_nd_hoist(self, s, bound_ir, start_ir):
    #     """A2-nd-range obligations → IrLoop.nd_hoist_checks entries
    #     (obj, axis, coord, bound, start, point). The axis and the kind are literals
    #     typed here — the analyzer authored them after expr_typing ran."""
    #     return tuple(
    #         (self.lower_expr(arr),
    #          ir.IrIntLit(value=int(axis), type=self._lit("int32"), span=_span(coord)),
    #          self.lower_expr(coord), bound_ir, start_ir,
    #          ir.IrBoolLit(value=(kind == "point"), type=self._lit("boolean"), span=_span(coord)))
    #         for (arr, axis, coord, kind) in (getattr(s, "nd_hoist_plan", None) or ()))

    # ── a hoisted bounds check, as EvIR (#19, native-array-primitive-design §19.13) ──
    # The loop touches `arr[off + i]` for i in [start, bound) — or, per N-D axis,
    # `coord + i` (RANGE) or the one `coord` (POINT) — so ahead of it build_ir writes
    #     IF start < bound THEN { guard(off + start); guard(off + bound - 1) }
    # against the array's own extent. A zero-trip loop touches nothing, so it checks
    # nothing (the `start < bound`). The sums are int64 and checked: an overflowing one
    # raises MathError before any proven access runs.
    def _i64(self, e):
        i64 = self._lit("int64")
        if isinstance(e, ir.IrIntLit):
            return dataclasses.replace(e, type=i64)
        t = getattr(e, "type", None)
        if (
            t is not None
            and t.kind is TypeKind.PRIMITIVE
            and t.decl is not None
            and t.decl.name == "int64"
        ):
            return e
        from compiler.common.coercion import CoerceKind

        return ir.IrCoerce(
            value=e, kind=CoerceKind.WIDEN, type=i64, span=getattr(e, "span", ir.Span())
        )

    def _sum(self, op, a, b, span):
        return ir.IrBinary(
            op=op, left=self._i64(a), right=self._i64(b), type=self._lit("int64"), span=span
        )

    def _extent_of(self, arr, axis, span, node=None):
        """The extent of `arr` on `axis`, as EvIR: a fixed array's constant, a runtime
        `T[]`'s `length`, a runtime `T[,]`'s instance `dim(axis)` — the extents the
        subscript reads (§19.2)."""
        from .index_guards import array_type

        i64 = self._lit("int64")
        at = array_type(arr.type)
        if at is not None and at.kind in (TypeKind.FIXED_ARRAY, TypeKind.FIXED_NDARRAY):
            d = at.dims[axis]
            if d.value is not None:
                return ir.IrIntLit(value=d.value, type=i64, span=span)
            # an extent a class CONSTANT names, read as the CONSTANT
            ct = (
                self._class_constants.get(getattr(d.owner, "name", None) or "", {}).get(
                    d.const_name
                )
            ) or i64
            return self._i64(
                ir.IrVarRef(
                    name=d.const_name,
                    binding=ir.Binding.CONSTANT,
                    owner=d.owner,
                    type=ct,
                    span=span,
                )
            )
        if at is not None and at.kind is TypeKind.NDARRAY:
            # The array's own instance, `NativeNdArray[elem]`. With none — a generic body,
            # its element still a type parameter, which is never emitted (each instance's
            # body names its own), or a program with no kernel — the owner is the one a
            # written `a->dim(k)` on the same receiver gets: its type's head.
            owner = self._native_array_owner(arr.type)
            if owner is None:
                owner = arr.type.head.decl if arr.type is not None else None
            k = ir.IrIntLit(value=axis, type=i64, span=span)
            return ir.IrCall(
                recv=arr,
                kind=ir.CallKind.INSTANCE,
                callee=self.method_id(owner, "dim", (i64,)),
                args=(k,),
                type=i64,
                span=span,
            )
        return ir.IrFieldRead(obj=arr, field="length", type=i64, span=span)

    def _hoisted_guards(self, s, bound_ir, start_ir):
        """The analyzer's hoist obligations (`hoist_plan`, `nd_hoist_plan`) as one
        `IF start < bound THEN { … }` of standalone guards, or None when it has none."""
        from .index_guards import guard

        sp = _span(s)
        stmts = []

        def covers(arr, axis, lo_base):
            n = self._extent_of(arr, axis, sp, s)
            lo = self._sum("+", lo_base, start_ir, sp)
            hi = self._sum(
                "-",
                self._sum("+", lo_base, bound_ir, sp),
                ir.IrIntLit(value=1, type=self._lit("int64"), span=sp),
                sp,
            )
            stmts.append(ir.IrExprStmt(expr=guard(lo, axis=axis, extent=n), span=sp))
            stmts.append(ir.IrExprStmt(expr=guard(hi, axis=axis, extent=n), span=sp))

        for arr, off in getattr(s, "hoist_plan", None) or ():
            covers(self.lower_expr(arr), 0, self.lower_expr(off))
        for arr, axis, coord, kind in getattr(s, "nd_hoist_plan", None) or ():
            a, c = self.lower_expr(arr), self.lower_expr(coord)
            if kind == "point":
                stmts.append(
                    ir.IrExprStmt(
                        expr=guard(
                            self._i64(c),
                            axis=int(axis),
                            extent=self._extent_of(a, int(axis), sp, s),
                        ),
                        span=sp,
                    )
                )
            else:
                covers(a, int(axis), c)
        if not stmts:
            return None
        cond = ir.IrBinary(
            op="<",
            left=self._i64(start_ir),
            right=self._i64(bound_ir),
            type=self._lit("boolean"),
            span=sp,
        )
        return ir.IrIf(clauses=(ir.IrClause(cond=cond, body=tuple(stmts)),), span=sp)

    def _lower_pipe_while(self, s, call, info):
        self._pipe_temp_counter += 1
        temp = f"__pipe_{self._pipe_temp_counter}"
        success_t = info["slot_types"][0] if info["slot_types"] else None
        call_ir = self.lower_expr(call, success_t)
        status_slot = info["status_idx"] if info["status_idx"] is not None else 0
        saved = (self._pipe_temp_name, self._pipe_slot_types, self._pipe_status_idx)
        self._pipe_temp_name, self._pipe_slot_types, self._pipe_status_idx = (
            temp,
            info["slot_types"],
            status_slot,
        )
        body = self._lower_block(s.body)
        self._pipe_temp_name, self._pipe_slot_types, self._pipe_status_idx = saved
        slot_types, slot_owns = self._pipe_slot_facts(info, status_slot)
        return ir.IrPipeWhile(
            temp_name=temp,
            call=call_ir,
            status_slot=status_slot,
            body=body,
            negated=pipe_cond_negated(s.cond),
            slot_types=slot_types,
            slot_owns=slot_owns,
            span=_span(s),
        )

    def _lower_ForStmt(self, s):
        saved = dict(self._scope)
        counter = self._lit(
            "int64"
        )  # loop var is int64 (2026-08-24; build_ir said int32 until Phase 4)
        self._scope[s.var] = counter
        to_ir = self.lower_expr(s.to_expr)
        # Lowered ONCE and shared with the hoist entries below, like `to_ir`:
        # lowering the same AST node twice mints two IrExprs from one nid, which
        # the nid-uniqueness walk counts as a duplicate (the reason the analyzer's
        # plan holds deep copies rather than the body's own nodes).
        from_ir = self.lower_expr(s.from_expr)
        # The analyzer proved these accesses hoistable and left the (array, offset)
        # obligations in s.hoist_plan. Lower each into a hoist check, sharing the
        # bound expr. NOT gated on `hot`: the same plan is now produced by the
        # automatic A2-read rule for loops the developer never annotated, and the
        # gate is the OBLIGATIONS — an unproven loop has none either way.
        # The start is `from_expr`, which both provers require to be literal 0.
        pre = self._hoisted_guards(s, to_ir, from_ir)
        node = ir.IrLoop(
            form=ir.LoopForm.FOR_RANGE,
            var=s.var,
            counter_type=counter,
            from_expr=from_ir,
            to_expr=to_ir,
            exclusive=getattr(s, "exclusive", False),
            label=getattr(s, "label", None),
            step=self.lower_expr(s.step) if getattr(s, "step", None) is not None else None,
            body=self._lower_block(s.body),
            hot=getattr(s, "hot", False),
            fill_after=self._lower_fill(s),
            span=_span(s),
        )
        self._scope = saved
        return node if pre is None else (pre, node)

    def _lower_fill(self, s):
        """C3-fill obligations → IrLoop.fill_after entries (array, count)."""
        return tuple(
            (self.lower_expr(d), self.lower_expr(c))
            for (d, c) in (getattr(s, "fill_plan", None) or ())
        )

    def _lower_ForInStmt(self, s):
        return self._lower_for_each_like(s, ir.LoopForm.FOR_IN)

    def _lower_ForEachStmt(self, s):
        return self._lower_for_each_like(s, ir.LoopForm.FOR_EACH)

    def _lower_for_each_like(self, s, form):
        iterable = self.lower_expr(s.iterable)
        if form is ir.LoopForm.FOR_IN:
            from .index_guards import array_type

            at = array_type(iterable.type)
            if at is not None and at.kind in (
                TypeKind.ARRAY,
                TypeKind.SSO_ARRAY,
                TypeKind.FIXED_ARRAY,
            ):
                return self._lower_array_for_in(s, iterable)
        elem = self._element_type(iterable.type)
        saved = dict(self._scope)
        if elem is not None:
            # FOR/IN binds the loop var to the iterator's `next()` slot 0 — a
            # REFERENCE to the element (`auto x = std::get<0>(_ev_nv)`), so the
            # body deref's it (`*x` / `x->`). FOR/EACH keeps the bare element.
            self._scope[s.var] = (
                ResolvedType(TypeKind.REFERENCE, args=(elem,), ref_shape=RefShape.IMMUT)
                if form is ir.LoopForm.FOR_IN
                else elem
            )
        # #67: carry the LOOP index into the body scope as int64 BEFORE lowering
        # the block, or every reference to it lowers as an unknown. int64 like
        # the FOR counter (Phase 4, 2026-09-08); the emitter declares it so.
        idx = getattr(s, "index_var", None)
        if idx:
            self._scope[idx] = self._lit("int64")
        node = ir.IrLoop(
            form=form,
            var=s.var,
            iterable=iterable,
            elem_type=elem,
            index_var=idx,
            label=getattr(s, "label", None),
            body=self._lower_block(s.body),
            span=_span(s),
        )
        self._scope = saved
        return node

    def _lower_array_for_in(self, s, iterable):
        """`FOR x IN arr` over a 1-D array (#19; §19.2: desugared in build_ir to an index
        loop). The array is bound once — by reference, unless it is already a plain
        place — and walked by a counted loop over its own extent; each iteration binds
        `x` to a REFERENCE to the proven cell (`IrProvenReadAt`: the counter is in
        `[0, length)` by construction). `WITH INDEX i` reads the counter."""
        from .index_guards import array_type

        sp = _span(s)
        i64 = self._lit("int64")
        at = array_type(iterable.type)
        elem = at.inner
        self._forin_n = getattr(self, "_forin_n", 0) + 1
        n = self._forin_n
        pre = []
        arr = iterable
        if not _is_place(iterable):
            rt = (
                iterable.type
                if iterable.type.kind is TypeKind.REFERENCE
                else ResolvedType(
                    TypeKind.REFERENCE, args=(iterable.type,), ref_shape=RefShape.IMMUT
                )
            )
            name = f"_ev_arr_{n}"
            pre.append(
                ir.IrLet(name=name, type=rt, init=iterable, kind=ir.AssignKind.REFBIND, span=sp)
            )
            arr = ir.IrVarRef(name=name, binding=ir.Binding.LOCAL, type=rt, span=sp)
        counter = f"_ev_i_{n}"
        ctr = ir.IrVarRef(name=counter, binding=ir.Binding.LOCAL, type=i64, span=sp)
        ref_t = ResolvedType(TypeKind.REFERENCE, args=(elem,), ref_shape=RefShape.IMMUT)
        saved = dict(self._scope)
        self._scope[s.var] = ref_t
        idx = getattr(s, "index_var", None)
        if idx:
            self._scope[idx] = i64
        body = list(self._lower_block(s.body))
        self._scope = saved
        head = [
            ir.IrLet(
                name=s.var,
                type=ref_t,
                kind=ir.AssignKind.REFBIND,
                init=ir.IrProvenReadAt(obj=arr, indices=(ctr,), type=elem, span=sp),
                span=sp,
            )
        ]
        if idx:
            head.append(ir.IrLet(name=idx, type=i64, init=ctr, span=sp))
        loop = ir.IrLoop(
            form=ir.LoopForm.FOR_RANGE,
            var=counter,
            counter_type=i64,
            from_expr=ir.IrIntLit(value=0, type=i64, span=sp),
            to_expr=self._extent_of(arr, 0, sp, s),
            exclusive=True,
            label=getattr(s, "label", None),
            body=tuple(head + body),
            span=sp,
        )
        return (*pre, loop) if pre else loop

    def _lower_NdForEach(self, s):
        # #31 FOR (i, j) IN grid → `rank` nested counted loops over the array's own
        # extents (#19: build_ir's, not a backend's), axis 0 — the contiguous,
        # column-major axis — innermost, so iteration is cache-optimal by
        # construction. Each coordinate is an int64 counter (the N-D extent family is
        # int64, Phase 4 2026-09-08). The walk's own reads were proven by A2-nd-coord.
        iterable = self.lower_expr(s.iterable)
        saved = dict(self._scope)
        i64 = self._lit("int64")
        for c in s.coords:
            self._scope[c] = i64
        body = self._lower_block(s.body)
        self._scope = saved
        sp = _span(s)
        rank = len(s.coords)
        node = None
        for axis in range(rank):  # axis 0 first, so it ends innermost
            node = ir.IrLoop(
                form=ir.LoopForm.FOR_RANGE,
                var=s.coords[axis],
                counter_type=i64,
                from_expr=ir.IrIntLit(value=0, type=i64, span=sp),
                to_expr=self._extent_of(iterable, axis, sp, s),
                exclusive=True,
                label=getattr(s, "label", None) if axis == rank - 1 else None,
                body=body,
                span=sp,
            )
            body = (node,)
        return node

    # DEAD-CANDIDATE 2026-11-05 — #19: the walk is nested IrLoops (above); IrNdForEach has
    # no producer. Remove after a clean full run:
    # def _lower_NdForEach(self, s):
    #     # #31 FOR (i,j) IN grid — bind each coordinate as int64 for the body (the
    #     # N-D extent family is int64, Phase 4 2026-09-08), then carry the receiver
    #     # + coord names into IrNdForEach (the emitter builds the column-major
    #     # nested loops and declares the coordinates int64_t).
    #     iterable = self.lower_expr(s.iterable)
    #     saved = dict(self._scope)
    #     for c in s.coords:
    #         self._scope[c] = self._lit("int64")
    #     node = ir.IrNdForEach(recv=iterable, coords=tuple(s.coords),
    #                           rank=len(s.coords), body=self._lower_block(s.body),
    #                           span=_span(s))
    #     self._scope = saved
    #     return node

    # DEAD-CANDIDATE 2026-08-18 (#67) — the LOOP iterator-handle form is WITHDRAWN.
    # `parse_loop_stmt` no longer constructs this node (it reports E1151 with the
    # `iterator_handle` situation instead), so nothing downstream can receive one.
    # NOT removed in this change: ~20 harmless `isinstance` tuples across cfg.py,
    # facts.py, loop_elision.py, reference_init/fixed_array diagnostics still name
    # it, and ripping them out is its own comment-out -> full-suite -> delete pass
    # per the never-delete-in-one-step rule. Left constructible-by-nobody for now.
    def _lower_LoopIterStmt(self, s):
        return ir.IrLoop(
            form=ir.LoopForm.LOOP_ITER,
            var=s.var,
            iterable=self.lower_expr(s.iter_expr),
            body=self._lower_block(s.body),
            span=_span(s),
        )

    def _lower_CStyleForStmt(self, s):
        saved = dict(self._scope)
        init = self.lower_stmt(s.init) if getattr(s, "init", None) is not None else None
        cond = self.lower_expr(s.cond) if getattr(s, "cond", None) is not None else None
        c_step = self.lower_stmt(s.step) if getattr(s, "step", None) is not None else None
        node = ir.IrLoop(
            form=ir.LoopForm.C_STYLE,
            init=init,
            cond=cond,
            c_step=c_step,
            label=getattr(s, "label", None),
            body=self._lower_block(s.body),
            fill_after=self._lower_fill(s),
            span=_span(s),
        )
        self._scope = saved
        return node

    def _lower_UntilStmt(self, s):
        return ir.IrLoop(
            form=ir.LoopForm.UNTIL,
            cond=self._truth(self.lower_expr(s.cond)),
            label=getattr(s, "label", None),
            body=self._lower_block(s.body),
            span=_span(s),
        )

    def _lower_DoWhileStmt(self, s):
        return ir.IrLoop(
            form=ir.LoopForm.DO_WHILE,
            cond=self._truth(self.lower_expr(s.cond)),
            negate=getattr(s, "negate", False),
            label=getattr(s, "label", None),
            body=self._lower_block(s.body),
            span=_span(s),
        )

    def _lower_RepeatStmt(self, s):
        # #69: `count is None` is the BARE infinite form `REPEAT { }`. Kept as
        # LoopForm.REPEAT with a null count rather than a new form, so every
        # consumer that already switches on REPEAT keeps working.
        return ir.IrLoop(
            form=ir.LoopForm.REPEAT,
            count=(self.lower_expr(s.count) if getattr(s, "count", None) is not None else None),
            label=getattr(s, "label", None),
            body=self._lower_block(s.body),
            span=_span(s),
        )

    # match (MatchStmt + ValueMatchStmt → one IrMatch) -----------------------
    def _lower_MatchStmt(self, s):
        subject = self.lower_expr(s.expr)
        arms = []
        for wc in s.when_clauses or []:
            bind_t = (
                resolve_typeref(
                    _AstTypeRef(wc.type_name, namespace=wc.type_name_namespace),
                    self.u,
                    type_params=self._type_params,
                    const_owner=self._const_owner,
                )
                if getattr(wc, "type_name", None)
                else None
            )
            saved = dict(self._scope)
            if getattr(wc, "bind_name", None) and bind_t is not None:
                self._scope[wc.bind_name] = bind_t
            body = self._lower_block(wc.body)
            self._scope = saved
            arms.append(
                ir.IrMatchArm(bind_type=bind_t, bind_name=getattr(wc, "bind_name", None), body=body)
            )
        default = self._lower_block(s.none_body) if getattr(s, "none_body", None) else None
        return ir.IrMatch(
            subject=subject,
            subject_kind=_match_subject_kind(subject.type),
            arms=tuple(arms),
            default_body=default,
            span=_span(s),
        )

    def _lower_ValueMatchStmt(self, s):
        subject = self.lower_expr(s.expr) if getattr(s, "expr", None) is not None else None
        # STATUS-subject MATCH (Bug #34): subject is STATUS-typed and every WHEN
        # pattern is a StatusLit (SUCCESS / FAILURE(msg) / PARTIAL_SUCCESS(msg)).
        # Route to the kind-comparison form; FAILURE/PARTIAL_SUCCESS bind the
        # message text as a String local for the arm body (emit/match.py:_emit_
        # status_match). Build the arm's IrStatusLit kind directly — don't lower
        # the pattern (its `msg` is a bind NAME, not an in-scope value).
        subj_t = getattr(subject, "type", None) if subject is not None else None
        wcs = s.when_clauses or []
        if (
            subj_t is not None
            and subj_t.kind is TypeKind.STATUS
            and wcs
            and all(type(wc.pattern).__name__ == "StatusLit" for wc in wcs)
            and not any(getattr(wc, "is_condition", False) for wc in wcs)
        ):
            arms = []
            for wc in wcs:
                sl = wc.pattern
                bind_name = None
                saved = dict(self._scope)
                if getattr(sl, "msg", None) is not None and type(sl.msg).__name__ == "VarRef":
                    bind_name = sl.msg.name
                    self._scope[bind_name] = self._lit("String")
                body = self._lower_block(wc.body)
                self._scope = saved
                arms.append(
                    ir.IrMatchArm(
                        pattern=ir.IrStatusLit(
                            kind=_STATUS_KIND[sl.kind], type=self._lit("STATUS"), span=_span(sl)
                        ),
                        bind_name=bind_name,
                        body=body,
                    )
                )
            default = (
                self._lower_block(s.default_body) if getattr(s, "default_body", None) else None
            )
            return ir.IrMatch(
                subject=subject,
                subject_kind=ir.MatchSubject.STATUS,
                arms=tuple(arms),
                default_body=default,
                span=_span(s),
            )
        kind = ir.MatchSubject.CONDITION if subject is None else ir.MatchSubject.VALUE
        arms = []
        for wc in s.when_clauses or []:
            if getattr(wc, "is_condition", False):
                arms.append(
                    ir.IrMatchArm(cond=self.lower_expr(wc.pattern), body=self._lower_block(wc.body))
                )
            else:
                arms.append(
                    ir.IrMatchArm(
                        pattern=self._subject_enum_case(self.lower_expr(wc.pattern), subj_t),
                        body=self._lower_block(wc.body),
                    )
                )
        default = self._lower_block(s.default_body) if getattr(s, "default_body", None) else None
        return ir.IrMatch(
            subject=subject,
            subject_kind=kind,
            arms=tuple(arms),
            default_body=default,
            span=_span(s),
        )

    def _subject_enum_case(self, pat, subj_t):
        """A bare case name in a MATCH over an enum names a case of THAT enum.
        Resolved alone, `FLOAT` is the first enum's that has one — `NumberKind`
        before `FormatKind` — so the arm is re-owned by the subject's enum when
        it has the case."""
        if (
            subj_t is None
            or subj_t.kind is not TypeKind.ENUM
            or subj_t.decl is None
            or not isinstance(pat, ir.IrVarRef)
            or pat.binding is not ir.Binding.ENUM_CASE
            or pat.owner == subj_t.decl
            or "::" in pat.name
        ):
            return pat
        ei = self.u.enums.get(subj_t.decl)
        if ei is None or pat.name not in (ei.cases or ()):
            return pat
        return dataclasses.replace(pat, owner=subj_t.decl, type=subj_t)

    def _lower_WhenImplementsStmt(self, s):
        # The `then` arm narrows the type parameter: inside `WHEN T IMPLEMENTS I`,
        # a receiver typed T resolves its methods against I (so `value->clone()`
        # on a `REFERENCE T value` resolves Cloneable.clone()). The `else` arm is
        # the NOT-implements branch — restore the un-narrowed map before lowering
        # it. IS-predicate / negated forms don't establish an interface narrowing.
        narrow = getattr(s, "predicate", "IMPLEMENTS") == "IMPLEMENTS" and not getattr(
            s, "negated", False
        )
        # `WHEN K IS <Class>` narrows the type-param to a concrete class for the
        # `then` arm — used by _lower_ConvertExpr to resolve a `key INTO T`
        # conversion source (SipHasher `WHEN K IS String { key INTO ByteBuffer }`).
        # Mirrors bin's _when_implements_bounds, kept separate from _tp_implements
        # (which is interface method-resolution only). emit/emitter.py:6060.
        is_class_narrow = getattr(s, "predicate", "IMPLEMENTS") == "IS" and not getattr(
            s, "negated", False
        )
        saved = dict(self._tp_implements)
        saved_is = dict(self._tp_is_class)
        # Both maps hold the type as written (`mod::X` joined); their readers
        # resolve it by name.
        if narrow:
            self._tp_implements[s.type_param_name] = s.qualified_interface_name
        if is_class_narrow:
            self._tp_is_class[s.type_param_name] = s.qualified_interface_name
        then_body = self._lower_block(s.if_body)
        self._tp_implements = saved
        self._tp_is_class = saved_is
        else_body = self._lower_block(s.else_body)
        return ir.IrWhenImplements(
            type_param=s.type_param_name,
            # A type-parameter TARGET (`WHEN held IS T`) in a body still generic
            # here names the parameter, not a declared type: resolve it as one
            # (a bare TypeId would carry no module — E9061).
            test_type=(
                resolve_typeref(
                    _AstTypeRef(name=s.interface_name),
                    self.u,
                    type_params=self._type_params,
                    const_owner=self._const_owner,
                )
                if (
                    s.interface_name in (self._type_params or ()) and not s.interface_name_namespace
                )
                else self.u.type_id(s.interface_name, s.interface_name_namespace)
            ),
            predicate=getattr(s, "predicate", "IMPLEMENTS"),
            negated=getattr(s, "negated", False),
            then_body=then_body,
            else_body=else_body,
            type_args=tuple(
                resolve_typeref(
                    p, self.u, type_params=self._type_params, const_owner=self._const_owner
                )
                for p in (s.interface_type_args or [])
            ),
            span=_span(s),
            resolution=self._when_resolution(s),
            subject_shape=self._when_subject_shape(s.type_param_name),
            subject_const=self._when_subject_const(s.type_param_name),
            class_lens=self._when_class_lens(s),
        )

    def _when_class_lens(self, s) -> bool:
        """LENS_LOWERING_DESIGN §13 Phase 1: True iff the narrow subject's static
        type is an object CLASS and the tested type is an object CLASS — the case
        a root class's `_classname` answers. An interface on either side, a value
        class, or a subject whose type is not known here → False."""
        if getattr(s, "predicate", "IMPLEMENTS") != "IS":
            return False
        name = s.type_param_name
        p = self._param_by_name.get(name)
        st = p.type if p is not None else self._scope.get(name)
        while st is not None and st.kind is TypeKind.REFERENCE:
            st = st.args[0] if st.args else None
        if st is None or st.kind is not TypeKind.CLASS or st.decl is None:
            return False
        if not self.u.is_class(st.decl) or self.u.is_value_class(st.decl):
            return False
        tid = self.u.type_id(s.interface_name, s.interface_name_namespace)
        return self.u.is_class(tid) and not self.u.is_value_class(tid)

    def _when_subject_const(self, name: str) -> bool:
        """Bug #314: True iff the narrow subject lowers to a `const T*` — a
        read-only REFERENCE (IMMUT) local, or a borrowed param that is NOT a
        MUTABLE REFERENCE (a plain borrowed class param / a `REFERENCE T` param
        both lower to `const T*`). Drives when.py's `dynamic_cast<const Concrete*>`
        so a const narrow subject does not cast away qualifiers. Only consulted
        for a BORROW subject; a MUTABLE ref-local / OWNING→HANDLE flip is a
        mutable raw `T*` → False (keeps every existing narrow byte-identical)."""
        p = self._param_by_name.get(name)
        if p is not None:
            return getattr(p, "ref_shape", RefShape.NONE) is not RefShape.MUTABLE
        if name in self._ref_locals:  # flip → mutable raw T*
            return False
        st = self._scope.get(name)
        if st is not None and st.kind is TypeKind.REFERENCE:
            return st.ref_shape is RefShape.IMMUT
        return False

    def _when_subject_shape(self, name: str) -> ValueShape:
        """#48 #1a / Bug #305: the representation shape of the WHEN narrow subject,
        decided ONCE here so `when.py` reads it instead of assuming an owning
        handle. A BORROW subject (borrowed param / `=@`-flipped handle / declared
        REFERENCE local) is already a raw `T*` → the `IS`-downcast must NOT wrap it
        in `_ev_ref_of`. Everything else is an owned handle (`_ev_ref_of`-able) →
        OWNING, keeping every existing owned-subject narrow byte-identical."""
        p = self._param_by_name.get(name)
        if p is not None:
            sh = param_value_shape(p, self.u)
            return sh if sh is ValueShape.BORROW else ValueShape.OWNING
        if name in self._ref_locals:  # OWNING→HANDLE flip → raw T*
            return ValueShape.BORROW
        st = self._scope.get(name)  # declared REFERENCE local (=@ subscript)
        if (
            st is not None
            and st.kind is TypeKind.REFERENCE
            and st.ref_shape in (RefShape.IMMUT, RefShape.MUTABLE)
        ):
            return ValueShape.BORROW
        return ValueShape.OWNING

    def _when_resolution(self, s) -> str:
        """L1-C verdict: "runtime" iff this WHEN needs a runtime `dynamic_cast`,
        else "static". MIRRORS the emitter's `_when_runtime_narrow`
        (cxx_emit/emitter/when.py) exactly, from build_ir's own state — runtime
        iff predicate is `IS`, the subject is a VALUE (not an enclosing-class
        type-param), and the test type is a class (not `PRIMITIVE`/`Inoperative`,
        not a primitive, not a GROUP). Recorded only; emit still recomputes, so
        C++ is unchanged. `EV_WHEN_VERDICT_ASSERT` proves the two agree."""
        if s.type_param_name in self._type_params:  # enclosing-class type-param subject
            return "static"
        iface = s.qualified_interface_name  # as written: a `mod::` type matches no bare table
        if iface in ("PRIMITIVE", "ARRAY", "FOREIGN_TYPE", "VALUE CLASS", "CLASS"):
            return "static"
        if primitives.is_primitive(iface):
            return "static"
        if iface in primitives.BAKED_GROUP_MEMBERS:  # baked GROUP (e.g. Numeric)
            return "static"
        if self.u.is_group(
            self.u.type_id(s.interface_name, s.interface_name_namespace)
        ):  # user GROUP
            return "static"
        return "runtime"

    # exceptions / scopes ----------------------------------------------------
    def _lower_TryStmt(self, s):
        body = self._lower_block(s.body)
        catches = []
        for c in s.catch_clauses or []:
            saved = dict(self._scope)
            # `Module::Type` (Bug #280) — the parser stores the qualifier apart
            # (Phase 8 step 4) so the TypeId carries the namespace; the emitter
            # then qualifies the catch clause. A bare (intra-module) name has no
            # namespace → emits unchanged (golden-neutral).
            et_name = getattr(c, "error_type", "Error")
            et_ns = getattr(c, "error_type_namespace", None)
            if getattr(c, "bind_name", None):
                self._scope[c.bind_name] = resolve_typeref(
                    _AstTypeRef(et_name, namespace=et_ns),
                    self.u,
                    type_params=self._type_params,
                    const_owner=self._const_owner,
                )
            cbody = self._lower_block(c.body)
            self._scope = saved
            bind = getattr(c, "bind_name", "") or ""
            # Read means NAMED anywhere in the body, a lambda's included: a capture
            # reads it too. The analyzer forbids shadowing, so a name is this one.
            bind_read = bool(bind) and any(
                isinstance(n, ir.IrVarRef) and n.name == bind
                for st in cbody
                for n in iter_nodes(st)
            )
            catches.append(
                ir.IrRecover(
                    error_type=self.u.type_id(et_name, et_ns),
                    bind_name=bind,
                    body=cbody,
                    bind_read=bind_read,
                    span=_span(c),
                )
            )
        finally_body = (
            self._lower_block(s.finally_body) if getattr(s, "finally_body", None) else None
        )
        return ir.IrTry(body=body, catches=tuple(catches), finally_body=finally_body, span=_span(s))

    def _lower_PanicStmt(self, s):
        # #296: a cross-module `PANIC Module::Type(...)` carries the dep namespace
        # in class_namespace (stored apart by the parser, Phase 8 step 4); it goes
        # onto the constructed error's TypeId so the emitter qualifies the
        # construction (mirror of the RECOVER catch).
        return ir.IrPanic(
            cls=self.u.type_id(s.class_name, s.class_namespace),
            args=tuple(self.lower_expr(a) for a in (s.args or [])),
            span=_span(s),
            init_params=self._chosen_init_params(s),
        )

    def _lower_ConcurrentStmt(self, s):
        return ir.IrConcurrent(body=self._lower_block(s.body), span=_span(s))

    def _lower_ParallelStmt(self, s):
        # The spawn stub binds a synthesized `currentTask` (an `ENVZN::Task&`) in
        # scope of the body — type it so `currentTask->sleep(…)` resolves.
        saved = dict(self._scope)
        self._scope["currentTask"] = resolve_typeref(
            _AstTypeRef("Task"),
            self.u,
            type_params=self._type_params,
            const_owner=self._const_owner,
        )
        body = self._lower_block(s.body)
        self._scope = saved
        return ir.IrParallel(body=body, span=_span(s))

    def _lower_SynchronizedStmt(self, s):
        return ir.IrSynchronized(
            mutex=self.lower_expr(s.mutex_expr), body=self._lower_block(s.body), span=_span(s)
        )

    def _lower_UnsafeStmt(self, s):
        return ir.IrUnsafe(body=self._lower_block(s.body), span=_span(s))

    def _lower_BlockStmt(self, s):
        return ir.IrBlock(
            body=self._lower_block(s.body), label=getattr(s, "label", None), span=_span(s)
        )

    # debug / contracts / misc ----------------------------------------------
    def _lower_AssertStmt(self, s):
        msg = (
            self.lower_expr(s.message)
            if getattr(s, "message", None) is not None
            else ir.IrStringLit(value="", type=self._lit("String"))
        )
        bindings = self._capture_scope(_span(s))
        return ir.IrAssert(
            cond=self.lower_expr(s.cond),
            message=msg,
            always_on=getattr(s, "always_on", False),
            bindings=bindings,
            dump=self._dump_failure(s, bindings),
            span=_span(s),
        )

    def _lower_UnreachableStmt(self, s):
        # #4: UNREACHABLE! — optional message; None ⇒ default site label at emit.
        msg = self.lower_expr(s.message) if getattr(s, "message", None) is not None else None
        bindings = self._capture_scope(_span(s))
        return ir.IrUnreachable(
            message=msg, bindings=bindings, dump=self._dump_failure(s, bindings), span=_span(s)
        )

    def _capture_scope(self, span: ir.Span) -> "tuple[ir.IrBinding, ...]":
        """Snapshot the lexical scope live at the current construction point into
        an ordered tuple of IrBinding — the reusable in-scope-variable facility
        (build_ir computes the program fact; EvIR consumers render/reason over
        it). Order: method-body / block locals (declaration order) → params →
        SELF.* fields. The named-return slot(s) and the implicit self-type are
        excluded. Any node-lowering that needs "what is in scope here" calls
        this; `IrSnapshot` (the §28.7 SNAPSHOT dump) is the first consumer.
        Each binding carries `span`, the CAPTURE site: a binding is a fact about
        what is live at that statement, so that is the position a reader opens."""
        skip = set(self._params) | set(self._fields) | self._snap_return_names
        bindings: list[ir.IrBinding] = []
        emitted: set[str] = set()

        def _local(name):
            t = self._scope.get(name)
            if t is None or name in skip or name in emitted:
                return
            emitted.add(name)
            bindings.append(
                ir.IrBinding(
                    name=name,
                    kind="local",
                    type=t,
                    span=span,
                    ref_shape=(t.ref_shape if t.kind is TypeKind.REFERENCE else RefShape.NONE),
                )
            )

        # §28.7 render order: innermost lexical block first, names in declaration
        # order. The frame stack is live during the body walk, so a SNAPSHOT sees
        # every enclosing frame.
        for frame in reversed(self._scope_frames):
            for name in frame:
                _local(name)
        # Completeness fallback: any in-scope local not captured by a frame (a
        # local introduced outside the VarDecl path) — appended after the framed
        # ones so it is never silently dropped.
        for name in self._scope:
            _local(name)
        for name in self._param_order:  # DECLARATION order — never iterate the set
            t = self._scope.get(name)
            if t is not None:
                bindings.append(
                    ir.IrBinding(
                        name=name,
                        kind="param",
                        type=t,
                        span=span,
                        ref_shape=(t.ref_shape if t.kind is TypeKind.REFERENCE else RefShape.NONE),
                    )
                )
        for name, t in self._fields.items():
            if t is None:
                continue
            bindings.append(
                ir.IrBinding(
                    name=name,
                    kind="self",
                    type=t,
                    span=span,
                    is_const=(name in self._const_field_names),
                    ref_shape=(t.ref_shape if t.kind is TypeKind.REFERENCE else RefShape.NONE),
                )
            )
        return tuple(bindings)

    def _lower_SnapshotStmt(self, s):
        bindings = self._capture_scope(_span(s))
        return ir.IrSnapshot(
            bindings=bindings, dump=self._dump_snapshot(s, bindings), span=_span(s)
        )

    def _lower_StacktraceStmt(self, s):
        return ir.IrStacktrace(dump=self._dump_stacktrace(s), span=_span(s))

    def _lower_SuperInitStmt(self, s):
        return ir.IrSuperInit(
            args=tuple(self.lower_expr(a) for a in (s.args or [])),
            target=self._super_target(getattr(s, "resolved_init_params", None)),
            span=_span(s),
        )

    def _super_target(self, declared):
        """The parent INIT a SUPER calls, from the analyzer's overload decision
        (`declared`, its parameter TypeRefs; `()` for the no-argument INIT). None
        when the class extends nothing or the analyzer decided nothing."""
        cls = self._cur_class
        parent = class_parent_ref(cls) if cls is not None else None
        if parent is None or declared is None:
            return None
        params = tuple(self.resolve_typeref(t) for t in declared)
        # The parent's id from its edge ref: its name without arguments.
        return MethodId(
            owner=self.u.type_id(qualified_edge_name(parent)),
            name="INIT",
            params=params,
            params_declared=True,
        )

    def _lower_ExprStmt(self, s):
        return ir.IrExprStmt(expr=self.lower_expr(s.expr), span=_span(s))

    def _lower_BreakStmt(self, s):
        return ir.IrBreak(span=_span(s), label=getattr(s, "label", None))

    def _lower_ContStmt(self, s):
        return ir.IrContinue(span=_span(s), label=getattr(s, "label", None))

    def _lower_ForeignBlockStmt(self, s):
        return ir.IrForeignStmt(cpp_text=s.cpp_text, span=_span(s))
