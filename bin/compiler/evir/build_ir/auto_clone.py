# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/auto_clone.py — the body of `AUTO METHOD clone() { }`, built as EvIR.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
"""`AUTO METHOD clone() { }` — the deep copy the developer did not write.

The body used to be C++ text the emitter produced (`_emit_auto_clone_body`), so the
IrMethod reached EvIR EMPTY: the verifier walked nothing, the `.evir` sidecar carried
nothing, and a backend other than C++ had nothing to lower. It is built here instead,
while the method is lowered, so every later build_ir pass (shape transitions, arg
ops, coercion, symbols, drops, site marks) treats it exactly as a body the developer
wrote:

    _ev_copy := CREATE Owner()                       // the zero-argument INIT, or, for a
                                                     //   template with T fields, the INIT
                                                     //   taking exactly them:
                                                     //   CREATE Owner(DUPLICATE .held)
    _ev_copy.f = .f                                  // a value field
    IF .g IS VALID THEN { _ev_copy.g := DUPLICATE .g }   // an owning class field
    ELSE { _ev_copy.g = EMPTY }                      //   (the INIT may have set it)
    RETURN (_ev_copy)

Fields are copied ancestor-first (the EXTENDS chain, oldest first) then the owner's
own, in source order. A CONSTANT is not an instance field; a REFERENCE field is
non-owning and is not transferred. The ancestor walk stops at the first ancestor
this module does not declare — a dependency's private layout is not ours to copy.

`_ev_copy` is spelled with a leading underscore, which no source identifier may
carry, so it cannot collide with a field or parameter.
"""

from __future__ import annotations

from compiler.common.resolved_type import (
    LANGUAGE_MODULE,
    RefShape,
    ResolvedType,
    TypeId,
    TypeKind,
)
from compiler.evir import nodes as ir
from compiler.evir.value_shape import ValueShape, classify_value_shape
from compiler.common.supertype_edges import parent_declaration

COPY_LOCAL = "_ev_copy"
_BOOLEAN = ResolvedType(TypeKind.PRIMITIVE, TypeId("boolean", None, LANGUAGE_MODULE))


def _stamped(b, node):
    """Does:    stamps a synthesized node with its value shape, exactly as lower_expr
             stamps a node lowered from source.
    When:    on every node synthesize_auto_clone_body builds, so later passes read it as
             they would a written one.
    Expects: b: the builder, for its type universe. node: a newly built IR expression.
    Returns: the node itself when its shape is VALUE, otherwise a copy carrying
             `value_shape`.
    Mutates: nothing; the input node is never changed.
    Fails:   never.
    Errors:  never.
    """
    shape = classify_value_shape(node, b.u, ctx=b)
    if shape is not ValueShape.VALUE:
        import dataclasses as _dc

        node = _dc.replace(node, value_shape=shape)
    return node


def _clone_fields(b, owner) -> list:
    """Does:    collects the fields an AUTO clone() copies: the EXTENDS ancestors' fields,
             oldest ancestor first, then the owner's own, each in source order.
    When:    synthesize_auto_clone_body.
    Expects: b: the builder. owner: the class declaration being cloned.
    Returns: the lowered IrFields, CONSTANTs left out. The walk stops at the first
             ancestor this module does not declare, the same stop the emitter's walk made
             over `ir.root.classes`: a dependency's private layout is not ours to copy.
    Mutates: b._type_params, set to each ancestor's own type parameters while its fields
             are lowered, and restored afterwards even when lowering raises.
    Fails:   never.
    Errors:  none of its own; an error lowering a field propagates.
    """
    by_name = getattr(b, "_root_class_decls", {}) or {}
    chain = []
    anc = parent_declaration(owner, by_name)
    while anc is not None and anc not in chain:  # an EXTENDS cycle is refused upstream
        chain.append(anc)
        anc = parent_declaration(anc, by_name)
    saved_tp = b._type_params
    fields: list = []
    try:
        for decl in list(reversed(chain)) + [owner]:
            # An ancestor's field types are written in the ancestor's own scope.
            b._type_params = (
                tuple(getattr(decl, "type_params", None) or ()) if decl is not owner else saved_tp
            )
            fields.extend(
                b.lower_field(f)
                for f in (decl.fields or [])
                if not getattr(f, "is_constant", False)
            )
    finally:
        b._type_params = saved_tp
    return fields


def _is_owning_class(t) -> bool:
    """Does:    tests whether a field's type is an owning heap-class handle, the kind a deep
             copy must DUPLICATE.
    When:    synthesize_auto_clone_body, choosing between a DUPLICATE and a plain copy.
    Expects: t: the field's ResolvedType, or None.
    Returns: True for a bare CLASS or INTERFACE; False for None, for an array or other
             wrapper (whose own copy is already deep), and for every other kind.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return t is not None and not t.is_wrapper and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE)


def _field_loaded_init(b, owner) -> tuple:
    """Does:    finds the INIT the copy is constructed through, and the fields it loads.
    When:    synthesize_auto_clone_body.
    Expects: b: the builder, inside the method. owner: the class being cloned: a template, an
             instantiation of one (its `template_id` names the template among this module's
             classes), or neither.
    Returns: `(names, params)`: the type-parameter fields the template's argument-loaded INIT
             takes (common.auto_clone_init), in declaration order, and that INIT's parameter
             types resolved in the owner's scope; `((), ())`, the zero-argument INIT, when the
             template has no such field or there is no template.
    Mutates: nothing.
    Fails:   returns `((), ())` when no single INIT loads the fields; the analyzer has
             refused that class (E6056) before build_ir runs.
    Errors:  none of its own; an error resolving a parameter type propagates.
    """
    from compiler.common.auto_clone_init import all_inits, field_loaded_init

    generic = owner if getattr(owner, "type_params", None) else None
    tid = getattr(owner, "template_id", None)
    if generic is None and tid:
        cand = (getattr(b, "_root_class_decls", {}) or {}).get(str(tid).rsplit(":", 1)[-1])
        generic = cand if getattr(cand, "type_params", None) else None
    fields, index = field_loaded_init(generic)
    if not fields or index is None:
        return (), ()
    inits = all_inits(owner)
    if index >= len(inits):
        return (), ()
    return tuple(f.name for f in fields), b._decl_param_types(inits[index])


def synthesize_auto_clone_body(b, span: ir.Span) -> tuple:
    """Does:    builds the body of `AUTO METHOD clone() { }` as EvIR: create a copy, copy
             each field into it, return it.
    When:    _lower_method_inner, lowering an AUTO clone(), so every later build_ir pass
             treats the body as one the developer wrote.
    Expects: b: the builder, inside the method (`_enter` has run: `_cur_class`,
             `_self_type`, `_scope` are set). span: the method's span, given to every
             node.
    Returns: the statements as a tuple: an `_ev_copy` IrLet from the zero-argument INIT or,
             for a template with type-parameter fields, from the INIT that takes exactly those
             fields, given a DUPLICATE of each (_field_loaded_init); then, for every other field,
             a plain assignment per value field, `IF .g IS VALID THEN DUPLICATE ELSE EMPTY`
             per owning class field, and the RETURN. A REFERENCE field is non-owning and
             is not copied.
    Mutates: declares `_ev_copy` in b._scope.
    Fails:   never.
    Errors:  AssertionError when called outside a class method: a compiler bug, never a
             user error.
    """
    owner = b._cur_class
    self_t = b._self_type
    assert owner is not None and self_t is not None and self_t.decl is not None
    b._scope[COPY_LOCAL] = self_t

    def copy_ref():
        """Does:    builds a read of the `_ev_copy` local.
        When:    wherever the body names the copy: each assignment's target and the
                 RETURN.
        Expects: nothing; it closes over the builder, the owner's type and the span.
        Returns: a new stamped IrVarRef on every call, so no node is shared between
                 statements.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return _stamped(
            b, ir.IrVarRef(name=COPY_LOCAL, binding=ir.Binding.LOCAL, type=self_t, span=span)
        )

    def self_field(f):
        """Does:    builds a read of one of the receiver's fields, `.f`.
        When:    copying a field, and testing an owning field with IS VALID.
        Expects: f: the lowered IrField.
        Returns: a new stamped IrFieldRead on IrSelf.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        obj = _stamped(b, ir.IrSelf(type=self_t, span=span))
        return _stamped(b, ir.IrFieldRead(obj=obj, field=f.name, type=f.type, span=span))

    def assign(f, value, kind):
        """Does:    builds the assignment of one field of the copy: `_ev_copy.f = value`
                 (VALUE) or `_ev_copy.f := value` (DEEP).
        When:    copying each field.
        Expects: f: the IrField being copied. value: the expression assigned. kind: the
                 AssignKind.
        Returns: an IrAssign rooted at the `_ev_copy` local, with the field read as its
                 left-hand side.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        lhs = _stamped(b, ir.IrFieldRead(obj=copy_ref(), field=f.name, type=f.type, span=span))
        return ir.IrAssign(
            name=COPY_LOCAL,
            self_root=False,
            chain=(f.name,),
            value=value,
            kind=kind,
            lhs_chain=lhs,
            target_type=f.type,
            binding=ir.Binding.LOCAL,
            span=span,
        )

    loaded, init_params = _field_loaded_init(b, owner)
    all_fields = _clone_fields(b, owner)
    by_name = {f.name: f for f in all_fields}
    args = tuple(
        _stamped(b, ir.IrDuplicate(value=self_field(by_name[n]), type=by_name[n].type, span=span))
        for n in loaded
    )
    create = _stamped(
        b,
        ir.IrCreate(
            cls=self_t.decl,
            type_args=tuple(self_t.args),
            args=args,
            type=self_t,
            span=span,
            init_params=init_params,
        ),
    )
    stmts: list = [
        ir.IrLet(name=COPY_LOCAL, type=self_t, init=create, kind=ir.AssignKind.DEEP, span=span)
    ]
    for f in all_fields:
        if f.ref_shape is not RefShape.NONE:
            continue  # non-owning — not transferred
        if f.name in loaded:
            continue  # constructed with its clone by the INIT above
        if _is_owning_class(f.type):
            dup = _stamped(b, ir.IrDuplicate(value=self_field(f), type=f.type, span=span))
            cond = _stamped(b, ir.IrIsValid(subject=self_field(f), type=_BOOLEAN, span=span))
            stmts.append(
                ir.IrIf(
                    clauses=(ir.IrClause(cond=cond, body=(assign(f, dup, ir.AssignKind.DEEP),)),),
                    else_body=(assign(f, ir.IrNone(type=f.type, span=span), ir.AssignKind.VALUE),),
                    span=span,
                )
            )
            continue
        stmts.append(assign(f, self_field(f), ir.AssignKind.VALUE))
    stmts.append(ir.IrReturn(value=copy_ref(), span=span))
    return tuple(stmts)
