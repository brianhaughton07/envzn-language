# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/lambda_captures.py — what a lambda reads from its enclosing frame.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""The captures of one lambda (IrLambda.captures, translate/REQUEST_derived_e4_lambda_creation.md).

A backend with no closures of its own lays a lambda's environment out from this list. Each
entry is a binding the body reads from the frame the lambda is written in: a local, a
parameter, an enclosing lambda's parameter, or the enclosing object. Every one is held by
reference: a V1 lambda cannot outlive the call it is passed to (I.F.v(c)).

The order is first read first, pre-order over the lowered body with fields in declaration
order. A nested lambda stands for what it reaches in this frame, in its own capture order,
at the place it is written. `self` takes its place at the first field read, implicit-self
call, SUPER call or explicit receiver read.
"""

from __future__ import annotations

from .. import nodes as ir
from ..ir_walker import _is_ir_node, child_field_names

_SELF_CALLS = (ir.CallKind.SELF, ir.CallKind.SUPER)
_FRAME_BINDINGS = (ir.Binding.LOCAL, ir.Binding.PARAM)


def lambda_captures(params, body, outer, self_type) -> tuple:
    """Does:    lists the bindings a lambda body reads from its enclosing frame.
    When:    the builder's _lower_LambdaExpr, once the body is lowered (a nested lambda's
             captures are already stamped by then).
    Expects: params: the lambda's parameter names. body: its lowered body, an IrExpr or a
             tuple of IrStmts. outer: name → ResolvedType of every binding the enclosing
             frame holds where the lambda is written (locals, parameters, an enclosing
             lambda's parameters). self_type: the enclosing object's type, or None.
    Returns: a tuple of IrCapture in first-read order, each name once. A name read here is a
             capture only when `outer` holds it and it is not one of `params`: Envzn has no
             shadowing, so a name the body declares is never in `outer`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    own = set(params)
    out: list = []
    seen: set = set()

    def add_self():
        """Does:    records `self` as a capture, once.
        When:    the body reads a field, calls an implicit-self or SUPER method, names `self`,
                 or holds a nested lambda that captured `self`.
        Expects: nothing; it closes over `out`, `seen` and self_type.
        Returns: None.
        Mutates: out and seen, the first time only.
        Fails:   never.
        Errors:  never.
        """
        if "self" not in seen:
            seen.add("self")
            out.append(ir.IrCapture(name="self", type=self_type, is_self=True))

    def add(name, binding):
        """Does:    records one frame binding as a capture, once.
        When:    the body reads a local or parameter, or a nested lambda captured one.
        Expects: name: the binding's name. binding: its ir.Binding (LOCAL or PARAM).
        Returns: None. A name `outer` does not hold, or one of the lambda's own `params`,
                 is not a capture and is skipped.
        Mutates: out and seen, the first time a capturable name is read.
        Fails:   never.
        Errors:  never.
        """
        if name not in seen and name in outer and name not in own:
            seen.add(name)
            out.append(ir.IrCapture(name=name, type=outer[name], binding=binding))

    def walk(n):
        """Does:    visits one lowered node pre-order and records what it reads from the frame.
        When:    once per top-level node of the body, then recursively over its IR children
                 in field-declaration order.
        Expects: n: an IR node (a dataclass of evir.nodes).
        Returns: None. A nested IrLambda contributes its own stamped captures and is not
                 descended into.
        Mutates: out and seen, through add and add_self.
        Fails:   never.
        Errors:  never.
        """
        if isinstance(n, ir.IrLambda):
            for c in n.captures:
                if c.is_self:
                    add_self()
                else:
                    add(c.name, c.binding)
            return
        if isinstance(n, ir.IrSelf):
            add_self()
        elif isinstance(n, ir.IrVarRef):
            if n.binding is ir.Binding.SELF_FIELD:
                add_self()
            elif n.binding in _FRAME_BINDINGS:
                add(n.name, n.binding)
        elif isinstance(n, ir.IrCall) and n.kind in _SELF_CALLS:
            add_self()
        for f in child_field_names(type(n)):
            v = getattr(n, f)
            for x in v if isinstance(v, tuple) else (v,):
                if _is_ir_node(x):
                    walk(x)

    for node in body if isinstance(body, tuple) else (body,):
        if _is_ir_node(node):
            walk(node)
    return tuple(out)
