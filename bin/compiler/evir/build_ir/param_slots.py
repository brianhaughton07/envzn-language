# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/param_slots.py — which parameters need storage of their own.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Two methods can share a signature and still differ on whether the body writes
#   a parameter:
#
#       METHOD a(uint64 value) RETURNS uint64 { RETURN value &* 3 }
#       METHOD b(uint64 value) RETURNS uint64 { value = value &* 3   RETURN value }
#
#   C++ never had to say which, because a C++ parameter is an assignable lvalue.
#   A backend whose parameters are VALUES (LLVM: an SSA value has no address and
#   cannot be reassigned) gives `b` a slot and reads it back at every use, and
#   gives `a` nothing. The fact that decides it is in the body; the declaration,
#   the write and each read are three different sentences, and none of them can
#   see the others. So the fact is stated on all three:
#
#     IrParam.reassigned    the declaration — "this parameter needs a slot"
#     IrVarRef.reassigned   each read of such a parameter
#     IrAssign.binding      the write — PARAM, which lowering already stamps from
#                           `_resolve_varref`; this pass only brings a SYNTHESIZED
#                           assignment (built with no resolver in hand) into line
#
#   WHAT COUNTS (translate REQUEST_param_reassigned.md; boundary ruled by Brian,
#   2026-10-13). A parameter is `reassigned` when the body
#     - assigns it: an `IrAssign` whose destination is the parameter, as a bare
#       name or as the root of a chain (`p.x = v`), with any operator;
#     - binds it as an existing-name slot of an `IrMultiAssign` (`p, q = f()`);
#     - takes its address: the operand of an `IrAddressOf` is the parameter, or a
#       field reached from it through VALUE storage only (`&p.x` with `p` a
#       STRUCT / VALUE CLASS — the field lives inside the parameter).
#   The third is wider than "passed as a MUTABLE REFERENCE": an address needs
#   storage whether or not the callee writes through it. It is also narrower than
#   "rooted at the parameter": `&needle.buffer` with `needle` a REFERENCE or a
#   class handle is an address inside what the parameter POINTS at, and an
#   `&arr[i]` is an address inside the array's buffer. Neither asks the parameter
#   itself for storage (19 of the kernel's first 29 hits were that shape).
#   An `IrIndexAssign` THROUGH a parameter is not a write of the parameter — it
#   stores into what the parameter refers to.
#
#   NAME RESOLUTION IS NOT REPEATED HERE. A local may not shadow a parameter
#   (E7015), and a read's `binding` is the resolver's own answer, so "this name is
#   the parameter" is membership in the carrier's `params` and nothing more.
#
#   INERT to the C++ emitter: nothing in `cxx_emit/` reads any of the three.
#   Runs after `coerce_stamp` — the last pass that builds or wraps an expression —
#   so no later pass can mint an unstamped read.
# ─────────────────────────────────────────────────────────────────────────────
"""Stamp `reassigned` on parameters and on their reads."""

from __future__ import annotations
import dataclasses as dc
from typing import TYPE_CHECKING, Any
from compiler.common.resolved_type import TypeKind
from .. import nodes as ir
from ..ir_walker import _is_ir_node, child_field_names, iter_nodes, map_exprs

if TYPE_CHECKING:
    from ..module import IrModule


_IN_PLACE = (TypeKind.STRUCT, TypeKind.VALUE_CLASS)


def _storage_root(e):
    """The node whose OWN storage the lvalue `e` lies in: `e` itself, or — for a
    field read — the object it is a field of, for as long as that object is held
    by value. Stops at the first link that goes through a pointer or an index."""
    while isinstance(e, ir.IrFieldRead):
        t = getattr(e.obj, "type", None)
        if t is None or t.kind not in _IN_PLACE:
            break
        e = e.obj
    return e


def _is_param_ref(e, names) -> bool:
    return isinstance(e, ir.IrVarRef) and e.binding is ir.Binding.PARAM and e.name in names


def written_params(body, names) -> set:
    """The subset of `names` (a carrier's parameter names) that `body` writes or
    takes the address of. See the module header for what counts."""
    out: set = set()
    if not names:
        return out
    for s in body or ():
        for n in iter_nodes(s):
            if isinstance(n, ir.IrAssign):
                if not n.self_root and n.name in names:
                    out.add(n.name)
            elif isinstance(n, ir.IrMultiAssign):
                out.update(sl.name for sl in n.slots if sl.is_existing and sl.name in names)
            elif isinstance(n, ir.IrAddressOf):
                r = _storage_root(n.inner)
                if _is_param_ref(r, names):
                    out.add(r.name)
    return out


def _stamp_stmt(s, names, written):
    """`s` with every read of a written parameter stamped, and every assignment to
    a parameter labelled PARAM."""

    def read(e):
        if _is_param_ref(e, written) and not e.reassigned:
            return dc.replace(e, reassigned=True)
        return e

    s = map_exprs(s, read)
    return _stamp_assigns(s, names)


def _stamp_assigns(node, names):
    """Bring every `IrAssign` under `node` whose destination is a parameter to
    `binding=PARAM`. Source-lowered ones arrive that way; a synthesized one was
    built without a resolver and defaulted to LOCAL."""
    changes = {}
    for field_name in child_field_names(type(node)):  # only fields that can hold a node
        v = getattr(node, field_name)
        if isinstance(v, tuple):
            nv = tuple(_stamp_assigns(x, names) if _is_ir_node(x) else x for x in v)
            if any(a is not b for a, b in zip(nv, v)):
                changes[field_name] = nv
        elif _is_ir_node(v):
            nv = _stamp_assigns(v, names)
            if nv is not v:
                changes[field_name] = nv
    if (
        isinstance(node, ir.IrAssign)
        and not node.self_root
        and node.name in names
        and node.binding is ir.Binding.LOCAL
    ):
        changes["binding"] = ir.Binding.PARAM
    return dc.replace(node, **changes) if changes else node


def _stamp_carrier(c):
    """One body-carrying declaration: an `IrMethod`, an `IrInit`, or an
    `IrConversionOp` (whose single parameter is `from_param`)."""
    single = isinstance(c, ir.IrConversionOp)
    params = (c.from_param,) if single else c.params
    names = frozenset(p.name for p in params)
    if not names or not c.body:
        return c
    written = written_params(c.body, names)
    body = tuple(_stamp_stmt(s, names, written) for s in c.body)
    changes = {}
    if any(a is not b for a, b in zip(body, c.body)):
        changes["body"] = body
    if written:
        new = tuple(dc.replace(p, reassigned=True) if p.name in written else p for p in params)
        if single:
            changes["from_param"] = new[0]
        else:
            changes["params"] = new
    return dc.replace(c, **changes) if changes else c


def _is_carrier(n) -> bool:
    if isinstance(n, ir.IrConversionOp):
        return True
    ps = getattr(n, "params", None)
    return (
        isinstance(ps, tuple) and hasattr(n, "body") and all(isinstance(p, ir.IrParam) for p in ps)
    )


def _map_decls(node):
    """Walk the DECLARATION layer only — a statement or an expression is a
    carrier's business, never a carrier itself, so the walk stops there."""
    if isinstance(node, (ir.IrExpr, ir.IrStmt)):
        return node
    if _is_carrier(node):
        return _stamp_carrier(node)
    changes = {}
    for field_name in child_field_names(type(node)):  # only fields that can hold a node
        v = getattr(node, field_name)
        if isinstance(v, tuple):
            nv = tuple(_map_decls(x) if _is_ir_node(x) else x for x in v)
            if any(a is not b for a, b in zip(nv, v)):
                changes[field_name] = nv
        elif _is_ir_node(v):
            nv = _map_decls(v)
            if nv is not v:
                changes[field_name] = nv
    return dc.replace(node, **changes) if changes else node


def stamp_param_slots(root: "IrModule") -> "IrModule":
    """Stamp `IrParam.reassigned`, `IrVarRef.reassigned` and the PARAM binding of
    an assignment's destination across every body in `root`. Deps are not
    rewritten: they are already-lowered signatures and their own build stamped
    them."""
    # `Any`-valued on purpose: the fields rewritten are whichever of IrModule's
    # declaration tuples hold a carrier, chosen by reflection, and mypy checks a
    # `**dict` against EVERY field of the dataclass (its `name: str` included).
    changes: dict[str, Any] = {}
    for field_name in child_field_names(type(root)):  # only fields that can hold a node
        v = getattr(root, field_name)
        if isinstance(v, tuple):
            nv = tuple(_map_decls(x) if _is_ir_node(x) else x for x in v)
            if any(a is not b for a, b in zip(nv, v)):
                changes[field_name] = nv
    return dc.replace(root, **changes) if changes else root
