# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/stamp_pipe_subscripts.py — which `arr[i]` is a PIPE.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# An `Array[T]` subscript is two different things:
#
#   • a PIPE-XOR producer — `IF arr[i] THEN`, `WHILE arr[i]`, `v, s = arr[i]` —
#     where the FAILURE of an out-of-range index is an outcome the program reads
#     (I.J.ii(c.ii): "arr[i] on a collection whose subscript is pipe-XOR is
#     itself a qualifying pipe-call condition"); it lowers to `subscript()`;
#   • a VALUE read — every other `arr[i]` — where an out-of-range index is a
#     precondition violation and must raise the IndexOutOfBoundsError PANIC
#     (I.J.i(f)); it lowers to `operator []`, the accessor that panics.
#
# Both used to lower to `subscript()`, and a value read took the success slot of
# a tuple nobody checked: out of range, that slot is null, and the read was a
# memory fault. This pass stamps `IrIndex.pipe` on the subscripts in pipe
# position, so the decision is made here and the emitter only renders it.
# ─────────────────────────────────────────────────────────────────────────────
"""Stamp `IrIndex.pipe` on every subscript a pipe construct consumes."""

from __future__ import annotations

import dataclasses as dc
from typing import TYPE_CHECKING, Any

from compiler.evir import nodes as ir
from .drop_insertion import _rebuild_nested

if TYPE_CHECKING:
    from ..module import IrModule


def _piped(e):
    """Does:    marks one pipe producer as a pipe subscript, when it is one.
    When:    _walk_body, on the producer of an IrPipeIf, an IrPipeWhile or an IrMultiAssign.
    Expects: e: the producer expression.
    Returns: a copy of `e` with `pipe=True` when it is an IrIndex not yet marked; otherwise `e`
             itself, unchanged.
    Mutates: nothing; IR nodes are frozen and replaced, never changed.
    Fails:   never.
    Errors:  never.
    """
    return dc.replace(e, pipe=True) if isinstance(e, ir.IrIndex) and not e.pipe else e


def _walk_body(body):
    """Does:    stamps the pipe subscripts in one statement body and in every body nested inside it.
    When:    _map, on a method body; _map_host, on a cleanup body; and itself, through
             _rebuild_nested, for each nested scope-body.
    Expects: body: a tuple of IR statements, or None or empty.
    Returns: the rebuilt body as a tuple. A None or empty body is returned as given.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not body:
        return body
    out = []
    for s in body:
        if isinstance(s, (ir.IrPipeIf, ir.IrPipeWhile)):
            s = dc.replace(s, call=_piped(s.call))
        elif isinstance(s, ir.IrMultiAssign):
            s = dc.replace(s, rhs=_piped(s.rhs))
        out.append(_rebuild_nested(s, lambda b, _r: _walk_body(b)))
    return tuple(out)


def _map(m):
    """Does:    stamps the pipe subscripts in one method-like member's body.
    When:    _map_host, on each method, operator, helper, extra INIT and the INIT.
    Expects: m: an IR method-like node with a `body`, or None.
    Returns: a copy with the walked body; `m` itself when it is None or has no body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if m is None or getattr(m, "body", None) is None:
        return m
    return dc.replace(m, body=_walk_body(m.body))


def _map_host(h):
    """Does:    stamps the pipe subscripts in every body one class, namespace, struct or conversion
             host carries.
    When:    stamp_pipe_subscripts, on each host of the module.
    Expects: h: the host IR node; any of `methods`, `operators`, `helpers`, `extra_inits`, `init`
             and `cleanup` it lacks is skipped.
    Returns: a copy with the rebuilt members, or `h` itself when it carries none of them.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    changes: dict[str, Any] = {}
    for f in ("methods", "operators", "helpers", "extra_inits"):
        seq = getattr(h, f, None)
        if seq:
            changes[f] = tuple(_map(m) for m in seq)
    if getattr(h, "init", None) is not None:
        changes["init"] = _map(h.init)
    if getattr(h, "cleanup", None):
        changes["cleanup"] = _walk_body(h.cleanup)
    return dc.replace(h, **changes) if changes else h


def stamp_pipe_subscripts(root: "IrModule") -> "IrModule":
    """Does:    returns `root` with `pipe=True` on every IrIndex that is the producer of an
             IrPipeIf, an IrPipeWhile or an IrMultiAssign.
    When:    build_ir, after the deps are lowered and before every shape pass, so a pipe
             subscript lowers to `subscript()` and a value read to the panicking `operator []`.
    Expects: root: the lowered IrModule.
    Returns: a copy of the module with its classes, namespaces, structs and conversions rebuilt,
             or `root` itself when it has none of them.
    Mutates: nothing.
    Fails:   never; a subscript in any other position is left a value read.
    Errors:  never.
    """
    changes: dict[str, Any] = {}
    for f in ("classes", "namespaces", "structs", "conversions"):
        seq = getattr(root, f, None)
        if seq:
            changes[f] = tuple(_map_host(h) for h in seq)
    return dc.replace(root, **changes) if changes else root
