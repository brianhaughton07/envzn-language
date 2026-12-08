# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/stamp_pipe_subscripts.py — which `arr[i]` is a PIPE.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# An `Array[T]` subscript is two different things (gh #487):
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
    return dc.replace(e, pipe=True) if isinstance(e, ir.IrIndex) and not e.pipe else e


def _walk_body(body):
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
    if m is None or getattr(m, "body", None) is None:
        return m
    return dc.replace(m, body=_walk_body(m.body))


def _map_host(h):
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
    """`root` with `pipe=True` on every `IrIndex` that is the producer of an
    `IrPipeIf`, an `IrPipeWhile` or an `IrMultiAssign`."""
    changes: dict[str, Any] = {}
    for f in ("classes", "namespaces", "structs", "conversions"):
        seq = getattr(root, f, None)
        if seq:
            changes[f] = tuple(_map_host(h) for h in seq)
    return dc.replace(root, **changes) if changes else root
