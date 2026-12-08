# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/verify_call_kind.py — the IR invariant for CallKind.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# WHY AN INVARIANT AND NOT JUST A FIELD. The defect this exists to prevent was
# never "the wrong value was computed" — it was "nobody computed anything, and
# every consumer quietly guessed." `IrCall.kind` only helps if it is TOTAL: one
# unstamped construction site re-creates the ambiguity for whatever reads it, and
# the failure mode is silence, because the emitter has a residual adapter that
# re-derives a plausible answer from `(recv, owner)` nullability.
#
# So the field is not the fix. THIS is the fix: a well-formed module may not
# contain an UNSET call, and a kind may not disagree with the owner it implies.
# The original bug reached a benchmark's clang invocation while golden, smokes,
# negatives and the battery all stayed green; this turns that same class of gap
# into a build-time failure at the point of construction.
#
# Cheap by construction: one read-only walk, no node rebuilding.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from typing import TYPE_CHECKING

from .. import nodes as ir
from ..nodes import CallKind, _KINDS_NEED_OWNER, _KINDS_NO_OWNER
from .errors import IrBuildError

if TYPE_CHECKING:
    from ..module import IrModule


def _walk(node, out: list) -> None:
    """Does:    collects every IrCall reachable from `node`, through its dataclass fields and
             the tuples and lists they hold.
    When:    verify_call_kinds, once per module tree; it recurses into itself.
    Expects: node: an IR node (any dataclass). out: the list to append to.
    Returns: nothing; the calls land in `out`, in walk order.
    Mutates: out, appended with each IrCall found, the node itself before its children.
    Fails:   never; a field that is neither a dataclass nor a tuple or list is skipped.
    Errors:  never.
    """
    if isinstance(node, ir.IrCall):
        out.append(node)
    for f in getattr(node, "__dataclass_fields__", ()):
        v = getattr(node, f, None)
        if isinstance(v, (tuple, list)):
            for x in v:
                if hasattr(x, "__dataclass_fields__"):
                    _walk(x, out)
        elif hasattr(v, "__dataclass_fields__"):
            _walk(v, out)


def _describe(c) -> str:
    """Does:    renders one IrCall as a line for an IrBuildError message.
    When:    verify_call_kinds, listing up to eight offending calls.
    Expects: c: an IrCall.
    Returns: `file:line  name(...)  kind=KIND`, with `<no span>` when the call has no span
             or its span names no file.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    where = f"{c.span.file}:{c.span.line}" if c.span and c.span.file else "<no span>"
    return f"{where}  {c.callee.name}(...)  kind={c.kind.name}"


def verify_call_kinds(root: "IrModule") -> None:
    """Does:    checks the CallKind invariant on a finished module: no IrCall is UNSET, none
             omits an owner its kind requires, none carries an owner its kind forbids.
    When:    build_ir (evir/build_ir/driver.py), on the FINAL tree of the root module and
             of each dependency, after the drops are inserted and before the site stamp.
    Expects: root: an IrModule.
    Returns: nothing.
    Mutates: nothing; one read-only walk.
    Fails:   never.
    Errors:  IrBuildError, listing up to eight offending calls, for the first rule broken
             (UNSET, then a missing owner, then a spurious LAMBDA / FOREIGN owner); the
             stage guard reports it as E9039, so the build fails.

    SELF is the case worth naming: it REQUIRES an owner. Leaving it None is
    exactly what made `resolve_params` fail and blinded normalize_shapes to every
    statement-position call (see nodes.CallKind).
    """
    calls: list = []
    _walk(root, calls)

    unset = [c for c in calls if c.kind is CallKind.UNSET]
    if unset:
        shown = "\n  ".join(_describe(c) for c in unset[:8])
        raise IrBuildError(
            f"{len(unset)} IrCall node(s) reached the end of build_ir with "
            f"kind=UNSET. Every call must state its kind at LOWERING, where the "
            f"AST context that answers the question still exists — a downstream "
            f"consumer cannot recover it from (recv, owner) nullability.\n"
            f"  {shown}"
        )

    missing = [c for c in calls if c.kind in _KINDS_NEED_OWNER and c.callee.owner is None]
    if missing:
        shown = "\n  ".join(_describe(c) for c in missing[:8])
        raise IrBuildError(
            f"{len(missing)} IrCall node(s) name a kind that requires an owner "
            f"but carry owner=None. An unresolvable callee makes "
            f"`shape_queries.resolve_params` return None, which silently disables "
            f"every build_ir normalization pass for that call.\n  {shown}"
        )

    spurious = [c for c in calls if c.kind in _KINDS_NO_OWNER and c.callee.owner is not None]
    if spurious:
        shown = "\n  ".join(_describe(c) for c in spurious[:8])
        raise IrBuildError(
            f"{len(spurious)} IrCall node(s) carry an owner their kind forbids "
            f"(LAMBDA / FOREIGN dispatch on no class). An owner here means "
            f"something guessed one.\n  {shown}"
        )
