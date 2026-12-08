# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/shape_flow.py — the verify-phase SHAPE-MATCH invariant.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Walks each argument→parameter consumer edge of the constructed EvIR and checks
# that the argument's PRODUCER representation shape (`value_shape`, stamped by
# build_ir) is BRIDGEABLE to the shape the parameter requires (`param_value_shape`).
# An unbridgeable edge is exactly the class of defect where the emitter would lower
# a value into a slot whose C++ shape it does not fit — clang then rejects it
# (the borrow-ABI family: the emitter emitting illegal C++). Catching it
# HERE turns a clang-error (E9028, downstream, opaque) into a located compiler-
# internal diagnostic, the analog of clang's own "reference cannot bind" rule.
#
# SAFETY: additive and golden-neutral. The bridge relation accepts every transition
# the object-shape adapter already performs, so every edge the current corpus emits
# passes — the invariant fires only on genuinely-unbridgeable IR (a future shape
# regression), never on clean code. Enforcement is root-only: run_verify passes
# no deps, so callee params are resolved from `evir.root`'s own methods (the
# `EV_SHAPE_DEPS` census indexes deps; see the ENFORCEMENT STAYS ROOT-ONLY note in
# verify/driver.py). A call whose callee can't be resolved (a dep method, a free
# function / FOREIGN / lambda) is UNDECIDABLE here and skipped, exactly as
# escape_flow leaves PARAM/UNKNOWN to the structural verdict.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.evir import nodes as ir
from compiler.evir import shape_queries as sq
from compiler.common.resolved_type import ValueShape
from compiler.evir.value_shape import param_value_shape
from compiler.evir.ir_walker import iter_nodes

if TYPE_CHECKING:
    from compiler.evir.module import IrModule
    from compiler.common.type_universe import TypeUniverse


# ── the bridge relation — validated 0-false-positive over the whole corpus ─────
# Semantic, keyed on what the CONSUMER shape can be produced FROM (the transitions
# the object-shape adapter realises):
#   • consumer VALUE      — any producer: a handle moves/copies its pointee, a
#                           value-ref/borrow reads/derefs, a value copies. (`format`
#                           opaque args, `push`/`append`/`add` by-value slots.)
#   • consumer VALUE_REF  — any producer: bind `const T&` — materialise a temp from
#                           a VALUE, deref a BORROW, bind a handle's referent.
#   • consumer BORROW     — OWNING (`.get()`) / VALUE_REF (`&`) / BORROW (pass): a
#                           pointer to an existing object. NOT from a bare VALUE
#                           (no object to point at → address-of-temporary).
#   • consumer OWNING     — ONLY from OWNING (identity/move). A BORROW raw pointer
#                           cannot become an owning handle without an explicit
#                           clone/adopt, nor can a value-ref — THIS is the
#                           defect class the invariant catches.
def _bridgeable(producer: ValueShape, consumer: ValueShape, arg_type=None) -> bool:
    """Does:    decides whether a producer shape can be lowered into a consumer shape (the
             bridge relation above).
    When:    iter_shape_edges, for every arg→param edge; tests/test_shape_invariant.py.
    Expects: producer: the argument's value_shape. consumer: the parameter's required
             shape. arg_type: the argument's ResolvedType, or None.
    Returns: True for a VALUE or VALUE_REF consumer; for BORROW, True unless the producer
             is a bare VALUE — which still bridges when it is a VALUE CLASS, a 1-D array
             or an SSO array (its address is taken); for OWNING, True only from
             OWNING.
    Mutates: nothing.
    Fails:   a VALUE producer with no `arg_type` never bridges to BORROW.
    Errors:  never.
    """
    if consumer in (ValueShape.VALUE, ValueShape.VALUE_REF):
        return True
    if consumer is ValueShape.BORROW:
        # A VALUE CLASS value bridges to a borrow: the emitter takes its address
        # (`a.equals(&b)`) or, for a temporary, `_ev_borrow_of(VPt(4))` — so
        # `a->equals(b)` against `equals(REFERENCE VPt other)` lowers.
        if producer is ValueShape.VALUE and arg_type is not None:
            from compiler.common.resolved_type import TypeKind

            # A 1-D array IS the value class `NativeArray[T]`: it borrows the
            # same way, by its address.
            if arg_type.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY):
                return True
            return arg_type.kind is TypeKind.VALUE_CLASS
        return producer is not ValueShape.VALUE
    return producer is ValueShape.OWNING  # consumer OWNING


def iter_shape_edges(root: "IrModule", u: "TypeUniverse", deps=()):
    """Does:    yields every resolvable arg→param edge of every IrCall in `root`, with
             whether its shapes bridge.
    When:    check_module_shapes; verify/driver.py run_verify's `EV_SHAPE_VERIFY` census.
    Expects: root: the root IrModule. u: the TypeUniverse. deps: dependency IrModules whose
             methods also resolve callees (default root-only).
    Returns: a generator of `(site, arg, index, producer_shape, consumer_shape, bridged)`.
             An argument with no `value_shape` reads as VALUE; an argument past the last
             parameter maps to it only when it is variadic.
    Mutates: nothing.
    Fails:   skips a call whose callee does not resolve, and an argument past a
             non-variadic parameter list (a default arg / vararg tail).
    Errors:  never.

    `deps` IS THE FIX, AND IT IS NOT COSMETIC. This indexed `(root,)` alone while
    three siblings — `normalize_shapes`, `normalize_arg_ops`,
    `normalize_value_derefs` — already pass `(root, *deps)`. An unresolved callee
    makes `resolve_params` return None and the edge is SKIPPED ENTIRELY, never
    checked, so a cross-module call was silently exempt from the shape-match
    invariant. Measured: 629 of 1,243 resolution failures are this one missing
    argument.

    The signature keeps a root-only DEFAULT so a caller must opt in. Passing deps was
    gated on a measurement, not on confidence: every newly-checked edge is a potential
    refusal that stops a build, and the justification for enforcing the invariant —
    "the bridge relation was validated 0-unbridgeable over the whole corpus" — had been
    established over ROOT-ONLY edges, so the new ones were never in the validated set.
    Re-measured across 10 modules via `EV_SHAPE_VERIFY`: 250 -> 830 edges checked,
    UNBRIDGED 0 -> 0. Today `verify/driver.py` passes deps only to that census (under
    `EV_SHAPE_DEPS`); enforcement stays root-only, because three golden modules do
    produce unbridged VALUE->BORROW edges (the driver's comment says why).
    """
    idx = sq.index_methods((root, *(deps or ())))
    for node in iter_nodes(root):
        if not isinstance(node, ir.IrCall):
            continue
        params = sq.resolve_params(node.callee, idx)
        if params is None:
            continue
        for i, arg in enumerate(node.args):
            if i < len(params):
                p = params[i]
            elif params and params[-1].variadic:
                p = params[-1]
            else:
                continue  # arity slop (default arg / vararg tail)
            consumer = param_value_shape(p, u)
            producer = getattr(arg, "value_shape", ValueShape.VALUE)
            yield (
                node,
                arg,
                i,
                producer,
                consumer,
                _bridgeable(producer, consumer, getattr(arg, "type", None)),
            )


def check_module_shapes(root: "IrModule", u: "TypeUniverse", deps=()):
    """Does:    yields the unbridgeable edges — the shape-match violations.
    When:    verify/driver.py run_verify: enforced root-only through `_fire_shape`, and
             listed by the `EV_SHAPE_VERIFY` census; tests/test_shape_invariant.py.
    Expects: root: the root IrModule. u: the TypeUniverse. deps: dependency IrModules for
             callee resolution (default root-only).
    Returns: a generator of `(site, arg, index, producer_shape, consumer_shape)`; empty on
             clean IR.
    Mutates: nothing.
    Fails:   an unresolvable call is skipped, never reported (iter_shape_edges).
    Errors:  never; its caller raises ShapeMismatchError, which the stage guard reports
             as E9039.
    """
    for site, arg, i, prod, cons, bridged in iter_shape_edges(root, u, deps):
        if not bridged:
            yield (site, arg, i, prod, cons)
