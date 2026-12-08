# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/shared_ref_flow.py — does a SHARED MUTABLE REFERENCE outlive
# what it points at? (E3048)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.shared_ref_flow
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A `SHARED MUTABLE REFERENCE` field is a raw `T*`, like any reference
#   (Constitution I.I.vi(c), Brian 2026-09-26). It is sound only if its referent
#   outlives the object holding it. There is NO fallback: the retired design
#   promoted an unprovable one to a refcounted `_ev_shared<T>` owner; now the
#   build fails and the developer redesigns — declares the owner first, keeps
#   the holder in a scope the owner encloses, or `DUPLICATE`s an owned copy.
#
#   The field is bound `.f =@ p` from a parameter, so inside the class the
#   question is unanswerable (hazard 1, shape 1, class PARAM — the forest's
#   DEFER cell). It is answered at every CONSTRUCTION SITE instead:
#
#       1. SUMMARY — which parameter positions of which members feed an SMR
#          field (`retention.py`'s rule, restricted to SMR fields), for this
#          module and its dependencies (dependency bodies via the sidecar).
#       2. At each `CREATE H(arg)` / `recv->setter(arg)` reaching such a
#          position, ROOT the argument to its owner and FOLLOW the new holder
#          until it settles: a local, a moved-into receiver, a self field, or a
#          return.
#       3. DECIDE, over the CFG: the holder must never be used — and never be
#          DROPPED — after its owner is dropped. The drop counts: a holder's
#          destructor may reach its referent (a pool draining jobs that still
#          write into a caller's channel).
#       4. A holder RETURNED from a method is a SUMMARY on that method ("returns
#          a holder of SELF / of param i"), and each caller discharges it the
#          same way — MessageBroker.subscribe's obligation lands on its callers.
#
#   Anything the walk cannot prove is UNSAFE. That is the ruling for this
#   hazard: a gap is a refusal, never a pass.
#
#   The walk itself is `ref_lifecycle` (2026-09-29): SHARED keeps this dedicated
#   entry point — its own field predicate and its own code — and shares the
#   machinery every other reference will use.
# ─────────────────────────────────────────────────────────────────────────────
"""SHARED MUTABLE REFERENCE fields — the referent must outlive the holder."""

from __future__ import annotations

from compiler.common.resolved_type import RefShape
import dataclasses as _dc

from .ref_lifecycle import CANNOT_DECIDE, SAFE, UNSAFE, Verdict, retention_summary, walk

__all__ = ["SAFE", "UNSAFE", "Verdict", "smr_summary", "check_module"]


def _is_smr(field) -> bool:
    """Does:    tests whether a field declaration is a SHARED MUTABLE REFERENCE field.
    When:    ref_lifecycle.retention_summary, as the retaining-field predicate that
             smr_summary hands it.
    Expects: field: a field declaration carrying `ref_shape`.
    Returns: True when its `ref_shape` is RefShape.SHARED; otherwise False.
    Mutates: nothing.
    Fails:   never.
    Errors:  AttributeError when `field` has no `ref_shape`.
    """
    return field.ref_shape is RefShape.SHARED


def smr_summary(evir) -> dict:
    """Does:    builds the retention summary for SHARED MUTABLE REFERENCE (SMR) fields.
    When:    check_module, before the walk.
    Expects: evir: the EvIR, with `root` and `deps`.
    Returns: `{(class_name, member_key): {param_index: field_name}}` for SMR fields; empty
             when no member binds a parameter into one.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from retention_summary propagates.
    """
    return retention_summary(evir, _is_smr)


def check_module(evir, cfgs) -> list:
    """Does:    judges every SMR binding site in the root module.
    When:    verify/driver.py run_verify, which fires each UNSAFE verdict as E3048.
    Expects: evir: the EvIR. cfgs: `{MethodId: IrCfg}` for the root.
    Returns: a list of Verdicts, one per site, with every CANNOT_DECIDE rewritten to UNSAFE;
             empty when no SMR field retains a parameter.
    Mutates: nothing.
    Fails:   never quietly: a site the walk cannot decide is UNSAFE here, because E3048 has
             always refused what it cannot prove.
    Errors:  none of its own; it reports nothing, and an error from the walk propagates.
    """
    return [
        _dc.replace(v, verdict=UNSAFE) if v.verdict == CANNOT_DECIDE else v
        for v in walk(evir, cfgs, smr_summary(evir))
    ]
