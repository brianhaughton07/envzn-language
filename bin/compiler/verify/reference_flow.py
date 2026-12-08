# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/reference_flow.py — does a REFERENCE field outlive what it
# points at? (hazard 1, escape / dangling)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.reference_flow
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A class with a `REFERENCE` or `MUTABLE REFERENCE` data field holds a borrow,
#   and its own lifetime bounds that borrow's (holder_flow's rule: NO CLASS IS
#   SPECIAL — iterators and views are holders like any other). The source must
#   outlive the holder, whether or not the holder is read afterwards (Brian,
#   2026-09-28).
#
#   The walk is `ref_lifecycle`'s, shared with `shared_ref_flow`; this module
#   supplies only which fields retain. SHARED fields are not here — they have
#   their own entry point and E3048. WEAK fields are not here — a weak
#   reference is checked at every use, so outliving its target is its design.
#
#   FIRES since 2026-09-30, once the census over clean code read zero (Phase 3):
#   `run_verify` reports a PROVEN dangle as E3040, and a site the walk cannot
#   decide as E3045 (a callee whose body cannot be read) or E3046 (the walk
#   cannot name the owner or follow the holder) — never as E3040, which asserts
#   a proof. `record()` still prints every verdict under `EV_REFFLOW` (the census).
# ─────────────────────────────────────────────────────────────────────────────
"""REFERENCE fields — the source must outlive the holder."""

from __future__ import annotations

import os

from compiler.common.resolved_type import RefShape
from .ref_lifecycle import CANNOT_DECIDE, SAFE, UNSAFE, Verdict, retention_summary, walk

__all__ = [
    "SAFE",
    "UNSAFE",
    "CANNOT_DECIDE",
    "Verdict",
    "reference_summary",
    "check_module",
    "record",
]


def _is_reference(field) -> bool:
    """Does:    tests whether a field declaration is a REFERENCE or MUTABLE REFERENCE field.
    When:    ref_lifecycle.retention_summary, as the retaining-field predicate that
             reference_summary hands it.
    Expects: field: a field declaration; one without `ref_shape` reads as RefShape.NONE.
    Returns: True for RefShape.IMMUT or RefShape.MUTABLE; False for SHARED, WEAK and a
             plain field.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return getattr(field, "ref_shape", RefShape.NONE) in (RefShape.IMMUT, RefShape.MUTABLE)


def reference_summary(evir) -> dict:
    """Does:    builds the retention summary for REFERENCE fields.
    When:    check_module, before the walk; tests/test_reference_flow.py.
    Expects: evir: the EvIR, with `root` and `deps`.
    Returns: `{(class_name, member_key): {param_index: field_name}}` for REFERENCE fields;
             empty when no member binds a parameter into one.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from retention_summary propagates.
    """
    return retention_summary(evir, _is_reference)


def check_module(evir, cfgs) -> list:
    """Does:    judges every REFERENCE-field binding site in the root module.
    When:    verify/driver.py run_verify, which fires UNSAFE as E3040 and CANNOT_DECIDE as
             E3045 / E3046; record, for the census; tests/test_reference_flow.py.
    Expects: evir: the EvIR. cfgs: `{MethodId: IrCfg}` for the root.
    Returns: a list of Verdicts, one per site (ref_lifecycle.walk with `defer_kept` True: a
             holder kept by a receiver is left to the marked-holder walk); empty when no
             REFERENCE field retains a parameter.
    Mutates: nothing.
    Fails:   a site the walk cannot follow is a CANNOT_DECIDE Verdict, never left out.
    Errors:  none of its own; it reports nothing, and an error from the walk propagates.
    """
    return walk(evir, cfgs, reference_summary(evir), defer_kept=True)


def record(evir, cfgs) -> None:
    """Does:    prints every REFERENCE-field verdict as a `REFFLOW` line (the census).
    When:    verify/driver.py run_verify, before it fires the verdicts;
             tests/test_verify_instruments.py.
    Expects: evir: the EvIR. cfgs: `{MethodId: IrCfg}` for the root.
    Returns: nothing.
    Mutates: stdout, only when `EV_REFFLOW` is set in the environment.
    Fails:   does nothing when `EV_REFFLOW` is unset; an exception from check_module is
             printed as one `REFFLOW ERROR` line and swallowed.
    Errors:  never.

    A defect in a walk with no verdict to fire yet must not be able to fail a build.
    """
    if not os.environ.get("EV_REFFLOW"):
        return
    try:
        verdicts = check_module(evir, cfgs)
    except Exception as e:  # recorded, never raised
        print(f"REFFLOW ERROR {type(e).__name__}: {e}")
        return
    mod = getattr(getattr(evir, "root", None), "name", "?")
    for v in verdicts:
        where = f"{getattr(v.span, 'file', '?')}:{getattr(v.span, 'line', '?')}"
        print(
            f"REFFLOW {v.verdict} {mod} {v.site_class} {v.holder_class}.{v.field} "
            f"{where} — {v.reason}"
        )
