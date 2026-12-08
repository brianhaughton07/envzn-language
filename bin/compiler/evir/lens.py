# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/lens.py — which classes are objects, and which methods dispatch.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# LENS_LOWERING_DESIGN.md Phase 2. Three facts read off the EvIR by both the plan
# that decides an executable's dispatchers (verify/dispatch_plan.py) and the
# backend that renders them (cxx_emit/emitter/dispatch.py), so the two can never
# disagree about which class carries a tag or which call a dispatcher decides.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from . import nodes as ir


def is_tagged_class(c) -> bool:
    """Does:    tests whether a class's values carry a tag: an object class or a value class (§2.1,
             amended 2026-11-10).
    When:    is_object_class here; verify/dispatch_plan.py and the C++ emitter's decl_class.py.
    Expects: c: any value; an IR class is the meaningful case.
    Returns: True for an IrClass that is not a primitive, has no type parameters and carries a
             `type_hash`; False otherwise. A template declaration is never a value (its instances
             are, X13). Exactly what a lens can hold, so a dispatcher has a case for each.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        isinstance(c, ir.IrClass)
        and not c.is_primitive
        and not c.type_params
        and c.type_hash is not None
    )


def is_object_class(c) -> bool:
    """Does:    tests whether a class is a tagged class reached through a handle: not a value class.
    When:    is_dispatched here, and verify/dispatch_plan.py.
    Expects: c: any value; an IR class is the meaningful case.
    Returns: True for a tagged class that is not a value class: its methods can dispatch, and the
             drop dispatcher frees it. False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return is_tagged_class(c) and not c.is_value_class


def is_dispatched(m, owner) -> bool:
    """Does:    decides whether a call to `m` is decided by the object's class at run time.
    When:    verify/dispatch_plan.py (which dispatchers an executable needs) and the C++ emitter's
             dispatch.py, decl_method.py and call_free.py (which render them).
    Expects: m: an IR method. owner: the class that declares it.
    Returns: True exactly for the methods C++ made virtual, on an object class: an override (an
             interface method's implementation included), a base some descendant overrides, an
             ABSTRACT method, none with method type parameters. False for a value class's method: it
             is a leaf (E1132), so a dispatcher's case calls its method itself.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        is_object_class(owner)
        and not getattr(m, "type_params", None)
        and bool(m.is_override or getattr(m, "is_base_virtual", False) or m.is_abstract)
    )
