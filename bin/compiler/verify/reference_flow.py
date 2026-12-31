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
#   outlive the holder, whether or not the holder is read afterwards.
#
#   The walk is `ref_lifecycle`'s, shared with `shared_ref_flow`; this module
#   supplies only which fields retain. SHARED fields are not here — they have
#   their own entry point and E3048. WEAK fields are not here — a weak
#   reference is checked at every use, so outliving its target is its design.
#
#   FIRES (the census over clean code reads zero):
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
    "new_object_binds",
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
    return walk(evir, cfgs, reference_summary(evir), defer_kept=True) + new_object_binds(evir, cfgs)


# ── an INIT that binds a caller's holder into the object it builds (gh #731) ──
#
#   `INIT(MUTABLE REFERENCE WG st) { REFERENCE G u =@ .g; st.r =@ u }` leaves the caller's
#   `w.r` referring into the new object, so `w` is a holder of that object (I.I.i(b)).
#   retention_flow.param_bind_summary records it as a ParamBind whose source is -1 (the new
#   object). At each CREATE whose INIT records one, the holder argument must not outlive the
#   new object, on either exit of the INIT (m3-checker-redesign.md §3.5):
#     (a) the PANIC exit frees the half-built object while the holder lives. Any statement
#         of the INIT that may throw (ir_cfg._stmt_may_throw, the CFG's own exceptional-edge
#         fact, or a PANIC) counts, even one before the bind: m3 §5 O1 (RT_1.ok_control) is
#         refused in v1 by design. Only a temporary holder, which dies with the statement,
#         is exempt.
#     (b) the normal exit: the new object is the owner and the holder argument the holder,
#         judged by the same _decide the let-holder `W d := CREATE W(src)` meets (holder
#         declared after its owner in the same or an inner scope). A new object that is not
#         placed in a local or a SELF field (a temporary, an argument, a RETURN) is judged
#         as a temporary owner. In an INIT, a new object stored in a SELF field whose holder
#         is the INIT's own parameter is passed on: the summary composes it (source -1 at
#         that field), and the outer CREATE is judged instead.


def _init_of(evir, cname, arity: int):
    """Does:    finds the INIT a CREATE of a class with a given argument count runs.
    When:    new_object_binds, for the may-panic fact.
    Expects: evir: the EvIR. cname: the class name. arity: the CREATE's argument count.
    Returns: the list of INIT bodies of that arity across the root and its dependencies (an
             overload set of one arity is unioned, as the summaries do).
    Mutates: nothing.
    Fails:   returns an empty list when no body is in view.
    Errors:  never.
    """
    from .ref_lifecycle import _init_key, _members

    out: list = []
    for mod in (getattr(evir, "root", None), *(getattr(evir, "deps", ()) or ())):
        for c in getattr(mod, "classes", ()) or ():
            if getattr(getattr(c, "id", None), "name", None) != cname:
                continue
            out.extend(m for k, m in _members(c) if k == _init_key(arity))
    return out


def _init_may_panic(inits: list) -> bool:
    """Does:    tells whether an INIT may PANIC, so the object it builds may be freed half-built.
    When:    new_object_binds.
    Expects: inits: INIT bodies from _init_of.
    Returns: True when any statement of any of them is a PANIC or may throw by the CFG's own
             fact (ir_cfg._stmt_may_throw: a call, a CREATE, checked arithmetic), or when no
             body is in view; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from .ir_cfg import _stmt_may_throw
    from .ref_lifecycle import _iter_stmts
    from ..evir import nodes as ir

    if not inits:
        return True
    return any(
        isinstance(st, ir.IrPanic) or _stmt_may_throw(st)
        for ini in inits
        for st in _iter_stmts(getattr(ini, "body", None))
    )


def new_object_binds(evir, cfgs) -> list:
    """Does:    judges every CREATE whose INIT binds a caller's holder argument into the new
             object (gh #731): the holder must not outlive the object it refers into.
    When:    check_module, after the REFERENCE-field walk; tests/test_loan_flow_new_object_bind.py.
    Expects: evir: the EvIR, with `root` and `deps`. cfgs: `{MethodId: IrCfg}` for the root.
    Returns: a list of Verdicts, one per CREATE and holder argument: UNSAFE (E3040) when the
             INIT may PANIC and the holder is not a temporary, or when _decide refuses the new
             object as the owner and the argument as the holder; _decide's CANNOT_DECIDE
             (E3045 / E3046) where it cannot follow them; SAFE otherwise. Empty when no INIT
             binds a caller's holder into its own object.
    Mutates: nothing.
    Fails:   never; a site the walk cannot follow is a CANNOT_DECIDE Verdict.
    Errors:  none of its own; an error from the walk's helpers propagates.
    """
    from compiler.evir.ir_walker import iter_nodes
    from ..evir import nodes as ir
    from .holder_flow import is_array_allocation
    from .ir_cfg import owned_params_by_key
    from .ref_lifecycle import (
        _init_key,
        _judge,
        _Keeps,
        _owner_of,
        _parents,
        _placement,
        _through_aliases,
    )
    from .retention_flow import _call_lookup, param_bind_summary

    pbs = param_bind_summary((evir.root, *(getattr(evir, "deps", ()) or ())))
    if not any(pb.source < 0 for got in pbs.values() for pb in got):
        return []
    classes = {c.id: c for c in (getattr(evir.root, "classes", ()) or ())}
    rsum = reference_summary(evir)
    keeps = _Keeps(evir, rsum)
    owned = owned_params_by_key(evir.root)
    out: list = []
    for mid, cfg in (cfgs or {}).items():
        cls = classes.get(getattr(mid, "owner", None))
        if cls is None:
            continue
        in_init = str(getattr(mid, "name", "")).startswith("INIT")
        key = _init_key(len(getattr(mid, "params", ()) or ())) if in_init else mid.name
        mine = owned.get(mid, frozenset())
        for b in cfg.blocks.values():
            for st in b.stmts:
                if isinstance(st, ir.IrDrop):
                    continue
                for nd in iter_nodes(st):
                    if not isinstance(nd, ir.IrCreate) or is_array_allocation(nd):
                        continue
                    got, args, _r, _s = _call_lookup(nd, pbs)
                    into = sorted(
                        {
                            (pb.holder, pb.holder_path)
                            for pb in got or ()
                            if pb.source < 0 and 0 <= pb.holder < len(args)
                        }
                    )
                    if not into:
                        continue
                    cname = getattr(getattr(nd, "cls", None), "name", None) or "?"
                    panics = _init_may_panic(_init_of(evir, cname, len(args)))
                    place = _placement(st, nd, _parents(st))
                    if place[0] in ("LOCAL", "FIELD"):
                        owner = place
                    else:  # a temporary, an argument, a RETURN: no scope to compare
                        owner = ("TEMP_OWNER", None)
                    for i, hpath in into:
                        arg = args[i]
                        hcls = getattr(
                            getattr(getattr(arg, "type", None), "decl", None), "name", "?"
                        )
                        fld = hpath.lstrip(".") or "<object>"
                        holder = _owner_of(arg)
                        if holder[0] == "TEMP_OWNER":
                            holder = ("TEMP", None)
                        holder = _through_aliases(cfg, holder)
                        if holder[0] == "PARAM" and holder[1] in mine:
                            holder = ("LOCAL", holder[1])
                        hname = holder[1] or "the argument"
                        lead = (
                            f"`{hname}` would outlive the object under construction "
                            f"(`{cname}`) it refers into"
                        )
                        if holder[0] == "TEMP":
                            v, why, code = SAFE, "a temporary holder dies with its statement", 0
                        elif in_init and owner[0] == "FIELD" and holder[0] == "PARAM":
                            v, why, code = SAFE, "passed to callers through this INIT", 0
                        else:  # (b) the normal exit: the let-holder rule
                            v, why, code = _judge(
                                cfg,
                                cls,
                                owner,
                                holder,
                                key,
                                {},
                                rsum,
                                keeps,
                                mine,
                                defer_kept=True,
                            )
                            if v != SAFE:
                                why = f"{lead}: {why}"
                        if v == SAFE and panics and holder[0] != "TEMP":  # (a) the PANIC exit
                            v, code = UNSAFE, 3040
                            why = (
                                f"{lead}: `{cname}`'s INIT may PANIC, which frees the "
                                f"half-built object while `{hname}` still refers into it"
                            )
                        out.append(Verdict(v, why, nd.span, hcls, fld, cls.id.name, code))
    return out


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
