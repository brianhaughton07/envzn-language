# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/retention.py — THE rule for "does this parameter's borrow escape?"
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.retention
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   One question, asked by two phases at two different times:
#
#       *Which parameter positions does this member RETAIN — store the borrow of,
#        into a field, so it outlives the call?*
#
#   `analyze/temporary_borrow_diagnostics.py` asks it of an AST `MethodDecl` /
#   `InitDecl`, because E3021 must reject a dangling temporary before IR exists.
#   `verify/retention_flow.py` asks it of an `IrInit` / `IrMethod`, because the
#   loan model runs on the IR CFG and a dependency's bodies arrive as IR from its
#   `.evir` sidecar (Part D.3). Same question, two node vocabularies.
#
# ── Why the rule lives in the SHARED ROOT ────────────────────────────────────
#   `verify/` imports from `evir/` and from itself — it has ZERO edges into
#   `analyze/`, and this is not the change that should open one. The root
#   (`primitives.py`, `conversions.py`, `ast_nodes.py`, …) is where a fact two
#   phases both need already lives. Same shape as `primitives.BORROW_PARAM_CLASS_NAMES`
#   and `ALWAYS_PRESENT_TYPE_NAMES`: a fact consulted across a phase boundary
#   belongs in one place, next to its reason.
#
#   This module imports NOTHING. The node-shaped half — "which names are the
#   source of a self-field `=@`?" — stays with each caller, because only the
#   caller knows its node types. What arrives here is already shape-free.
#
# ── Why one rule and not two implementations ─────────────────────────────────
#   Because the cost of two is measured. The Part-D.3 spike wrote a second
#   BLITTABILITY walk over IR to test whether the sidecar was sufficient; it
#   disagreed with the analyzer on 26 of 98 types, calling `Lock` and all 13
#   `Atomic*` byte-copyable, because it re-derived the RULE instead of re-reading
#   the DATA. Re-reading a node in a second vocabulary is fine and is what the
#   two extractors do. Re-deciding is not, and that is what this module prevents.
#
# ── The widening (gh #191) ───────────────────────────────────────────────────
#   The predicate this replaces gated on the `REFERENCE` KEYWORD:
#
#       ref_params = {p.name for p in params
#                     if p.is_reference or p.is_mutable_reference}
#       if not ref_params: return set()          # <- the miss
#
#   That is a NAME standing in for a SHAPE, and it missed 13 of the 16 retaining
#   positions in the tree — every one a plain param whose borrow is stored anyway:
#
#       CLASS ArrayIterator[T] {
#           PRIVATE REFERENCE T[] source
#           INIT(T[] source) { .source =@ source }     // retained; no keyword
#       }
#
#   The FIELD is `REFERENCE`; the PARAM need not be, because `=@` is what does the
#   retaining. So E3021 — "a temporary passed where the callee RETAINS the borrow"
#   — could not see `CREATE ArrayIterator(<temporary>)` at all. Dropping the gate
#   is a strict STRENGTHENING of an existing diagnostic, independent of #191.
#
#   Measured before the change (read-only over the nine shipped `.evir` sidecars):
#   16 retaining positions, of which 3 were visible to the old keyword gate. No
#   corpus site passes a true temporary into one, so the widening rejects nothing
#   that exists today — it closes the hole for what a developer may write next.
# ─────────────────────────────────────────────────────────────────────────────
"""The retained-borrow rule — one decision, consumed by analyze/ and verify/."""

from __future__ import annotations

from typing import Iterable


def retaining_indices(
    param_names: Iterable[str], refbind_source_names: Iterable[str]
) -> frozenset[int]:
    """Does:    lists the parameter INDICES a member retains.
    When:    verify/retention_flow.retaining_indices, on an IrInit / IrMethod;
             analyze/temporary_borrow_diagnostics._retaining_indices, on an AST member,
             for E3021; retaining_names.
    Expects: param_names: the member's parameters, in declaration order. refbind_source_names:
             every name appearing as the SOURCE of a self-field `=@` (`.field =@ <name>`)
             anywhere in the member's body, nested arms included.
    Returns: the 0-based positions of the parameters whose name is a `=@` source; empty when
             there is no source. An empty name never matches.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    THE RULE: a parameter retained is one whose name is `=@`-stored into a field.
    Not "declared REFERENCE" — that is the keyword, and the keyword is on the
    FIELD. Not "assigned to a field" — a `=` store COPIES or MOVES and creates no
    outliving borrow; only REFBIND aliases the caller's storage.

    Nested position is deliberately not a factor. A `.f =@ p` inside an `IF` arm
    retains exactly as surely as one at the top level: the question is whether the
    body CAN store the borrow, not whether some path does. Under-approximating
    here would put a real escape past the check, and the floor is never traded.
    """
    sources = set(refbind_source_names)
    if not sources:
        return frozenset()
    return frozenset(i for i, n in enumerate(param_names) if n and n in sources)


def retaining_names(
    param_names: Iterable[str], refbind_source_names: Iterable[str]
) -> frozenset[str]:
    """Does:    lists the retained parameters by NAME — the same rule as
             retaining_indices.
    When:    analyze/temporary_borrow_diagnostics, which reports on the parameter rather
             than resolving an argument position.
    Expects: param_names: the member's parameters, in declaration order.
             refbind_source_names: every name that is the source of a self-field `=@`.
    Returns: the retained parameter names; empty when none is retained.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    names = list(param_names)
    return frozenset(names[i] for i in retaining_indices(names, refbind_source_names))
