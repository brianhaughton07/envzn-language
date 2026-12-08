# compiler/common/pipe_shapes.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The pipe-return shapes of a method declaration: its slots, its success slots, and
how a pipe condition reads. Read by the analyzer and by build_ir, so it lives in
common/; moved out of analyze/support.py in Phase 6 of 11 of the compiler stage
restructure (experiment E3), unchanged."""

from __future__ import annotations

from compiler.common.ast_nodes import BinaryExpr, UnaryExpr


def pipe_cond_leaf(cond):
    """Does:    finds the LEAF of a pipe-shaped condition: descends an AND-chain
             rightward, then unwraps one NOT.
    When:    the analyzer's pipe_caller_diagnostics (_cond_pipe_leaf, _cond_consume_leaf,
             _producer_decl, _branch_tracker) and octet_diagnostics._pipe_leaf; build_ir's
             lower_stmt._pipe_cond_info.
    Expects: cond: a condition expression node, or None.
    Returns: the leaf node whatever its kind — the caller decides what it accepts; `cond`
             itself when it is neither an AND nor a NOT.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    ONE walk, two phases. `pipe_caller_diagnostics._cond_pipe_leaf` and
    `build_ir._pipe_cond_info` each carried their own copy, and the emitter had a
    third before it was retired — three implementations of "which call does this
    condition actually test". They differ only in what they do with the answer:
    the analyzer wants a MethodCallExpr or nothing, build_ir dispatches on the
    kind (a call, a fallible `AS`/`INTO`, a subscript). That divergence is real
    and stays with each caller; the walk is not and does not.

    Short-circuit is why only the RIGHTMOST leaf of an AND-chain counts: a call
    in the middle may never run, so it cannot be the condition's pipe producer.
    """
    current_node = cond
    while isinstance(current_node, BinaryExpr) and getattr(current_node, "op", "") in ("AND", "&&"):
        current_node = current_node.right
    # A negated leaf still names the call it tests; the negation is
    # pipe_cond_negated's question, not this one's.
    if isinstance(current_node, UnaryExpr) and getattr(current_node, "op", "") in ("NOT", "!"):
        current_node = current_node.expr
    return current_node


def pipe_cond_negated(cond) -> bool:
    """Does:    tests whether the pipe leaf of `cond` is wrapped in `NOT` — the half
             `pipe_cond_leaf` discards.
    When:    build_ir's lower_stmt._lower_pipe_if and _lower_pipe_while, choosing the
             success branch; the analyzer's pipe_caller_diagnostics._cond_is_negated.
    Expects: cond: a condition expression node, or None.
    Returns: True when the rightmost leaf of the AND-chain is a NOT (`NOT` or `!`) node;
             False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    THE SAME WALK, REPORTING THE WRAPPER INSTEAD OF UNWRAPPING IT. It lives
    beside `pipe_cond_leaf` for the reason that function's own docstring gives:
    the walk was carried in three places and the divergence was the bug. The
    negation is not cosmetic — it decides WHICH BRANCH IS THE SUCCESS SIDE, so
    every consumer that unwraps a NOT must also be able to ask whether there
    was one.

    Nothing asked until 2026-09-02, and the answer was silently assumed to be
    "no": `IF NOT call() THEN A ELSE B` lowered to `if (SUCCESS) A else B`,
    running both branches INVERTED against the source with no diagnostic. The
    emitter's own comment called negated pipe conditions "deferred", but the
    analyzer's `_is_qualifying_condition` accepts them, so they were not
    deferred — they were mis-lowered.
    """
    current_node = cond
    while isinstance(current_node, BinaryExpr) and getattr(current_node, "op", "") in ("AND", "&&"):
        current_node = current_node.right
    return isinstance(current_node, UnaryExpr) and getattr(current_node, "op", "") in ("NOT", "!")


def pipe_slots_of(m_decl):
    """Does:    lists the declared return slots of a method and finds its STATUS slot.
    When:    build_ir's lower_stmt._pipe_info_for_call, the analyzer's
             pipe_caller_diagnostics._slot_spelling, and pipe_success_slots.
    Expects: m_decl: a method declaration node, or None for an unresolved callee.
    Returns: `(slots, status_idx)`: the return_type then each extra return's type, as AST
             TypeRefs (an entry may be None), and the index of the last slot named STATUS;
             `status_idx` is None when the method is not pipe-XOR or has no STATUS slot.
             `([], None)` for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    ONE derivation, two phases. `build_ir._pipe_info_for_call` computed exactly
    this before resolving each slot to a ResolvedType, and the analyzer needs the
    same answer at the AST level — so the evir side now calls this and adds only
    the resolution step that is genuinely evir's. Deriving it twice is how the
    two phases come to disagree about what a call returns.

    The grammar is `RETURNS (A a, B b | STATUS s)`: success slots are
    comma-separated on the left, `|` appears at most once and is the LAST
    separator, and the parser enforces that the slot after `|` IS a STATUS and
    that no other slot is one. So the STATUS is the final element whenever the
    method is pipe-XOR, and the success slots are everything before it.
    """
    # An unresolved callee has no declared slots to report.
    if m_decl is None:
        return [], None
    slots = [getattr(m_decl, "return_type", None)]
    slots += [
        getattr(extra_return, "type", None)
        for extra_return in (getattr(m_decl, "extra_returns", None) or [])
    ]
    status_idx = None
    # Only a pipe-XOR method has a STATUS slot; any other keeps status_idx None.
    if getattr(m_decl, "return_is_pipe", False):
        for slot_index in range(len(slots) - 1, -1, -1):
            slot_type = slots[slot_index]
            # Searched from the end because the parser puts the STATUS last.
            if slot_type is not None and getattr(slot_type, "name", "") == "STATUS":
                status_idx = slot_index
                break
    return slots, status_idx


def pipe_success_slots(m_decl):
    """Does:    lists just the BINDABLE slots — `pipe_slots_of` with the STATUS removed.
    When:    the analyzer's pipe_caller_diagnostics.success_slots.
    Expects: m_decl: a method declaration node, or None.
    Returns: a list of AST TypeRefs (an entry may be None); every declared slot when the
             method is not pipe-XOR; empty for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A pipe-XOR `RETURNS (T value | STATUS s)` yields ONE bindable value, not
    two: the STATUS is the failure branch, and `$=` is null/empty unless it is
    SUCCESS (Brian, 2026-08-31), which is why the success slot may only be read
    inside the proven-SUCCESS branch that E6053 already enforces.
    """
    slots, status_idx = pipe_slots_of(m_decl)
    # Not pipe-XOR: every declared slot is bindable.
    if status_idx is None:
        return slots
    return slots[:status_idx] + slots[status_idx + 1 :]
