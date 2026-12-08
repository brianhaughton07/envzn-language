# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/dataflow.py — the reusable monotone-fixpoint driver over ir_cfg.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   One CFG dataflow engine every ownership axis runs on (move/consume, loans,
#   escape, null/uninit), so the fixpoint loop lives in one place instead of being
#   re-implemented per analysis. Parameterised on the lattice: a `bottom` factory,
#   a `transfer` function, and a `merge` (join). Both directions:
#     • run_forward  — gen/kill toward the exit; merges over PREDECESSORS.
#                      Used by the move lattice, the loan lattice and recovery_flow.
#     • run_backward — toward the entry; merges over SUCCESSORS. Used by
#                      loan_flow's last-use borrow liveness (borrow_liveness).
#
#   Only blocks reachable from `entry` participate — a dead block after an
#   unconditional RETURN/PANIC has no incoming edge, and folding its bottom state
#   into a live successor would spuriously dilute the result (the unreachable-
#   predecessor bug). Termination: the lattice is finite and `transfer`/`merge`
#   are monotone, so iterating over the back/exceptional edges converges.
#
#   Contract: states are treated IMMUTABLY — `transfer` and `merge` must return a
#   NEW state and never mutate their inputs (the driver reuses the entry/exit
#   state across blocks and reads predecessors' out-states repeatedly). Equality
#   (`!=`) drives the change detection, so the state type must implement `==`.
# ─────────────────────────────────────────────────────────────────────────────
"""Reusable forward/backward monotone-fixpoint driver over ir_cfg."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ir_cfg import IrCfg


def run_forward(cfg: "IrCfg", *, bottom, transfer, merge, entry_state=None) -> dict:
    """Does:    runs a forward monotone fixpoint over a CFG, merging over predecessors.
    When:    ownership_flow (the move lattice), loan_flow (the loan lattice) and
             recovery_flow.find_recovery_violations; tests/test_dataflow.py.
    Expects: cfg: an IrCfg. bottom: a factory for a fresh bottom lattice element (each
             block's initial out-state). transfer(in_state, block): the block's out-state.
             merge(states): the join of a list of predecessor out-states. entry_state: the
             in-state at `entry` and at any block with no reachable predecessor, or None for
             bottom(). transfer and merge must return NEW states and never mutate their
             inputs; states must implement `==`.
    Returns: `{block_id: out_state}` for every block reachable from `entry`; unreachable
             blocks are left out.
    Mutates: nothing.
    Fails:   never: with a finite lattice and monotone transfer and merge it terminates.
    Errors:  none of its own; an error from bottom, transfer or merge propagates.
    """
    reachable = cfg.reachable_from_entry()
    entry = entry_state if entry_state is not None else bottom()
    out = {bid: bottom() for bid in cfg.blocks}

    changed = True
    while changed:
        changed = False
        for bid in cfg.blocks:
            if bid not in reachable:
                continue
            block = cfg.blocks[bid]
            preds = [e.src for e in cfg.predecessors(bid) if e.src in reachable]
            if bid == cfg.entry or not preds:
                in_state = entry
            else:
                in_state = merge([out[p] for p in preds])
            new_out = transfer(in_state, block)
            if new_out != out[bid]:
                out[bid] = new_out
                changed = True

    return {bid: out[bid] for bid in reachable}


def run_backward(cfg: "IrCfg", *, bottom, transfer, merge, exit_state=None) -> dict:
    """Does:    runs a backward monotone fixpoint (exit to entry) over a CFG, merging over
             successors.
    When:    loan_flow.borrow_liveness, for its backward liveness walk; tests/test_dataflow.py.
    Expects: cfg: an IrCfg. bottom: a factory for a fresh bottom lattice element.
             transfer(out_state, block): the block's in-state. merge(states): the join of a
             list of successor in-states. exit_state: the out-state at `exit` and at any
             block with no reachable successor, or None for bottom(). Same immutability and
             `==` contract as run_forward.
    Returns: `{block_id: in_state}` for every block reachable from `entry`.
    Mutates: nothing.
    Fails:   never: with a finite lattice and monotone transfer and merge it terminates.
    Errors:  none of its own; an error from bottom, transfer or merge propagates.
    """
    reachable = cfg.reachable_from_entry()
    exit_s = exit_state if exit_state is not None else bottom()
    in_ = {bid: bottom() for bid in cfg.blocks}

    changed = True
    while changed:
        changed = False
        for bid in cfg.blocks:
            if bid not in reachable:
                continue
            block = cfg.blocks[bid]
            succs = [e.dst for e in cfg.successors(bid) if e.dst in reachable]
            if bid == cfg.exit or not succs:
                out_state = exit_s
            else:
                out_state = merge([in_[s] for s in succs])
            new_in = transfer(out_state, block)
            if new_in != in_[bid]:
                in_[bid] = new_in
                changed = True

    return {bid: in_[bid] for bid in reachable}
