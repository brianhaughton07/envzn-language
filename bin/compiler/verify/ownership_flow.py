# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/ownership_flow.py — OFA Layer 2 (opener): the move/consume
# dataflow over ir_cfg.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Ports analyze/move_analysis.py's lattice (MoveState + the branch-merge:
#   definitely-moved = intersection, possibly-moved = union − intersection) OFF
#   the surface AST and ONTO the IR-keyed control-flow graph (verify/ir_cfg.py).
#   The D1 `is_move` flags on IrLet/IrAssign/IrIndexAssign (already shipped) are
#   the INPUT; the per-block (var → definitely/possibly-moved) lattice is the
#   OUTPUT. This is the opening increment of the Ownership-Flow Analyzer — the
#   substrate Layers 2/3 (loans/escape, strong-DAG) build on.
#
#   INERT in V2 (clang's RAII handles drops); the lattice is what a V3 drop-
#   inserter and the whole-program walk (once dep bodies overlay from the .evir
#   sidecar) will consume. It is NOT stored in the frozen AnalysisFacts.moves
#   (that is built pre-lowering, before block ids exist) — it is verify's own
#   result. See docs/specifications-drafted/whole-program-memory-safety-design.md
#   (AMENDMENT §D) and docs/c-backend-sketch/EVIR_SIDECAR_DESIGN.md (§C.0/C.7).
#
#   Timing. Runs POST-build_ir over a constructed IrModule (Ir* nodes exist only
#   then). Not on the production emit path today — no consumer wired in yet.
# ─────────────────────────────────────────────────────────────────────────────
"""OFA Layer 2 opener — move/consume lattice over ir_cfg (memory-safety design)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..evir.shape_queries import moved_source_name
from .dataflow import run_forward
from .ir_cfg import IrCfg, build_module_ir_cfgs

if TYPE_CHECKING:
    from ..evir.module import IrModule


# Per-block verdict values (a var's move status leaving a block).
MOVED_DEFINITELY = "definitely"  # moved on EVERY control-flow path reaching here
MOVED_POSSIBLY = "possibly"  # moved on SOME but not every reaching path


# ── the lattice element (the analyze/move_analysis.py:MoveState port) ─────────
@dataclass
class MoveState:
    """Move status at one CFG point. `moved` = definitely poisoned on every
    reaching path; `possibly_moved` = poisoned on at least one but not every
    reaching path. Each maps var → a human reason (kept for the eventual
    diagnostic). This is the analyze/move_analysis.py lattice with `owning_locals`
    dropped — build_ir already resolved move-vs-clone into the `is_move` flag, so
    the CFG walk needs no owning-local bookkeeping."""

    moved: dict[str, str] = field(default_factory=dict)
    possibly_moved: dict[str, str] = field(default_factory=dict)

    def copy(self) -> "MoveState":
        """Does:    makes an independent copy of this move state.
        When:    _transfer, before it applies a block's moves to its entry state.
        Expects: nothing.
        Returns: a new MoveState whose `moved` and `possibly_moved` are fresh dicts.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return MoveState(moved=dict(self.moved), possibly_moved=dict(self.possibly_moved))


def merge_states(preds: list[MoveState]) -> MoveState:
    """Does:    joins the move states of a block's predecessors (mirrors
             move_analysis.merge_branch_states).
    When:    run_forward (verify/dataflow.py), as the merge of analyze_cfg_moves, at a block
             with more than one reachable predecessor.
    Expects: preds: the predecessors' out-states.
    Returns: a new MoveState: definitely-moved = the INTERSECTION of every predecessor's
             `moved`, its reason taken from the first predecessor; possibly-moved = the
             UNION of all predecessors' (moved ∪ possibly_moved), minus the definitely-moved
             set. An empty MoveState for an empty list.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Conservative for every edge kind (normal/branch/loop-back/exceptional/spawn/join) —
    a move on any reaching path is never dropped.
    """
    if not preds:
        return MoveState()

    moved_keys = set(preds[0].moved.keys())
    for s in preds[1:]:
        moved_keys &= set(s.moved.keys())
    moved = {k: preds[0].moved.get(k, "moved on every path") for k in moved_keys}

    possibly_keys: set[str] = set()
    for s in preds:
        possibly_keys |= set(s.moved.keys())
        possibly_keys |= set(s.possibly_moved.keys())
    possibly_keys -= moved_keys
    possibly = {k: "possibly moved on some path" for k in possibly_keys}

    return MoveState(moved=moved, possibly_moved=possibly)


# ── extracting the consumed var from a move node ─────────────────────────────
# The predicate itself moved to `evir/shape_queries.py` on 2026-08-24 so that
# `evir/build_ir/drop_insertion` can ask the same question — `build_ir` may not
# import `verify/`, and a second copy of an ownership predicate is the exact
# drift shape shape_queries exists to prevent. Behaviour is unchanged; this is a
# re-export so the local call sites below read as before.
_moved_source_name = moved_source_name


def _transfer(entry: MoveState, block) -> MoveState:
    """Does:    applies one block's straight-line effect to a move state.
    When:    run_forward (verify/dataflow.py), as the transfer of analyze_cfg_moves.
    Expects: entry: the block's in-state. block: an IrCfg block with `stmts`.
    Returns: a new MoveState in which each move's source var is definitely moved; a re-move
             of a possibly-moved var upgrades it to definitely-moved.
    Mutates: nothing; `entry` is copied first.
    Fails:   never.
    Errors:  never.
    """
    st = entry.copy()
    for stmt in block.stmts:
        name = _moved_source_name(stmt)
        if name is not None:
            st.moved[name] = "moved out via `:=`"
            st.possibly_moved.pop(name, None)
    return st


# ── the per-method fixpoint ──────────────────────────────────────────────────
def analyze_cfg_moves(cfg: IrCfg) -> dict[tuple[int, str], str]:
    """Does:    runs the monotone move dataflow to a fixpoint over one method's `IrCfg`.
    When:    analyze_module_moves, per body; escape_flow, which reads MOVED_DEFINITELY to
             tell a local moved into self from one that dangles.
    Expects: cfg: one method's IrCfg.
    Returns: `{(block_id, var): MOVED_DEFINITELY | MOVED_POSSIBLY}` — the move status
             LEAVING each block reachable from entry (its out-state); a var never moved has
             no entry.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Terminates: moves only accumulate and the join is monotone, so iterating over the
    back edges converges.

    Runs on the shared forward-fixpoint driver (verify/dataflow.py); the move
    lattice is just (bottom = empty MoveState, transfer = _transfer, merge =
    merge_states). Nothing is moved at method entry, so the entry state is the
    bottom the driver supplies by default.
    """
    out_states = run_forward(cfg, bottom=MoveState, transfer=_transfer, merge=merge_states)

    lattice: dict[tuple[int, str], str] = {}
    for bid in out_states:
        st = out_states[bid]
        for var in st.moved:
            lattice[(bid, var)] = MOVED_DEFINITELY
        for var in st.possibly_moved:
            lattice[(bid, var)] = MOVED_POSSIBLY
    return lattice


# ── public entry ─────────────────────────────────────────────────────────────
def analyze_module_moves(module: "IrModule", cfgs: dict | None = None) -> dict:
    """Does:    computes the move lattice for every body of an `IrModule`.
    When:    verify/driver.py run_verify (the result is inert: no consumer yet);
             tests/test_ownership_flow.py.
    Expects: module: a built IrModule. cfgs: the shared `{MethodId: IrCfg}` cache the verify
             driver builds ONCE and threads into every flow pass (#5), or None (the
             standalone test path), in which case it builds its own.
    Returns: `{MethodId: {(block_id, var): verdict}}` — nested per method so per-method CFG
             block ids (each restarts at 0) never collide. This is verify's result;
             nothing serializes it yet.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error building a CFG propagates.
    """
    if cfgs is None:
        cfgs = build_module_ir_cfgs(module)
    return {key: analyze_cfg_moves(cfg) for key, cfg in cfgs.items()}
