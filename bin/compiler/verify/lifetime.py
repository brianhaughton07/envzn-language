# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/lifetime.py — H4: does the owner outlive the reference?
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.lifetime
#
# THE RULE (evir-lifetime-comparison-design.md §2):
#
#     a borrow is UNSAFE iff some USE of it is reachable in the CFG
#     from a DROP of its owner.
#
# REACHABILITY, NOT ORDERING. Block or textual order is wrong under a loop: a use
# that appears BEFORE the drop in the listing is still a dangle when the back edge
# carries control from the drop around to the use. `ep1_loop_backedge` is exactly
# that case and an order-comparing implementation passes it wrongly.
#
# SCOPE END IS A SET, NOT A POINT. `IrDrop` is emitted per exit path: 97 kernel
# variables carry more than one, one carries fifteen. Any formulation that speaks of
# "the" end of scope is wrong on a tenth of the kernel's locals.
# ─────────────────────────────────────────────────────────────────────────────
"""The lifetime comparison — owner drops versus borrow uses, over the CFG."""

from __future__ import annotations

from compiler.evir.ir_walker import iter_nodes
from ..evir import nodes as ir


def drops_of(cfg, name: str) -> set:
    """Does:    finds the blocks holding an IrDrop of a name: the owner's scope-end SET.
    When:    cross_escape._unsafe_across_blocks and _holder_dies_first_in_every_block;
             ref_lifecycle, for an owner's drops.
    Expects: cfg: an IrCfg. name: a local's name.
    Returns: a set of block ids; empty when the name is never dropped.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return {
        bid
        for bid, b in cfg.blocks.items()
        for s in b.stmts
        if isinstance(s, ir.IrDrop) and getattr(s, "var", None) == name
    }


def uses_of(cfg, name: str) -> set:
    """Does:    finds the blocks holding a READ of a name.
    When:    outlives, to answer SAFE early for a borrow never read;
             cross_escape._unsafe_across_blocks.
    Expects: cfg: an IrCfg. name: a local's name.
    Returns: a set of block ids where some statement other than an IrDrop contains an
             IrVarRef of the name; empty when there is none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The drop itself is not a use, and neither is the statement that BINDS the name — its
    left side is a `name` field, not an IrVarRef — otherwise every borrow would appear to be
    used at its own creation, which is trivially reachable from nothing and would report
    nothing. The comment after the return records why there is no explicit binder exclusion.
    """
    out: set = set()
    for bid, b in cfg.blocks.items():
        for s in b.stmts:
            if isinstance(s, ir.IrDrop):
                continue
            for nd in iter_nodes(s):
                if isinstance(nd, ir.IrVarRef) and nd.name == name:
                    out.add(bid)
                    break
    return out
    # NO BINDER EXCLUSION, and removing it was a fix rather than a simplification.
    # The earlier version DISCARDED a whole block when any statement bound the name
    # without reading it — so `[use(r), rebind(r)]` reported no use at all, and a
    # genuine read before the rebind vanished. The LHS of an `IrLet`/`IrAssign` is a
    # `name` field, not an `IrVarRef` node, so it was never in this walk to exclude;
    # the exclusion only ever removed real uses.


def rebinds_of(cfg, name: str) -> dict:
    """Does:    finds, per block, the index of the FIRST statement that rebinds a name with
             `=@`: THE KILL SET.
    When:    no caller in the compiler or its tests since outlives went statement-granular
             (gh #445); reachable_from still accepts its result as `kill`.
    Expects: cfg: an IrCfg. name: the borrow's name.
    Returns: `{block id: statement index}`; {} when nothing rebinds it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A borrow re-established before its use is not the dangling one, and without this the
    walk reports every loop that rebinds inside its body. Measured: 11 false positives on
    shipping code — `Data::TextColumn.storeFromStrings` creates an owner, rebinds the borrow
    to it, uses it, and drops the owner each iteration. The back edge makes the use
    reachable from the drop; the REBIND is what makes it harmless.

    The index matters: the kill takes effect AT the rebind, so a use EARLIER in the same block
    still sees the stale borrow.
    """
    out: dict = {}
    for bid, b in cfg.blocks.items():
        for i, s in enumerate(b.stmts):
            if (
                isinstance(s, (ir.IrLet, ir.IrAssign))
                and getattr(s, "name", None) == name
                and getattr(s, "kind", None) == ir.AssignKind.REFBIND
            ):
                out[bid] = i
                break
    return out


def reachable_from(cfg, start: int, kill: "dict | None" = None) -> set:
    """Does:    finds every block reachable from a start block, INCLUDING itself.
    When:    cross_escape._unsafe_across_blocks; ref_lifecycle, for reachability from an
             owner's drop.
    Expects: cfg: an IrCfg. start: a block id. kill: a `{block id: index}` kill set (see
             rebinds_of), or None.
    Returns: a set of block ids, `start` always among them. A killed block other than the
             start is included but not walked past.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Includes itself because a drop and a later use can share a block — the drop of an inner
    scope and the use after it are not always separated by a branch. A killed block stays in
    the set because a use before the rebind is still a use of the dead borrow.
    """
    kill = kill or {}
    seen = {start}
    work = [start]
    while work:
        cur = work.pop()
        if cur != start and cur in kill:
            # The borrow is re-established here, so nothing BEYOND this block can be
            # holding the stale one. The block itself stays in `seen`: a use before
            # the rebind is still a use of the dead borrow.
            continue
        # `successors` yields EDGES, not block ids — `.dst` is the block.
        for edge in cfg.successors(cur):
            nxt = edge.dst
            if nxt not in seen:
                seen.add(nxt)
                work.append(nxt)
    return seen


def outlives(cfg, owner: str, borrow: str) -> str:
    """Does:    decides whether an owner outlives a borrow: H4, UNSAFE iff a use of the borrow
             is reachable from a drop or move-out of its owner.
    When:    cross_escape.verdict; refwalk/disposition, for a local owner;
             tests/test_lifetime.py.
    Expects: cfg: the method's IrCfg. owner: the owner's local name. borrow: the borrow's
             local name.
    Returns: "UNSAFE" when, from some drop or move-out of the owner, a read of the borrow is
             met before a rebind on some path; "SAFE" when none is, or when the borrow is
             never read; "CANNOT_DECIDE" when the owner has no drop and no move-out.
    Mutates: nothing.
    Fails:   answers CANNOT_DECIDE when the owner has NO drop. That is not "nothing reached a
             use, therefore safe" — it is an input the walk did not get, and under THE RULING
             a gap is a refusal rather than a pass. The caller decides what to do with it;
             what it must not do is read it as SAFE.
    Errors:  never.

    STATEMENT-GRANULAR, NOT BLOCK-GRANULAR (gh #445, 2026-10-24). The walk starts at the
    drop's POSITION and reads forward: a use met before a rebind is the dangle, a rebind met
    first kills the stale borrow on that path, and only the end of a block hands over to its
    successors (entered at statement 0). The block-keyed version it replaces asked "is there
    a use before the block's FIRST rebind?", which answers the wrong question for the block
    the drop itself sits in:

        r =@ $=[0]      <- rebind, index 0
        drop it         <- the owner dies, index 1
        RETURN (r)      <- the use, index 2 — after the drop

    The rebind was found at 0, nothing read `r` before 0, so it said SAFE — the kill was
    credited to a rebind that happened BEFORE the drop and so kills nothing.
    `negatives/refFromLocalIteratorReturned` compiled clean on exactly that, and the caller
    read freed memory. A rebind only kills a stale borrow when it comes AFTER the drop that
    made it stale.

    The same reading also stops counting a use that sits BEFORE the drop in the drop's own
    block — the old version's "include the start block" swept those in. They are uses of a
    live owner; only a back edge can carry control from the drop around to them, and when one
    does the start block is re-entered at statement 0 through `successors`, which is exactly
    the reachability §2 asks for.
    """
    drops = [
        (bid, i)
        for bid, b in cfg.blocks.items()
        for i, s in enumerate(b.stmts)
        if (isinstance(s, ir.IrDrop) and getattr(s, "var", None) == owner) or _moves_out(s, owner)
    ]
    if not drops:
        return "CANNOT_DECIDE"
    if not uses_of(cfg, borrow):
        return "SAFE"  # never read after binding
    for bid, at in drops:
        if _stale_use_reachable(cfg, bid, at, borrow):
            return "UNSAFE"
    return "SAFE"


def _moves_out(stmt, owner: str) -> bool:
    """Does:    tests whether a statement is a MOVE `:=` whose right-hand side is the bare
             local `owner`.
    When:    outlives, adding move-outs to the owner's scope-end set beside its drops.
    Expects: stmt: an IR statement. owner: the owner's local name.
    Returns: True when the statement has `is_move` and its `value` (else `init`) is an
             IrVarRef of `owner`; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A MOVE ENDS THE LOCAL'S OWNERSHIP, so it belongs in the scope-end set beside the drops
    (gh #445). A local that is moved out is never dropped — the move is what stands in for the
    drop — so with drops alone the comparison had no end point at all and answered
    CANNOT_DECIDE. `ChainedHashDictionary.growAndRehash` is the shape: it borrows `nb =@
    fresh[idx]` in a loop, then hands `fresh` to `.buckets := fresh`. That refused the KERNEL
    the moment refusals fired.

    Conservative in the right direction: after the move the storage usually lives on in its
    new owner, so a borrow read later may well be fine — but the walk does not follow the
    storage into its new home, and treating the move as the end makes such a read a refusal
    rather than a pass. `is_move` is stamped by move_analysis at lowering (D1), so this reads
    a fact rather than inferring one from the `:=`.
    """
    if not getattr(stmt, "is_move", False):
        return False
    src = getattr(stmt, "value", None) or getattr(stmt, "init", None)
    return isinstance(src, ir.IrVarRef) and src.name == owner


def _stale_use_reachable(cfg, bid: int, at: int, borrow: str) -> bool:
    """Does:    tests whether, from the statement after a drop, the borrow is read before any
             statement rebinds it, on some path.
    When:    outlives, for each drop or move-out of the owner.
    Expects: cfg: an IrCfg. bid: the drop's block id. at: the drop's statement index.
             borrow: the borrow's local name.
    Returns: True when a non-drop statement reads the borrow before a kill on some path;
             False otherwise. Each successor block is entered at statement 0 at most once.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A statement that both reads and rebinds — `r =@ r.next` — reads FIRST: the right-hand side
    is evaluated against the stale borrow before the rebind lands, so the read is checked
    before the kill.
    """
    entered: set = set()  # blocks entered at statement 0
    work: list = [(bid, at + 1)]
    while work:
        cur, start = work.pop()
        killed = False
        for s in cfg.blocks[cur].stmts[start:]:
            if not isinstance(s, ir.IrDrop) and _reads(s, borrow):
                return True
            if _rebinds(s, borrow):
                killed = True
                break
        if killed:
            continue
        # `successors` yields EDGES, not block ids — `.dst` is the block.
        for edge in cfg.successors(cur):
            if edge.dst not in entered:
                entered.add(edge.dst)
                work.append((edge.dst, 0))
    return False


def _reads(stmt, name: str) -> bool:
    """Does:    tests whether a statement reads a name: the same test uses_of applies, one
             statement at a time.
    When:    _stale_use_reachable, for each statement after the drop.
    Expects: stmt: an IR statement. name: a local's name.
    Returns: True when any node under the statement is an IrVarRef of the name; False
             otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for nd in iter_nodes(stmt):
        if isinstance(nd, ir.IrVarRef) and nd.name == name:
            return True
    return False


def _rebinds(stmt, name: str) -> bool:
    """Does:    tests whether a statement ENDS the binding the borrow is tracked under.
    When:    _stale_use_reachable, after checking the statement's reads.
    Expects: stmt: an IR statement. name: the borrow's name.
    Returns: True for a `=@` IrAssign onto the name (the borrow re-pointed), ANY IrLet of the
             name (a fresh binding of any kind), or the name's own IrDrop (its release: the
             binding is gone); False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The walk tracks the borrow by NAME, and a name is not a binding. epm's
    `buildWorkspaceParallel` declares an OWNING `BuildOutcome o := $=` in one loop and, later
    in the same outer loop, `REFERENCE BuildOutcome o =@ got[w]` in another. Following the
    outer back edge from `got`'s drop, the walk met the owning `o`'s reads on the next
    iteration and called them reads of the borrow — a refused build (E3040) for correct code.
    A declaration is a fresh binding, as drop_insertion already holds (`ctx.moved.discard` on
    an `IrLet`), and a read after the release is a read of whatever binds the name next.
    """
    if isinstance(stmt, ir.IrDrop):
        return stmt.var == name
    if isinstance(stmt, ir.IrLet):
        return stmt.name == name
    return (
        isinstance(stmt, ir.IrAssign) and stmt.name == name and stmt.kind == ir.AssignKind.REFBIND
    )


# DEAD-CANDIDATE 2026-10-24 gh #445 — `outlives` reads statement positions itself
# now (`_stale_use_reachable`), and this helper's only caller was the block-keyed
# kill check it replaced. No other module imports it (grep: `_uses_before` appears
# only here). Commented out rather than deleted, per the two-commit rule:
#
# def _uses_before(block, name: str, limit: int) -> bool:
#     """Is `name` read in `block` at or before statement `limit`?"""
#     for i, s in enumerate(block.stmts):
#         if i > limit:
#             return False
#         if isinstance(s, ir.IrDrop):
#             continue
#         for nd in iter_nodes(s):
#             if isinstance(nd, ir.IrVarRef) and nd.name == name:
#                 return True
#     return False
