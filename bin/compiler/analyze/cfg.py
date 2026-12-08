# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/cfg.py — control-flow graph construction (shadow pass)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.cfg
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Build a control-flow graph (basic blocks + typed edges) over every
#   method/INIT body. This is the IR's control-flow carrier — the artifact the
#   definite-return cross-check (cfg_crosscheck.py) consumes, and a future
#   `IrDrop`-insertion pass will.
#
#   It is a SHADOW pass: built on demand, produced as a fact, NOT wired into
#   the analyzer pipeline and NOT consumed by emit. Constructing a Cfg has
#   zero observable effect on compilation, so `run_golden.sh` stays
#   byte-identical by construction.
#
# ── Design ───────────────────────────────────────────────────────────────────
#   The walk shape mirrors `move_analysis._walk_stmt` / `_walk_block` so the
#   two stay reconcilable, but instead of threading a MoveState it threads the
#   "currently open" basic block, splitting at every branch and rejoining at
#   merge points.
#
#   Three EXTENDED node kinds the spec calls load-bearing (a textbook
#   basic-block CFG cannot represent them):
#
#     • spawn / join  — CONCURRENT opens a `spawn` block and a `join` block;
#       each PARALLEL inside forks a task block whose exit `join`-edges to the
#       enclosing CONCURRENT's join node (flat join model — the calling thread
#       falls through PARALLEL immediately; join-before-unwind at the close
#       brace).  emitter.py CONCURRENT lowering is the reference.
#
#     • dead_arm  — WhenImplementsStmt is a constexpr conditional: exactly one
#       arm survives per concrete instantiation. PRE-monomorphization
#       we cannot know which, so BOTH arm blocks are marked `dead_arm` and
#       their entry edges are `dead_arm` — advisory until monomorphization
#       picks the live arm.
#
#     • finally (dual-predecessor)  — TRY lowers to a SINGLE finally block
#       reached from both the normal try/catch exit AND the exceptional unwind
#       path. The CFG models the oracle's single textual walk, not emit's
#       textual duplication of the finally body.
#
#   Exceptional edges: THROW (and any statement inside a TRY body) routes to
#   the innermost handler (catch-dispatch, else the finally block, else the
#   method exit as an unwind edge). RETURN/BREAK/CONTINUE terminate the open
#   block with the appropriate edge and leave no fall-through.
#
#   Loops (WHILE / FOR* / UNTIL / DO-WHILE / REPEAT) get a head + body + after
#   shape with a `loop_back` edge — INCLUDING the UntilStmt / DoWhileStmt /
#   RepeatStmt bodies that `move_analysis` omits today. A correct CFG
#   *rightly* covers more than the unsound oracles; the divergence is
#   reconciled as a conservative refinement, never gated on parity.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from dataclasses import dataclass, field

from compiler.common.ast_nodes import (
    # straight-line / terminator statements
    ReturnStmt,
    MultiReturnStmt,
    PanicStmt,
    UnreachableStmt,
    BreakStmt,
    ContStmt,
    # branch statements
    IfStmt,
    MatchStmt,
    ValueMatchStmt,
    WhenImplementsStmt,
    # loop statements
    WhileStmt,
    ForStmt,
    ForInStmt,
    ForEachStmt,
    LoopIterStmt,
    CStyleForStmt,
    UntilStmt,
    DoWhileStmt,
    RepeatStmt,
    # scope / structured statements
    TryStmt,
    ConcurrentStmt,
    ParallelStmt,
    SynchronizedStmt,
    UnsafeStmt,
    BlockStmt,
)


# ── Edge / block / graph dataclasses ─────────────────────────────────────────

# Edge kinds — how control reaches one block from another.
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
EDGE_NORMAL      = "normal"        # straight fall-through between blocks
EDGE_BRANCH      = "branch"        # conditional arm (IF/MATCH/WHEN, loop enter/exit)
EDGE_LOOP_BACK   = "loop_back"     # loop back edge (body → head/test)
EDGE_EXCEPTIONAL = "exceptional"   # THROW / unwind into a handler or out of the method
EDGE_SPAWN       = "spawn"         # CONCURRENT/PARALLEL task launch
EDGE_JOIN        = "join"          # PARALLEL task → enclosing CONCURRENT join
EDGE_DEAD_ARM    = "dead_arm"      # WhenImplements arm (one discarded post-mono; advisory)
EDGE_FALLTHROUGH = "fallthrough"   # the implicit fall-off-the-end edge into exit
# fmt: on
# (distinct from a RETURN's normal edge to exit —
# this is the one that means "ran off the body end")

# Block kinds — the role a block plays (the extended-node taxonomy).
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
BLK_ENTRY    = "entry"
BLK_EXIT     = "exit"
BLK_NORMAL   = "normal"
BLK_SPAWN    = "spawn"      # a CONCURRENT spawn point or a PARALLEL task head
BLK_JOIN     = "join"       # a CONCURRENT join node
BLK_DEAD_ARM = "dead_arm"   # a WhenImplements arm head (advisory pre-mono)
BLK_FINALLY  = "finally"    # the single dual-predecessor FINALLY node
# fmt: on


@dataclass
class CfgEdge:
    src: int
    dst: int
    kind: str = EDGE_NORMAL


@dataclass
class BasicBlock:
    bid: int
    kind: str = BLK_NORMAL
    label: str = ""
    stmts: list = field(default_factory=list)  # leaf statements in this block


@dataclass
class Cfg:
    """A control-flow graph for one method/INIT body.

    `blocks` is keyed by block id; `entry`/`exit` are the ids of the synthetic
    entry and exit blocks (every method has exactly one of each). `edges` is a
    flat list of typed `CfgEdge`s; the `successors`/`predecessors` helpers
    index it on demand (graphs are small — per-method — so no adjacency cache).
    """

    method_name: str
    entry: int
    exit: int
    blocks: dict  # dict[int, BasicBlock]
    edges: list  # list[CfgEdge]

    def successors(self, bid: int) -> list:
        """Does:    lists the edges leaving a block.
        When:    reachable_from_entry; verify/ walks its own IR CFG (verify/ir_cfg), not this one.
        Expects: bid: a block id.
        Returns: the CfgEdges whose src is `bid`, scanned from the flat edge list (graphs are
                 per-method and small, so there is no adjacency cache); empty for none.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return [e for e in self.edges if e.src == bid]

    def predecessors(self, bid: int) -> list:
        """Does:    lists the edges entering a block.
        When:    tests/test_cfg.py, checking merge and exit blocks; no caller in the compiler.
        Expects: bid: a block id.
        Returns: the CfgEdges whose dst is `bid`; empty for none.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return [e for e in self.edges if e.dst == bid]

    def block(self, bid: int) -> BasicBlock:
        """Does:    looks up a block by id.
        When:    no caller in the compiler or its tests; readers index `blocks` directly.
        Expects: bid: a block id.
        Returns: its BasicBlock.
        Mutates: nothing.
        Fails:   never.
        Errors:  KeyError for an id the graph does not hold.
        """
        return self.blocks[bid]

    def reachable_from_entry(self) -> set:
        """Does:    collects the block ids reachable from `entry` over every edge kind.
        When:    can_fall_through.
        Expects: nothing.
        Returns: the set of ids, entry included. It follows `dead_arm` edges too (both
                 WhenImplements arms are live pre-monomorphization), so it is a control-flow
                 OVER-approximation; blocks holding code after an unconditional RETURN/THROW have no
                 incoming edge and fall out of it.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        seen = {self.entry}
        stack = [self.entry]
        while stack:
            b = stack.pop()
            for e in self.successors(b):
                if e.dst not in seen:
                    seen.add(e.dst)
                    stack.append(e.dst)
        return seen

    def can_fall_through(self) -> bool:
        """Does:    decides whether control can run off the end of the body without a RETURN/THROW:
                 the CFG-derived definite-return verdict, the structural mirror of
                 `definite_return_diagnostics._block_returns`.
        When:    cfg_crosscheck._cfg_can_fall_through, the EV_CFG_CROSSCHECK comparison against the
                 E1119 oracle (its hook in analyze/driver is commented out);
                 tests/test_cfg_crosscheck.py.
        Expects: nothing.
        Returns: True iff the source of a `fallthrough` edge is reachable from entry.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Because branch arms that all RETURN leave their join unreachable (their only
        predecessors are the post-terminator dead blocks), this answers
        IF/MATCH/WHEN-IMPLEMENTS all-paths-return precisely; loops stay conservative (the exit
        branch is always taken structurally), matching the oracle's "loops never guarantee a
        return".
        """
        reach = self.reachable_from_entry()
        return any(e.src in reach for e in self.edges if e.kind == EDGE_FALLTHROUGH)


# ── Builder ──────────────────────────────────────────────────────────────────


class _CfgBuilder:
    """Threads a 'current open block' through a statement list, splitting at
    branches and rejoining at merge points. `_walk_*` returns the id of the
    block control falls through to, or `None` when the path is terminated by a
    RETURN / THROW / BREAK / CONTINUE (no fall-through)."""

    def __init__(self, method_name: str):
        """Does:    starts an empty graph for one body, with its synthetic entry and exit blocks and
                 empty loop, handler and CONCURRENT stacks.
        When:    build_cfg.
        Expects: method_name: the body's name, carried onto the Cfg.
        Returns: nothing.
        Mutates: self: the block and edge tables, the id counter and the context stacks.
        Fails:   never.
        Errors:  never.
        """
        self.method_name = method_name
        self.blocks: dict = {}
        self.edges: list = []
        self._next = 0
        # context stacks
        self._loop_stack: list = []  # (continue_target_bid, break_target_bid)
        self._handler_stack: list = []  # bid to unwind THROWs into
        self._concurrent_stack: list = []  # join_bid of the enclosing CONCURRENT
        self.entry = self._new_block(BLK_ENTRY, "entry")
        self.exit = self._new_block(BLK_EXIT, "exit")

    # -- low-level construction ------------------------------------------------

    def _new_block(self, kind: str = BLK_NORMAL, label: str = "") -> int:
        """Does:    allocates a new basic block with the next id.
        When:    the builder's own walk, whenever it opens a block.
        Expects: kind: a BLK_* block kind. label: a debug label.
        Returns: the new block's id.
        Mutates: self: the block table and the id counter.
        Fails:   never.
        Errors:  never.
        """
        bid = self._next
        self._next += 1
        self.blocks[bid] = BasicBlock(bid=bid, kind=kind, label=label)
        return bid

    def _edge(self, src, dst, kind: str = EDGE_NORMAL) -> None:
        """Does:    adds a typed edge between two blocks.
        When:    the builder's own walk, at every split, join and terminator.
        Expects: src, dst: block ids, either possibly None. kind: an EDGE_* kind.
        Returns: nothing.
        Mutates: self: the edge list.
        Fails:   does nothing when either end is None: a terminated path
                 (RETURN/THROW/BREAK/CONTINUE) has no block to leave from.
        Errors:  never.
        """
        if src is None or dst is None:
            return
        self.edges.append(CfgEdge(src=src, dst=dst, kind=kind))

    def _emit(self, stmt, cur: int) -> None:
        """Does:    appends a leaf statement to the open block.
        When:    _walk_stmt, for terminators and straight-line statements (and a C-style FOR's
                 init).
        Expects: stmt: the statement. cur: the open block's id.
        Returns: nothing.
        Mutates: self: that block's statement list.
        Fails:   never.
        Errors:  never.
        """
        self.blocks[cur].stmts.append(stmt)

    # -- top-level entry -------------------------------------------------------

    def build(self, body: list) -> Cfg:
        """Does:    walks a body into the graph and closes it with the implicit fall-off-the-end
                 edge.
        When:    build_cfg.
        Expects: body: the body's statement list.
        Returns: the finished Cfg.
        Mutates: self: the block and edge tables.
        Fails:   never.
        Errors:  never.

        The fall-off edge is tagged `fallthrough`, distinct from a RETURN's `normal` edge to
        exit, so can_fall_through can tell them apart.
        """
        out = self._walk_block(body, self.entry)
        # Implicit fall-off-the-end → method exit. Tagged distinctly from a
        # RETURN's normal edge so `can_fall_through` can tell them apart.
        if out is not None:
            self._edge(out, self.exit, EDGE_FALLTHROUGH)
        return Cfg(
            method_name=self.method_name,
            entry=self.entry,
            exit=self.exit,
            blocks=self.blocks,
            edges=self.edges,
        )

    # -- block / statement walk ------------------------------------------------

    def _walk_block(self, stmts, cur):
        """Does:    walks a statement list from the open block, threading the block control falls
                 through to.
        When:    build, _walk_stmt, _walk_arms and _walk_try, for every nested body.
        Expects: stmts: a statement list, or None. cur: the open block's id.
        Returns: the block control falls through to at the end.
        Mutates: self: blocks and edges. After a terminator, the remaining statements go into a
                 fresh `unreachable` block with no predecessor, so later analyses do not lose them.
        Fails:   never.
        Errors:  never.
        """
        for stmt in stmts or []:
            cur = self._walk_stmt(stmt, cur)
            if cur is None:
                # Path terminated (RETURN/THROW/BREAK/CONTINUE). Remaining
                # statements are unreachable; keep them in a detached block so
                # later analyses don't lose them, but it has no predecessor.
                cur = self._new_block(BLK_NORMAL, "unreachable")
        return cur

    def _walk_stmt(self, stmt, cur):
        """Does:    adds one statement to the graph: a terminator ends the path, a branch, loop,
                 TRY, CONCURRENT, PARALLEL or SYNCHRONIZED splits and rejoins, UNSAFE and BLOCK are
                 walked inline, and anything else is appended to the open block.
        When:    _walk_block, for each statement.
        Expects: stmt: one statement. cur: the open block's id.
        Returns: the block control falls through to, or None after RETURN, PANIC, UNREACHABLE!,
                 BREAK or CONTINUE; a PARALLEL returns `cur`, since the calling thread continues
                 past it immediately.
        Mutates: self: blocks, edges and, while inside a loop or CONCURRENT, the context stacks.
        Fails:   a BREAK or CONTINUE outside a loop gets no edge.
        Errors:  never.

        UNREACHABLE! diverges: it ends the program unconditionally, never unwinding to a
        handler, so it edges to the method exit, not to a TRY handler. A WHEN ... IMPLEMENTS/IS
        marks both arms `dead_arm`: only monomorphization knows which survives. A BREAK or
        CONTINUE targets the innermost loop; its label is not read.
        """
        # ── terminators ──────────────────────────────────────────────────────
        if isinstance(stmt, (ReturnStmt, MultiReturnStmt)):
            self._emit(stmt, cur)
            self._edge(cur, self.exit, EDGE_NORMAL)
            return None

        if isinstance(stmt, PanicStmt):
            self._emit(stmt, cur)
            self._edge(cur, self._unwind_target(), EDGE_EXCEPTIONAL)
            return None

        # UNREACHABLE! diverges (always-on, unconditional abort). Control
        # never continues past it — it terminates the path, satisfying
        # definite-return / exhaustiveness in a branch that can't produce a
        # value. It aborts (no unwind to a handler), so it edges to the method
        # exit, not to a TRY handler.
        if isinstance(stmt, UnreachableStmt):
            self._emit(stmt, cur)
            self._edge(cur, self.exit, EDGE_NORMAL)
            return None

        if isinstance(stmt, BreakStmt):
            self._emit(stmt, cur)
            if self._loop_stack:
                self._edge(cur, self._loop_stack[-1][1], EDGE_BRANCH)
            return None

        if isinstance(stmt, ContStmt):
            self._emit(stmt, cur)
            if self._loop_stack:
                self._edge(cur, self._loop_stack[-1][0], EDGE_LOOP_BACK)
            return None

        # ── IF / ELIF / ELSE ─────────────────────────────────────────────────
        if isinstance(stmt, IfStmt):
            join = self._new_block(BLK_NORMAL, "if_join")
            arms = [stmt.if_clause] + list(stmt.elif_clauses or [])
            for clause in arms:
                b = self._new_block(BLK_NORMAL, "if_arm")
                self._edge(cur, b, EDGE_BRANCH)
                out = self._walk_block(clause.body, b)
                self._edge(out, join, EDGE_NORMAL)
            if stmt.else_body is not None:
                b = self._new_block(BLK_NORMAL, "else_arm")
                self._edge(cur, b, EDGE_BRANCH)
                out = self._walk_block(stmt.else_body, b)
                self._edge(out, join, EDGE_NORMAL)
            else:
                # No else — condition-false falls straight through.
                self._edge(cur, join, EDGE_BRANCH)
            return join

        # ── MATCH (type-narrowing) / VALUE MATCH ─────────────────────────────
        if isinstance(stmt, MatchStmt):
            return self._walk_arms(
                cur,
                [wc.body for wc in (stmt.when_clauses or [])],
                getattr(stmt, "none_body", None),
                "match",
            )
        if isinstance(stmt, ValueMatchStmt):
            return self._walk_arms(
                cur,
                [wc.body for wc in (stmt.when_clauses or [])],
                getattr(stmt, "default_body", None),
                "valuematch",
            )

        # ── WHEN ... IMPLEMENTS/IS (constexpr conditional — dead-arm) ─────────
        if isinstance(stmt, WhenImplementsStmt):
            join = self._new_block(BLK_NORMAL, "whenimpl_join")
            for body, lbl in ((stmt.if_body, "whenimpl_if"), (stmt.else_body, "whenimpl_else")):
                b = self._new_block(BLK_DEAD_ARM, lbl)
                self._edge(cur, b, EDGE_DEAD_ARM)
                out = self._walk_block(body or [], b)
                self._edge(out, join, EDGE_NORMAL)
            return join

        # ── pre-test loops (head → body → back; head → after) ────────────────
        if isinstance(
            stmt,
            (
                WhileStmt,
                ForStmt,
                ForInStmt,
                ForEachStmt,
                LoopIterStmt,
                CStyleForStmt,
                UntilStmt,
                RepeatStmt,
            ),
        ):
            # C-style FOR runs its init once, before the head.
            if isinstance(stmt, CStyleForStmt) and getattr(stmt, "init", None):
                self._emit(stmt.init, cur)
            head = self._new_block(BLK_NORMAL, "loop_head")
            self._edge(cur, head, EDGE_NORMAL)
            after = self._new_block(BLK_NORMAL, "loop_after")
            body = self._new_block(BLK_NORMAL, "loop_body")
            self._edge(head, body, EDGE_BRANCH)  # enter the loop
            self._edge(head, after, EDGE_BRANCH)  # skip / exhausted
            self._loop_stack.append((head, after))
            out = self._walk_block(stmt.body, body)
            self._loop_stack.pop()
            self._edge(out, head, EDGE_LOOP_BACK)
            return after

        # ── post-test loop (DO ... WHILE) — body runs at least once ──────────
        if isinstance(stmt, DoWhileStmt):
            body = self._new_block(BLK_NORMAL, "dowhile_body")
            self._edge(cur, body, EDGE_NORMAL)
            test = self._new_block(BLK_NORMAL, "dowhile_test")
            after = self._new_block(BLK_NORMAL, "dowhile_after")
            self._loop_stack.append((test, after))
            out = self._walk_block(stmt.body, body)
            self._loop_stack.pop()
            self._edge(out, test, EDGE_NORMAL)
            self._edge(test, body, EDGE_LOOP_BACK)  # condition true → repeat
            self._edge(test, after, EDGE_BRANCH)  # condition false → exit
            return after

        # ── TRY / CATCH / FINALLY (single dual-predecessor finally) ──────────
        if isinstance(stmt, TryStmt):
            return self._walk_try(stmt, cur)

        # ── CONCURRENT (spawn/join scope) ────────────────────────────────────
        if isinstance(stmt, ConcurrentStmt):
            spawn = self._new_block(BLK_SPAWN, "concurrent_spawn")
            join = self._new_block(BLK_JOIN, "concurrent_join")
            self._edge(cur, spawn, EDGE_NORMAL)
            # join-before-unwind: a THROW inside the body joins first.
            self._handler_stack.append(join)
            self._concurrent_stack.append(join)
            out = self._walk_block(stmt.body, spawn)
            self._concurrent_stack.pop()
            self._handler_stack.pop()
            # The calling thread reaches the join (all tasks joined) at close brace.
            self._edge(out, join, EDGE_NORMAL)
            return join

        # ── PARALLEL (task launch; non-blocking — caller falls through) ──────
        if isinstance(stmt, ParallelStmt):
            task = self._new_block(BLK_SPAWN, "parallel_task")
            self._edge(cur, task, EDGE_SPAWN)
            out = self._walk_block(stmt.body, task)
            # The task joins at the innermost enclosing CONCURRENT's join node
            # (flat join model); if none, it unwinds to the method exit.
            join_target = self._concurrent_stack[-1] if self._concurrent_stack else self.exit
            self._edge(out, join_target, EDGE_JOIN)
            # The calling thread continues past PARALLEL immediately.
            return cur

        # ── SYNCHRONIZED — scoped lock; control flows through the body ───────
        if isinstance(stmt, SynchronizedStmt):
            b = self._new_block(BLK_NORMAL, "synchronized")
            self._edge(cur, b, EDGE_NORMAL)
            out = self._walk_block(stmt.body, b)
            after = self._new_block(BLK_NORMAL, "synchronized_after")
            self._edge(out, after, EDGE_NORMAL)
            return after

        # ── nested scopes (UNSAFE / BLOCK) — inline-walk the body ────────────
        if isinstance(stmt, (UnsafeStmt, BlockStmt)):
            return self._walk_block(stmt.body, cur)

        # ── straight-line statement ──────────────────────────────────────────
        self._emit(stmt, cur)
        return cur

    # -- helpers ---------------------------------------------------------------

    def _unwind_target(self) -> int:
        """Does:    names where a THROW, or an exceptional exit, unwinds: the innermost handler
                 inside a TRY or CONCURRENT, else out of the method.
        When:    _walk_stmt, for PANIC; _walk_try, for the exception that propagates through
                 FINALLY.
        Expects: nothing.
        Returns: the handler block's id, or the exit block's.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self._handler_stack[-1] if self._handler_stack else self.exit

    def _walk_arms(self, cur, arm_bodies, fallthrough_body, label):
        """Does:    fans a MATCH or value MATCH out into one branch per arm, each rejoining at a
                 single merge block.
        When:    _walk_stmt, for MatchStmt and ValueMatchStmt.
        Expects: cur: the open block's id. arm_bodies: each WHEN arm's body. fallthrough_body: the
                 NONE/default body, or None. label: the block-label prefix.
        Returns: the merge block's id.
        Mutates: self: blocks and edges.
        Fails:   never.
        Errors:  never.

        A missing default/none arm is the condition-false pass-through path.
        """
        join = self._new_block(BLK_NORMAL, f"{label}_join")
        for body in arm_bodies:
            b = self._new_block(BLK_NORMAL, f"{label}_arm")
            self._edge(cur, b, EDGE_BRANCH)
            out = self._walk_block(body, b)
            self._edge(out, join, EDGE_NORMAL)
        if fallthrough_body is not None:
            b = self._new_block(BLK_NORMAL, f"{label}_default")
            self._edge(cur, b, EDGE_BRANCH)
            out = self._walk_block(fallthrough_body, b)
            self._edge(out, join, EDGE_NORMAL)
        else:
            self._edge(cur, join, EDGE_BRANCH)
        return join

    def _walk_try(self, stmt, cur):
        """Does:    adds a TRY: its body, the catch dispatch and catch bodies, and a single FINALLY
                 block reached from both the normal and the exceptional path.
        When:    _walk_stmt, for TryStmt.
        Expects: stmt: the TryStmt. cur: the open block's id.
        Returns: the `try_after` block's id.
        Mutates: self: blocks, edges and, while the body is walked, the handler stack.
        Fails:   never.
        Errors:  never.

        A THROW in the body lands on the catch dispatch when there are catch clauses, else
        straight on FINALLY. The FINALLY block exists even when its body is empty, so the
        dual-predecessor shape holds, and its body is walked once (the oracle's single walk,
        not emit's duplication); from it an exceptional edge keeps unwinding to the enclosing
        handler or the method exit.
        """
        try_block = self._new_block(BLK_NORMAL, "try_body")
        self._edge(cur, try_block, EDGE_NORMAL)

        # The single finally node — reached from BOTH the normal and the
        # exceptional path (dual predecessors). Always present as a join even
        # when finally_body is empty, so the dual-predecessor shape holds.
        finally_block = self._new_block(BLK_FINALLY, "finally")

        catch_clauses = getattr(stmt, "catch_clauses", None) or []
        # Where a THROW inside the try body lands: catch-dispatch if there are
        # catch clauses, else straight to finally (unwind).
        if catch_clauses:
            catch_entry = self._new_block(BLK_NORMAL, "catch_dispatch")
            handler = catch_entry
        else:
            catch_entry = None
            handler = finally_block

        self._handler_stack.append(handler)
        try_out = self._walk_block(stmt.body, try_block)
        self._handler_stack.pop()
        # Normal try exit → finally.
        self._edge(try_out, finally_block, EDGE_NORMAL)

        if catch_entry is not None:
            for cc in catch_clauses:
                cb = self._new_block(BLK_NORMAL, "catch_body")
                self._edge(catch_entry, cb, EDGE_BRANCH)
                cc_out = self._walk_block(cc.body, cb)
                self._edge(cc_out, finally_block, EDGE_NORMAL)
            # Unmatched exception type → finally then re-raise (unwind).
            self._edge(catch_entry, finally_block, EDGE_EXCEPTIONAL)

        # Finally body walks once (oracle single-walk, NOT emit's duplication).
        fin_out = self._walk_block(stmt.finally_body or [], finally_block)
        after = self._new_block(BLK_NORMAL, "try_after")
        self._edge(fin_out, after, EDGE_NORMAL)
        # Exceptional continuation: an exception that propagated through finally
        # keeps unwinding to the enclosing handler / method exit.
        self._edge(fin_out, self._unwind_target(), EDGE_EXCEPTIONAL)
        return after


# ── Public API ───────────────────────────────────────────────────────────────


def build_cfg(body: list, method_name: str = "<anon>") -> Cfg:
    """Does:    builds the control-flow graph of one method or INIT body.
    When:    analyze/facts._moves, for every executable body; cfg_crosscheck; tests/test_cfg.py.
    Expects: body: the body's statement list. method_name: its name, `<anon>` by default.
    Returns: the Cfg.
    Mutates: nothing; the AST is untouched.
    Fails:   never.
    Errors:  never.
    """
    return _CfgBuilder(method_name).build(body)


def build_program_cfgs(program) -> dict:
    """Does:    builds a Cfg for every INIT, extra INIT and method body of every class of a program,
             mirroring the iteration of `move_analysis.analyze_program`.
    When:    tests/test_cfg.py; no caller in the compiler.
    Expects: program: a Program.
    Returns: {(class name, body name): Cfg}, the extra INITs named `INIT#1`, `INIT#2`, ...; empty
             for a program with no classes.
    Mutates: nothing; pure analysis, no diagnostics.
    Fails:   never.
    Errors:  never.
    """
    cfgs: dict = {}
    for c in program.classes:
        contexts = []
        if getattr(c, "init", None) is not None:
            contexts.append(("INIT", c.init.body))
        for i, ii in enumerate(getattr(c, "extra_inits", None) or []):
            contexts.append((f"INIT#{i + 1}", ii.body))
        for m in c.methods:
            contexts.append((m.name, m.body))
        for mname, mbody in contexts:
            cfgs[(c.name, mname)] = build_cfg(mbody, method_name=mname)
    return cfgs
