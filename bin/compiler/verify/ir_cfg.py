# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/ir_cfg.py — the IR-keyed control-flow graph (OFA Layer 1)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The strongest control-flow substrate for the Ownership-Flow Analyzer (OFA
#   Layer 1). A basic-block CFG with TYPED edges built directly from the typed,
#   validated `Ir*` node set — every non-local edge (early RETURN, BREAK/CONTINUE,
#   PANIC/unwind, task spawn/join, FINALLY) made explicit, so a soundness proof
#   that lives or dies on handling *every* path has one to walk. The Layer-2 flow
#   passes (ownership_flow, loan_flow, escape_flow, recovery_flow, …) run their
#   monotone dataflow fixpoints over this graph.
#
#   PORTED, NOT REUSED, from `analyze/cfg.py`. That AST-keyed builder proved the
#   shape (typed edges, spawn/join, dual-predecessor FINALLY) but is keyed on
#   surface AST statements and lives in the analyze phase. The CFG must be
#   IR-keyed, and this component lives in `verify/` (the walk phase), NOT `evir/`:
#   it is a walk-side artifact, rebuilt from the carried statement tree. It reads
#   `evir`'s `Ir*` nodes one-way (verify → evir), the same shape cxx_emit already
#   uses; `evir` imports nothing back, so there is no cycle. The container structs
#   below are a self-contained copy of cfg.py's, not an import of them.
#
#   Timing. `Ir*` nodes exist only after build_ir (the terminal construction
#   pass). So this runs POST-build_ir, over a constructed IrModule — never in the
#   analyzer pipeline (where no IR exists yet). `build_module_ir_cfgs` is the entry
#   point: verify/driver.run_verify builds the per-method CFG cache with it once per
#   module build and threads it into every flow pass. It is pure structure and
#   never alters emitted output.
# ─────────────────────────────────────────────────────────────────────────────
"""IR-keyed control-flow graph — OFA Layer 1."""

from __future__ import annotations

import dataclasses as _dc
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..common import primitives
from ..evir import nodes as ir

if TYPE_CHECKING:
    from ..evir.module import IrModule


# ── Edge / block / graph dataclasses (self-contained port of analyze/cfg.py) ──

# Edge kinds — how control reaches one block from another.
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
EDGE_NORMAL      = "normal"        # straight fall-through between blocks
EDGE_BRANCH      = "branch"        # conditional arm (IF/MATCH/WHEN, loop enter/exit)
EDGE_LOOP_BACK   = "loop_back"     # loop back edge (body → head/test)
EDGE_EXCEPTIONAL = "exceptional"   # PANIC / unwind into a handler or out of the method
EDGE_SPAWN       = "spawn"         # CONCURRENT/PARALLEL task launch
# fmt: on

# Index into a `_loop_stack` frame `(continue_bid, break_bid, label)`. Named
# rather than literal because the two jumps differ ONLY by which slot they read.
_CONTINUE = 0
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
_BREAK    = 1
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
    stmts: list = field(default_factory=list)  # leaf Ir* statements in this block
    # A runtime `WHEN <local> IS <Class>` THEN-arm entry: `(subject, class)`. Inside
    # the arm the subject is proven to be that class, which is the provenance a
    # recovery (`Dot d := held`) needs (verify/recovery_flow.py).
    narrow: tuple | None = None


@dataclass
class IrCfg:
    """A control-flow graph for one IR method/INIT body.

    `blocks` is keyed by block id; `entry`/`exit` are the ids of the synthetic
    entry and exit blocks (every method has exactly one of each). `edges` is a
    flat list of typed `CfgEdge`s; the `successors`/`predecessors` helpers index
    it on demand (graphs are small — per-method — so no adjacency cache)."""

    method_name: str
    entry: int
    exit: int
    blocks: dict  # dict[int, BasicBlock]
    edges: list  # list[CfgEdge]

    def successors(self, bid: int) -> list:
        """Does:    lists the edges that leave a block.
        When:    reachable_from_entry, and the flow walks: lifetime, loan_flow, residence,
                 dataflow and ref_lifecycle.holder_outlives.
        Expects: bid: a block id.
        Returns: every CfgEdge whose `src` is bid, in edge order; empty for an exit or unknown id.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return [e for e in self.edges if e.src == bid]

    def predecessors(self, bid: int) -> list:
        """Does:    lists the edges that enter a block.
        When:    dataflow.run_forward, loan_flow and recovery_flow, merging predecessor states.
        Expects: bid: a block id.
        Returns: every CfgEdge whose `dst` is bid, in edge order; empty for the entry or an
                 unknown id.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return [e for e in self.edges if e.dst == bid]

    def block(self, bid: int) -> BasicBlock:
        """Does:    hands back one block by id.
        When:    no caller in the compiler or its tests; callers index `blocks` directly.
        Expects: bid: a block id present in `blocks`.
        Returns: the BasicBlock.
        Mutates: nothing.
        Fails:   never.
        Errors:  KeyError for an id not in `blocks`.
        """
        return self.blocks[bid]

    def reachable_from_entry(self) -> set:
        """Does:    collects every block reachable from `entry` over all edge kinds.
        When:    can_fall_through; dataflow.run_forward and run_backward, loan_flow and
                 recovery_flow, to skip dead blocks.
        Expects: nothing.
        Returns: the set of reachable block ids, `entry` included.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Follows every edge — including `dead_arm` (both WhenImplements arms are
        live pre-monomorphization) — so it is a control-flow OVER-approximation.
        Blocks holding code after an unconditional RETURN/PANIC have no incoming
        edge, so they fall out of this set automatically.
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
        """Does:    tells whether control can run off the end of the body without a RETURN or PANIC:
                 the CFG-derived definite-return verdict.
        When:    the ir_cfg tests; the compiler's own cross-check uses analyze/cfg.py's graph.
        Expects: nothing.
        Returns: True when a reachable block has a fallthrough edge to the exit; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Branch arms that all RETURN leave their join unreachable (its only predecessors are
        the post-terminator dead blocks), so this answers IF/MATCH/WHEN-IMPLEMENTS
        all-paths-return precisely; loops stay conservative (the exit branch is always taken
        structurally).
        """
        reach = self.reachable_from_entry()
        return any(e.src in reach for e in self.edges if e.kind == EDGE_FALLTHROUGH)


# ── throw analysis (call-site unwind) ────────────────────────────────────────

# CHECKED ARITHMETIC RAISES WITHOUT A CALL. Integer `/` `%` and the
# shifts lower to `_ev_checkdiv`/`_ev_checkmod`/`_ev_shl`/`_ev_shr`, `+ - *` to
# `_ev_checkadd`/`sub`/`mul` unless the analyzer proved them (`overflow_proven`),
# and `~/` to `_ev_floordiv` on every operand type: each throws MathError. Before
# this a TRY whose only throw was `10 / z` had no edge to its RECOVER, so the
# RECOVER body was unreachable and no flow pass checked it — a use-after-free and
# an unchecked downcast both built clean. Over-approximate, as the rest of the
# throw set is: a constant divisor the emitter proves safe still gets an edge.
_INT_KINDS = frozenset({"signed_int", "unsigned_int", "binary", "char"})
_CHECKED_INT_OPS = frozenset({"/", "%", "LSHIFT", "RSHIFT"})
_OVERFLOW_OPS = frozenset({"+", "-", "*"})


def _is_int(t) -> bool:
    """Does:    tests whether a type is an integer primitive: signed, unsigned, binary or char.
    When:    _binary_may_raise, on each operand's type.
    Expects: t: a ResolvedType, or None.
    Returns: True when its declaration names a primitive of one of the `_INT_KINDS`; False for
             None, no declaration, or any other primitive or type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    decl = getattr(t, "decl", None)
    if decl is None:
        return False
    p = primitives.get(primitives.canonical(decl.name) or "")
    return p is not None and p.kind in _INT_KINDS


def _binary_may_raise(e: "ir.IrBinary") -> bool:
    """Does:    tells whether a binary operation is checked arithmetic that can throw MathError.
    When:    _val_has_call, on every IrBinary it meets.
    Expects: e: an IrBinary.
    Returns: True for `~/` on any operands; for `/`, `%` and the shifts, when either operand is
             an integer; for `+ - *`, when either is an integer and the analyzer did not prove
             it free of overflow. False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if e.op == "~/":
        return True
    ints = _is_int(getattr(e.left, "type", None)) or _is_int(getattr(e.right, "type", None))
    if e.op in _CHECKED_INT_OPS:
        return ints
    if e.op in _OVERFLOW_OPS:
        return ints and not e.overflow_proven
    return False


def _incdec_may_raise(e: "ir.IrUnary") -> bool:
    """Does:    tells whether a `++` / `--` is checked and can throw MathError (#705).
    When:    _val_has_call, on every IrUnary it meets.
    Expects: e: an IrUnary.
    Returns: True for `++` / `--` (prefix or postfix) on a signed or unsigned integer the
             analyzer did not prove in range; False otherwise, a float, an octet and a code
             point included, whose step the backends leave unchecked.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if e.op not in ("++pre", "--pre", "++post", "--post") or e.overflow_proven:
        return False
    decl = getattr(getattr(e.operand, "type", None), "decl", None)
    p = primitives.get(primitives.canonical(decl.name) or "") if decl is not None else None
    return p is not None and p.kind in ("signed_int", "unsigned_int")


def _val_has_call(v, top: bool = False) -> bool:
    """Does:    tells whether a node's expression subtree holds a call, a CREATE, or checked
             arithmetic that can raise.
    When:    _stmt_may_throw, and itself, recursively over fields, lists and tuples.
    Expects: v: an Ir* node, a list or tuple of them, or any field value. top: True for the
             statement being asked about, so its own fields are searched.
    Returns: True when such a node is found (an unproven integer `++` / `--` counts as
             checked arithmetic); False otherwise. It stops at a nested statement
             (those are walked by the CFG builder itself, not folded into their parent's
             throw set).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(v, (ir.IrCall, ir.IrCreate)):
        return True
    if isinstance(v, ir.IrBinary) and _binary_may_raise(v):
        return True
    if isinstance(v, ir.IrUnary) and _incdec_may_raise(v):
        return True
    if isinstance(v, ir.IrStmt) and not top:
        return False
    if _dc.is_dataclass(v) and not isinstance(v, type):
        return any(_val_has_call(getattr(v, f.name)) for f in _dc.fields(v))
    if isinstance(v, (list, tuple)):
        return any(_val_has_call(x) for x in v)
    return False


def _stmt_may_throw(stmt) -> bool:
    """Does:    over-approximates whether a leaf statement may PANIC.
    When:    _IrCfgBuilder._walk_stmt, on every straight-line statement, to decide on an
             exceptional edge.
    Expects: stmt: a leaf Ir* statement.
    Returns: True when it contains a call or a CREATE (bounds, ASSERT!, an explicit PANIC, a
             throwing callee, or an INIT that panics mid-construction), or checked integer
             arithmetic (MathError); False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Sound-first — refine only if the CFG bloats.
    """
    return _val_has_call(stmt, top=True)


# ── Builder ──────────────────────────────────────────────────────────────────


class _IrCfgBuilder:
    """Threads a 'current open block' through an `Ir*` statement list, splitting
    at branches and rejoining at merge points. `_walk_*` returns the id of the
    block control falls through to, or `None` when the path is terminated by a
    RETURN / PANIC / BREAK / CONTINUE / UNREACHABLE (no fall-through)."""

    def __init__(self, method_name: str):
        """Does:    starts a builder for one body, with its entry and exit blocks made.
        When:    build_ir_cfg.
        Expects: method_name: the label the finished IrCfg carries.
        Returns: nothing.
        Mutates: self: empty blocks and edges, empty loop/handler/CONCURRENT/task stacks, and block 0
                 (entry) and block 1 (exit).
        Fails:   never.
        Errors:  never.
        """
        self.method_name = method_name
        self.blocks: dict = {}
        self.edges: list = []
        self._next = 0
        # context stacks
        self._loop_stack: list = []  # (continue_bid, break_bid, label) — see _jump_target
        self._handler_stack: list = []  # bid to unwind PANICs into
        self._concurrent_stack: list = []  # join_bid of the enclosing CONCURRENT
        self._task_stack: list = []  # where the innermost PARALLEL body ends (its join)
        self.entry = self._new_block(BLK_ENTRY, "entry")
        self.exit = self._new_block(BLK_EXIT, "exit")

    # -- low-level construction ------------------------------------------------

    def _new_block(self, kind: str = BLK_NORMAL, label: str = "") -> int:
        """Does:    makes a new, empty block with the next id.
        When:    everywhere the builder needs a block: arms, joins, loop parts, TRY parts.
        Expects: kind: a BLK_* kind. label: a readable name for the block.
        Returns: the new block's id.
        Mutates: self.blocks gains the block; self._next advances.
        Fails:   never.
        Errors:  never.
        """
        bid = self._next
        self._next += 1
        self.blocks[bid] = BasicBlock(bid=bid, kind=kind, label=label)
        return bid

    def _edge(self, src, dst, kind: str = EDGE_NORMAL) -> None:
        """Does:    adds a typed edge between two blocks.
        When:    everywhere the builder connects blocks.
        Expects: src, dst: block ids, either possibly None. kind: an EDGE_* kind.
        Returns: nothing.
        Mutates: self.edges gains the edge.
        Fails:   does nothing when src or dst is None (a terminated path).
        Errors:  never.
        """
        if src is None or dst is None:
            return
        self.edges.append(CfgEdge(src=src, dst=dst, kind=kind))

    def _emit(self, stmt, cur: int) -> None:
        """Does:    appends a statement to a block.
        When:    _walk_stmt, for terminators and straight-line statements; _cond, for a condition.
        Expects: stmt: an Ir* statement. cur: an existing block id.
        Returns: nothing.
        Mutates: the block's `stmts`.
        Fails:   never.
        Errors:  KeyError for an unknown block id: a compiler bug, never a user error.
        """
        self.blocks[cur].stmts.append(stmt)

    # -- top-level entry -------------------------------------------------------

    def build(self, body) -> IrCfg:
        """Does:    walks the whole body and packages the finished graph.
        When:    build_ir_cfg, once per builder.
        Expects: body: the method's Ir* statements.
        Returns: the IrCfg. A body that can run off its end gets a fallthrough edge to the exit,
                 tagged apart from a RETURN's normal edge so `can_fall_through` can tell them
                 apart.
        Mutates: self.blocks and self.edges, filled by the walk; the IrCfg shares them.
        Fails:   never.
        Errors:  none of its own; an error walking a statement propagates.
        """
        out = self._walk_block(body, self.entry)
        # Implicit fall-off-the-end → method exit. Tagged distinctly from a
        # RETURN's normal edge so `can_fall_through` can tell them apart.
        if out is not None:
            self._edge(out, self.exit, EDGE_FALLTHROUGH)
        return IrCfg(
            method_name=self.method_name,
            entry=self.entry,
            exit=self.exit,
            blocks=self.blocks,
            edges=self.edges,
        )

    # -- block / statement walk ------------------------------------------------

    def _walk_block(self, stmts, cur):
        """Does:    walks a statement list from the given block, threading the open block through.
        When:    build, and _walk_stmt and its helpers, for every nested body.
        Expects: stmts: Ir* statements, or None. cur: the open block's id.
        Returns: the block control falls out of. After a terminator it is a fresh "unreachable"
                 block with no predecessor, holding what follows so later analyses do not lose it.
        Mutates: self.blocks and self.edges.
        Fails:   never.
        Errors:  none of its own; an error walking a statement propagates.
        """
        for stmt in stmts or ():
            cur = self._walk_stmt(stmt, cur)
            if cur is None:
                # Path terminated (RETURN/PANIC/BREAK/CONTINUE/UNREACHABLE).
                # Remaining statements are unreachable; park them in a detached
                # block so later analyses don't lose them, but it has no
                # predecessor (falls out of reachable_from_entry).
                cur = self._new_block(BLK_NORMAL, "unreachable")
        return cur

    def _walk_stmt(self, stmt, cur):
        """Does:    places one statement in the graph, splitting and joining blocks as control
                 flows.
        When:    _walk_block, for each statement.
        Expects: stmt: an Ir* statement. cur: the open block's id.
        Returns: the block control continues in; None after a RETURN, PANIC, UNREACHABLE, BREAK
                 or CONTINUE. A straight-line statement that may throw ends its block and
                 continues in a new "after_call" block.
        Mutates: self.blocks, self.edges, and the loop and handler stacks while a construct
                 is open; each push is popped before it returns.
        Fails:   a BREAK or CONTINUE with no target gets no edge.
        Errors:  none of its own; an error building a node propagates.
        """
        # ── terminators ──────────────────────────────────────────────────────
        if isinstance(stmt, (ir.IrReturn, ir.IrMultiReturn)):
            self._emit(stmt, cur)
            if self._task_stack:
                # A RETURN in a PARALLEL body ends the task, not the method
                # (I.L.ii(d)); drop_insertion stops its RETURN at the same barrier. The
                # task's end is its join, exactly as when it falls off its body.
                self._edge(cur, self._task_stack[-1], EDGE_JOIN)
            else:
                self._edge(cur, self.exit, EDGE_NORMAL)
            return None

        if isinstance(stmt, ir.IrPanic):
            self._emit(stmt, cur)
            self._edge(cur, self._unwind_target(), EDGE_EXCEPTIONAL)
            return None

        # UNREACHABLE! diverges (always-on, unconditional abort). Control never
        # continues past it — it terminates the path, satisfying definite-return
        # in a branch that can't produce a value. It aborts (no unwind to a
        # handler), so it edges to the method exit, not a TRY handler.
        if isinstance(stmt, ir.IrUnreachable):
            self._emit(stmt, cur)
            self._edge(cur, self.exit, EDGE_NORMAL)
            return None

        if isinstance(stmt, ir.IrBreak):
            self._emit(stmt, cur)
            tgt = self._jump_target(getattr(stmt, "label", None), _BREAK)
            if tgt is not None:
                self._edge(cur, tgt, EDGE_BRANCH)
            return None

        if isinstance(stmt, ir.IrContinue):
            self._emit(stmt, cur)
            tgt = self._jump_target(getattr(stmt, "label", None), _CONTINUE)
            if tgt is not None:
                self._edge(cur, tgt, EDGE_LOOP_BACK)
            return None

        # ── IF / ELIF / ELSE (IrIf.clauses = [if, elif, …] + else_body) ──────
        if isinstance(stmt, ir.IrIf):
            join = self._new_block(BLK_NORMAL, "if_join")
            for clause in stmt.clauses:
                self._cond(getattr(clause, "cond", None), cur)
            for clause in stmt.clauses:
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
                # No else — condition-false falls straight through to the join.
                self._edge(cur, join, EDGE_BRANCH)
            return join

        # ── desugared pipe-call IF (bind temp, test STATUS, branch) ──────────
        if isinstance(stmt, ir.IrPipeIf):
            join = self._new_block(BLK_NORMAL, "pipeif_join")
            self._cond(getattr(stmt, "call", None), cur)
            b = self._new_block(BLK_NORMAL, "pipeif_then")
            self._edge(cur, b, EDGE_BRANCH)
            out = self._walk_block(stmt.then_body, b)
            self._edge(out, join, EDGE_NORMAL)
            if stmt.else_body is not None:
                b = self._new_block(BLK_NORMAL, "pipeif_else")
                self._edge(cur, b, EDGE_BRANCH)
                out = self._walk_block(stmt.else_body, b)
                self._edge(out, join, EDGE_NORMAL)
            else:
                self._edge(cur, join, EDGE_BRANCH)
            return join

        # ── MATCH (type-narrow / value / condition), collapsed IrMatch ───────
        if isinstance(stmt, ir.IrMatch):
            self._cond(getattr(stmt, "subject", None), cur)
            return self._walk_arms(cur, [a.body for a in stmt.arms], stmt.default_body, "match")

        # ── WHEN … IMPLEMENTS/IS (constexpr conditional — dead-arm) ──────────
        if isinstance(stmt, ir.IrWhenImplements):
            join = self._new_block(BLK_NORMAL, "whenimpl_join")
            for body, lbl in ((stmt.then_body, "whenimpl_if"), (stmt.else_body, "whenimpl_else")):
                b = self._new_block(BLK_DEAD_ARM, lbl)
                if (
                    lbl == "whenimpl_if"
                    and stmt.resolution == "runtime"
                    and stmt.predicate == "IS"
                    and not stmt.negated
                ):
                    self.blocks[b].narrow = (stmt.type_param, stmt.test_type)
                self._edge(cur, b, EDGE_DEAD_ARM)
                out = self._walk_block(body or (), b)
                self._edge(out, join, EDGE_NORMAL)
            return join

        # ── pre-test loops (head → body → back; head → after) ────────────────
        # Every IrLoop form except DO_WHILE, plus the desugared pipe-WHILE and
        # the N-D coordinate walk, is a pre-test loop for control-flow purposes.
        if isinstance(stmt, ir.IrLoop) and stmt.form is not ir.LoopForm.DO_WHILE:
            # C-style FOR runs its init once, before the head.
            if stmt.form is ir.LoopForm.C_STYLE and stmt.init is not None:
                self._emit(stmt.init, cur)
            return self._pretest_loop(
                stmt.body, cur, getattr(stmt, "label", None), cond=getattr(stmt, "cond", None)
            )

        if isinstance(stmt, ir.IrPipeWhile):
            # Desugared forms carry no user label — nothing can name them.
            return self._pretest_loop(stmt.body, cur, cond=getattr(stmt, "call", None))

        # ── post-test loop (DO … WHILE) — body runs at least once ────────────
        if isinstance(stmt, ir.IrLoop) and stmt.form is ir.LoopForm.DO_WHILE:
            body = self._new_block(BLK_NORMAL, "dowhile_body")
            self._edge(cur, body, EDGE_NORMAL)
            test = self._new_block(BLK_NORMAL, "dowhile_test")
            after = self._new_block(BLK_NORMAL, "dowhile_after")
            self._loop_stack.append((test, after, getattr(stmt, "label", None)))
            out = self._walk_block(stmt.body, body)
            self._loop_stack.pop()
            self._edge(out, test, EDGE_NORMAL)
            self._cond(getattr(stmt, "cond", None), test)
            self._edge(test, body, EDGE_LOOP_BACK)  # condition true → repeat
            self._edge(test, after, EDGE_BRANCH)  # condition false → exit
            return after

        # ── TRY / CATCH / FINALLY (single dual-predecessor finally) ──────────
        if isinstance(stmt, ir.IrTry):
            return self._walk_try(stmt, cur)

        # ── CONCURRENT (spawn/join scope) ────────────────────────────────────
        if isinstance(stmt, ir.IrConcurrent):
            spawn = self._new_block(BLK_SPAWN, "concurrent_spawn")
            join = self._new_block(BLK_JOIN, "concurrent_join")
            self._edge(cur, spawn, EDGE_NORMAL)
            # join-before-unwind: a PANIC inside the body joins first.
            self._handler_stack.append(join)
            self._concurrent_stack.append(join)
            out = self._walk_block(stmt.body, spawn)
            self._concurrent_stack.pop()
            self._handler_stack.pop()
            # The calling thread reaches the join (all tasks joined) at close brace.
            self._edge(out, join, EDGE_NORMAL)
            return join

        # ── PARALLEL (task launch; non-blocking — caller falls through) ──────
        if isinstance(stmt, ir.IrParallel):
            task = self._new_block(BLK_SPAWN, "parallel_task")
            self._edge(cur, task, EDGE_SPAWN)
            # The task joins at the innermost enclosing CONCURRENT's join node
            # (flat join model); if none, it unwinds to the method exit.
            join_target = self._concurrent_stack[-1] if self._concurrent_stack else self.exit
            # The body is a task's own: a RETURN in it ends there (above), and no loop
            # outside it encloses it (the parser refuses a BREAK / CONTINUE that would
            # leave it, E4004 / E4005 / E4036).
            self._task_stack.append(join_target)
            enclosing_loops, self._loop_stack = self._loop_stack, []
            try:
                out = self._walk_block(stmt.body, task)
            finally:
                self._loop_stack = enclosing_loops
                self._task_stack.pop()
            self._edge(out, join_target, EDGE_JOIN)
            # The calling thread continues past PARALLEL immediately.
            return cur

        # ── SYNCHRONIZED — scoped lock; control flows through the body ───────
        if isinstance(stmt, ir.IrSynchronized):
            b = self._new_block(BLK_NORMAL, "synchronized")
            self._edge(cur, b, EDGE_NORMAL)
            out = self._walk_block(stmt.body, b)
            after = self._new_block(BLK_NORMAL, "synchronized_after")
            self._edge(out, after, EDGE_NORMAL)
            return after

        # ── nested scopes (UNSAFE / BLOCK) — inline-walk the body ────────────
        # A LABELLED block is different: `BREAK <name>` targets it, so it
        # needs a real join block to edge into. Push a BREAK-ONLY frame —
        # `continue_bid` is None because a block has no next iteration, which is
        # also what keeps an UNLABELLED break from ever selecting it.
        # Unlabelled blocks keep the inline walk, so no CFG shape changes where
        # no label exists.
        if isinstance(stmt, ir.IrBlock) and getattr(stmt, "label", None):
            after = self._new_block(BLK_NORMAL, "block_after")
            self._loop_stack.append((None, after, stmt.label))
            out = self._walk_block(stmt.body, cur)
            self._loop_stack.pop()
            if out is not None:
                self._edge(out, after, EDGE_NORMAL)
            return after

        if isinstance(stmt, (ir.IrUnsafe, ir.IrBlock)):
            return self._walk_block(stmt.body, cur)

        # ── straight-line statement (IrLet/IrAssign/IrExprStmt/IrAssert/…) ───
        # An ASSERT may abort on failure, but on the normal path it falls
        # through — so it is straight-line for control flow, like cfg.py.
        self._emit(stmt, cur)
        # Call-site unwind ("the strongest CFG"): a statement whose call/CREATE
        # may PANIC gets an exceptional edge to `_unwind_target()` — the innermost
        # handler if inside a TRY/CONCURRENT, else the method exit (the throw
        # unwinds out of the function, running local destructors) — so the
        # ownership walk can prove references are cleaned up on EVERY failure edge.
        # Split the block so the exceptional edge originates AT the throw point and
        # the normal (call-succeeds) path continues in a fresh block.
        if _stmt_may_throw(stmt):
            self._edge(cur, self._unwind_target(), EDGE_EXCEPTIONAL)
            nxt = self._new_block(BLK_NORMAL, "after_call")
            self._edge(cur, nxt, EDGE_NORMAL)
            return nxt
        return cur

    # -- helpers ---------------------------------------------------------------

    def _jump_target(self, label, which: int):
        """Does:    finds the block a BREAK or CONTINUE actually reaches.
        When:    _walk_stmt, on IrBreak and IrContinue.
        Expects: label: the jump's label, or None. which: `_CONTINUE` or `_BREAK`, indexing the
                 frame tuple.
        Returns: for a label, that slot of the innermost frame with that label; for no label, the
                 slot of the innermost LOOP frame (a labelled block's frame has no continue
                 target and is skipped).
        Mutates: nothing.
        Fails:   returns None when no enclosing frame matches, so no edge is emitted.
        Errors:  never.

        Taking `self._loop_stack[-1]` unconditionally — the INNERMOST loop — would
        edge `BREAK <name>` to the wrong block, and the CFG would assert control
        reaches code it never reaches; every downstream walk (loan_flow,
        ownership_flow) would inherit that on every labelled jump. Constitution
        I.J(e): a labelled jump leaves the NAMED block.

        Unlabelled jumps target the innermost LOOP, which is why a labelled BLOCK
        frame carries `continue_bid = None` — a block has no next iteration, so it
        is skipped when looking for an unlabelled target and is only ever found by
        name. Returning None (no enclosing target) preserves the old behaviour of
        emitting no edge rather than raising: the analyzer already rejects an
        unresolvable label (E4034/E4035), so this is unreachable in valid source.
        """
        for frame in reversed(self._loop_stack):
            if label is None:
                if frame[_CONTINUE] is not None:
                    return frame[which]
            elif frame[2] == label:
                return frame[which]
        return None

    def _cond(self, expr, blk) -> None:
        """Does:    records a branch CONDITION in the block that evaluates it, so its reads happen
                 there.
        When:    _walk_stmt, for IF clauses, a pipe IF's call, a MATCH subject and a DO-WHILE
                 test; _pretest_loop, for a loop's head.
        Expects: expr: the condition expression, or None. blk: the evaluating block's id.
        Returns: nothing.
        Mutates: appends an IrExprStmt wrapping the expression to the block's statements.
        Fails:   does nothing when expr is None.
        Errors:  never.

        Without it only the arms reach the CFG, so every consumer that asks "is `x`
        used here?" (lifetime.uses_of, loan_flow, the shared-ref walk) is blind to
        `IF h->ready()` and to a `CREATE` inside `IF pool->submit(CREATE Job(out))`. Recorded as an
        `IrExprStmt`: it has no effect but its reads.
        """
        if expr is not None:
            self._emit(ir.IrExprStmt(expr=expr, span=getattr(expr, "span", ir.Span())), blk)

    def _pretest_loop(self, body, cur, label=None, cond=None):
        """Does:    builds a pre-test loop: head -> body -> back edge, and head -> after.
        When:    _walk_stmt, for every IrLoop form but DO_WHILE (WHILE/FOR_*/UNTIL/REPEAT/C_STYLE),
                 and for the pipe-WHILE and the N-D walk.
        Expects: body: the loop body. cur: the open block's id. label: the loop's label, or None.
                 cond: the head's condition, or None.
        Returns: the id of the block after the loop.
        Mutates: self.blocks and self.edges; a loop frame is pushed for the body and popped after.
        Fails:   never.
        Errors:  none of its own; an error walking the body propagates.
        """
        head = self._new_block(BLK_NORMAL, "loop_head")
        self._cond(cond, head)
        self._edge(cur, head, EDGE_NORMAL)
        after = self._new_block(BLK_NORMAL, "loop_after")
        loop_body = self._new_block(BLK_NORMAL, "loop_body")
        self._edge(head, loop_body, EDGE_BRANCH)  # enter the loop
        self._edge(head, after, EDGE_BRANCH)  # skip / exhausted
        self._loop_stack.append((head, after, label))
        out = self._walk_block(body, loop_body)
        self._loop_stack.pop()
        self._edge(out, head, EDGE_LOOP_BACK)
        return after

    def _unwind_target(self) -> int:
        """Does:    finds where a PANIC, or any exceptional exit, unwinds to.
        When:    _walk_stmt, for a PANIC and a statement that may throw; _walk_try, for the
                 exception that leaves its finally.
        Expects: nothing.
        Returns: the innermost handler's block when inside a TRY or CONCURRENT, else the exit.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self._handler_stack[-1] if self._handler_stack else self.exit

    def _walk_arms(self, cur, arm_bodies, fallthrough_body, label):
        """Does:    fans out IF/MATCH-style arms: each branches from `cur` and rejoins at one merge
                 block.
        When:    _walk_stmt, for an IrMatch.
        Expects: cur: the branching block's id. arm_bodies: each arm's statements.
                 fallthrough_body: the default arm, or None. label: the prefix for block labels.
        Returns: the join block's id. With no default arm, `cur` edges straight to the join: the
                 condition-false pass-through path.
        Mutates: self.blocks and self.edges.
        Fails:   never.
        Errors:  none of its own; an error walking an arm propagates.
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
        """Does:    builds a TRY: the body, its catch dispatch, and one FINALLY block reached from
                 both the normal and the exceptional path.
        When:    _walk_stmt, for an IrTry.
        Expects: stmt: the IrTry; a `catch_all` (IrMain's) becomes one more catch body. cur:
                 the open block's id.
        Returns: the id of the block after the TRY.
        Mutates: self.blocks and self.edges; the body's handler is pushed while it is walked.
        Fails:   never.
        Errors:  none of its own; an error walking a body propagates.

        The finally body walks once (single-walk, NOT emit's textual duplication). An
        exception that matches no catch reaches finally on an exceptional edge, and one that
        propagated through finally keeps unwinding to the enclosing handler or the exit.
        """
        try_block = self._new_block(BLK_NORMAL, "try_body")
        self._edge(cur, try_block, EDGE_NORMAL)

        # The single finally node — reached from BOTH the normal and the
        # exceptional path (dual predecessors). Always present as a join even
        # when finally_body is empty, so the dual-predecessor shape holds.
        finally_block = self._new_block(BLK_FINALLY, "finally")

        catches = tuple(stmt.catches or ())
        # The entry's catch-all handler (IrMain) is one more handler body.
        if getattr(stmt, "catch_all", None) is not None:
            catches += (ir.IrRecover(error_type=None, bind_name="", body=stmt.catch_all),)
        # Where a PANIC inside the try body lands: catch-dispatch if there are
        # catch clauses, else straight to finally (unwind).
        if catches:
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
            for cc in catches:
                cb = self._new_block(BLK_NORMAL, "catch_body")
                self._edge(catch_entry, cb, EDGE_BRANCH)
                cc_out = self._walk_block(cc.body, cb)
                self._edge(cc_out, finally_block, EDGE_NORMAL)
            # Unmatched exception type → finally then re-raise (unwind).
            self._edge(catch_entry, finally_block, EDGE_EXCEPTIONAL)

        # Finally body walks once (single-walk, NOT emit's textual duplication).
        fin_out = self._walk_block(stmt.finally_body or (), finally_block)
        after = self._new_block(BLK_NORMAL, "try_after")
        self._edge(fin_out, after, EDGE_NORMAL)
        # Exceptional continuation: an exception that propagated through finally
        # keeps unwinding to the enclosing handler / method exit.
        self._edge(fin_out, self._unwind_target(), EDGE_EXCEPTIONAL)
        return after


# ── Public API ───────────────────────────────────────────────────────────────


def build_ir_cfg(body, method_name: str = "<anon>") -> IrCfg:
    """Does:    builds the control-flow graph of one IR method or INIT body.
    When:    build_module_ir_cfgs and DepCfgs.get; also the reference walk (refwalk,
             refwalk_shadow), ref_lifecycle, holder_flow and residence for single bodies.
    Expects: body: a tuple of Ir* statements. method_name: the graph's label.
    Returns: the IrCfg.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error building a node propagates.
    """
    return _IrCfgBuilder(method_name).build(body)


def build_module_ir_cfgs(module: "IrModule") -> dict:
    """Does:    builds an IrCfg for every body in every HOST of an IrModule.
    When:    verify/driver.py run_verify, building the CFG cache; escape_flow, loan_flow,
             ownership_flow and recovery_flow when called without one.
    Expects: module: a built IrModule.
    Returns: `{MethodId: IrCfg}`, keyed exactly as member_keys keys it. Pure structure — no
             diagnostics, no mutation.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error building a CFG propagates.

    KEYED ON `MethodId`, NOT `(class_id, method_name)`. The old key collapsed
    overloads: Envzn overloads by argument TYPE, so two methods sharing a name
    wrote to one slot and the second SILENTLY OVERWROTE the first. Measured on
    the shipped kernel: 1,059 bodies, 1,032 distinct keys — 27 CFGs lost across
    22 colliding names, with `DynamicString.find` keeping one of four. A body the
    walk never sees is a body whose escapes and moves are never checked, which is
    the opposite of what this map is for.

    EVERY HOST, not just classes: walking `module.classes` alone would skip 17
    namespaces and 10 conversions in the kernel. `IrConversions` carries an `id`, so
    conversions are keyed like any other host.

    INIT and CLEANUP get synthetic names. Neither is a `methods` entry, and a
    CLEANUP body is a bare statement tuple — the same shape that made the site
    stamper miss 25 of them.
    """
    return {
        key: build_ir_cfg(body, method_name=name) for key, name, body, _decl in member_keys(module)
    }


def member_keys(module):
    """Does:    enumerates every body of a module, keyed exactly as the CFG cache is.
    When:    build_module_ir_cfgs and owned_params_by_key; loan_flow.diagnose_module_full.
    Expects: module: an IrModule.
    Returns: a generator of `(key, method_name, body, declaration)` over every class,
             namespace, interface, struct and conversions host: the INIT (`INIT`), each
             extra INIT (`INIT#n`), each method and operator with a body, a CLEANUP
             (`~CLEANUP`, declaration None), then the program entry (`~MAIN`) and a raw
             thread entry (`~THREAD_ENTRY`) when present.
    Mutates: nothing.
    Fails:   never; a host with no id and a member with no body are left out.
    Errors:  none of its own; an error from method_id_of propagates.

    ONE enumeration, so the CFG cache and any table keyed alongside it
    (`owned_params_by_key`) cannot disagree about a key.
    """
    from compiler.evir.facts import MethodId, method_id_of

    for host_field in ("classes", "namespaces", "interfaces", "structs", "conversions"):
        for h in getattr(module, host_field, None) or ():
            hid = getattr(h, "id", None)
            if hid is None:
                continue
            init = getattr(h, "init", None)
            if init is not None:
                # An INIT has no `name`; the synthetic one plus its PARAMS is what
                # keeps four `DataValue.INIT/1` overloads apart.
                yield (
                    MethodId(
                        owner=hid,
                        name="INIT",
                        params_declared=True,
                        params=method_id_of(hid, init).params,
                        returns=(),
                    ),
                    "INIT",
                    init.body,
                    init,
                )
            for i, ii in enumerate(getattr(h, "extra_inits", None) or ()):
                yield (
                    MethodId(
                        owner=hid,
                        name=f"INIT#{i + 1}",
                        params_declared=True,
                        params=method_id_of(hid, ii).params,
                        returns=(),
                    ),
                    f"INIT#{i + 1}",
                    ii.body,
                    ii,
                )
            # `operators` carries a conversions host's bodies; `methods` the rest.
            for m in tuple(getattr(h, "methods", None) or ()) + tuple(
                getattr(h, "operators", None) or ()
            ):
                # GUARD ON THE BODY, not on the host kind. An INTERFACE's members
                # are `IrMethodSig` — a signature with no body — so there is
                # nothing to build a CFG from. Testing for the body rather than
                # excluding interfaces by name keeps this right for any host that
                # mixes declared and defined members.
                body = getattr(m, "body", None)
                if body is None:
                    continue
                yield method_id_of(hid, m), getattr(m, "name", "?"), body, m
            cleanup = getattr(h, "cleanup", None)
            if cleanup:
                yield (
                    MethodId(
                        owner=hid, name="~CLEANUP", params=(), returns=(), params_declared=True
                    ),
                    "~CLEANUP",
                    cleanup,
                    None,
                )
    # The program entry (IrMain) is a frame like any other: its `argv` and entry
    # object are owned, moved and dropped in its body.
    main = getattr(module, "main", None)
    if main is not None:
        from compiler.common.resolved_type import INT32

        yield (
            MethodId(
                owner=main.entry, name="~MAIN", params=(), returns=(INT32,), params_declared=True
            ),
            "~MAIN",
            main.body,
            main,
        )
    # A raw thread's C entry is a frame too: it owns nothing but runs the
    # thread's root inside IrMain's handlers.
    thread_entry = getattr(module, "thread_entry", None)
    if thread_entry is not None:
        from compiler.common.type_universe import TypeId as _TypeId

        yield (
            MethodId(
                owner=_TypeId("ThreadEntry", None, "ENVZN"),
                name="~THREAD_ENTRY",
                params=(),
                returns=(),
                params_declared=True,
            ),
            "~THREAD_ENTRY",
            thread_entry.body,
            thread_entry,
        )


def owned_params_by_key(module) -> dict:
    """Does:    lists, for each body, the parameters that OWN their argument (plain
             non-blittable).
    When:    escape_flow and ref_lifecycle.walk.
    Expects: module: an IrModule.
    Returns: `{key: frozenset(names)}`, keyed as member_keys keys it; a parameter counts when
             it is flagged `owns` and has no reference shape. Empty sets where none own.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from member_keys propagates.

    An owned parameter is a LOCAL of the callee: it is dropped when the body returns, so a
    reference into it dangles like one into any method-local.
    """
    from compiler.common.resolved_type import RefShape

    return {
        key: frozenset(
            p.name
            for p in (getattr(decl, "params", ()) or ())
            if getattr(p, "owns", False) and getattr(p, "ref_shape", RefShape.NONE) is RefShape.NONE
        )
        for key, _n, _b, decl in member_keys(module)
    }


class DepCfgs:
    """Lazy `{MethodId: IrCfg}` over DEPENDENCY bodies, backed by the 3B overlay.

    THE FREEZE GATE, OPENED. `run_verify` builds its cache with
    `build_module_ir_cfgs(evir.root)` — root only — and `verify/driver.py` states the
    limit in prose: "the whole-program tier over `evir.deps` is freeze-gated on the
    .evir sidecar". This is the substrate that lifts it.

    WHY NOT JUST `build_module_ir_cfgs(dep)`. The modules in `evir.deps` are lowered
    from `.headers`, and `.headers` is a declaration surface carrying **0 bodies** —
    measured, not assumed. Running the module builder over them yields an empty map.
    The bodies are in the sidecar, reachable through `EvIR.dep_body`.

    LAZY, FOR THE SAME REASON 3B WAS. A build sees 1,125 dep methods and the kernel
    sidecar alone holds 893 bodies; building every CFG up front would reintroduce
    precisely the eager cost the overlay exists to avoid (222 ms to open all 13
    staged sidecars against 4,611 ms to decode them, on every module build, in a
    separate `evc` process). A walk follows calls into a handful of dep methods, so a
    dep CFG is built WHEN FOLLOWED and never before.

    A MISS IS `None`, NOT AN EXCEPTION — the distinction `SidecarIndex.body` already
    draws. "Not in this module" is a lookup that moves on; a corrupt artifact is a
    refusal. Collapsing them would make every ordinary miss look like a reason to
    stop the build, which is the opposite of what the standing ruling asks for.
    """

    __slots__ = ("_evir", "_cache")

    def __init__(self, evir) -> None:
        """Does:    makes an empty, lazy CFG map over the dependencies of one EvIR.
        When:    whole_program, building the CallGraph's `dep_cfgs`.
        Expects: evir: the EvIR whose `dep_body` reads the overlay, or None.
        Returns: nothing.
        Mutates: self: `_evir` and an empty `_cache`. Nothing is decoded here: a constructor
                 that pre-filled its cache would be the eager decode wearing a different name.
        Fails:   never.
        Errors:  never.
        """
        # Nothing is touched here. A constructor that pre-filled its cache would be
        # the eager decode wearing a different name, and the test says so.
        self._evir = evir
        self._cache: dict = {}

    def get(self, mid) -> "IrCfg | None":
        """Does:    hands back the CFG of one dependency method, built on first ask and memoized.
        When:    CallGraph.cfg, when a call edge reaches a method outside the root module.
        Expects: mid: the dependency method's MethodId.
        Returns: the IrCfg, from the cache after the first build.
        Mutates: self._cache, on a first successful build.
        Fails:   returns None, and caches nothing, when there is no EvIR, the overlay has no body
                 for mid, or the body is empty (an interface signature): a miss, not an error.
        Errors:  none of its own; EvirFormatError from evir.dep_body's sidecar decode propagates.
        """
        hit = self._cache.get(mid)
        if hit is not None:
            return hit
        evir = self._evir
        body_node = evir.dep_body(mid) if evir is not None else None
        if body_node is None:
            return None
        body = getattr(body_node, "body", None)
        if not body:
            # A declared method with no statements — an interface signature, or a
            # body the producer legitimately emitted empty. Not an error, and not
            # a CFG: there is no control flow to describe.
            return None
        # `or "<dep>"` twice over, deliberately: `getattr(..., "name", "<dep>")`
        # still yields None when the attribute EXISTS and is None, which both of
        # these can be. The CFG label is diagnostic text, never identity.
        name = getattr(mid, "name", None) or getattr(body_node, "name", None) or "<dep>"
        cfg = build_ir_cfg(body, name)
        self._cache[mid] = cfg
        return cfg

    def built_count(self) -> int:
        """Does:    counts the dependency CFGs built so far: the laziness assertion.
        When:    no caller in the compiler or its tests; meant for checking that DepCfgs is lazy.
        Expects: nothing.
        Returns: the number of cached CFGs.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return len(self._cache)
