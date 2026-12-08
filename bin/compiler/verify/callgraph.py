# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/callgraph.py — the call graph the whole-program walk descends.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.callgraph
#
# WHY IT EXISTS. A walk that follows a call INTO its callee's body needs three
# things the per-method passes cannot give it: the edges, an order that visits a
# callee before its caller, and a way to survive recursion. Without the last one a
# bottom-up walk does not terminate; without the second it re-derives the same
# callee once per caller.
#
# SCC-CONDENSED, because recursion is not an error. `DynamicString.append` calling
# itself, or two methods calling each other, is ordinary Envzn. Tarjan collapses
# each cycle into one group, and the groups form a DAG that CAN be ordered. A walk
# treats a group as a unit and reaches a fixpoint within it.
#
# ITERATIVE, NOT RECURSIVE. The kernel has 1,053 method bodies and chains deep
# enough that a recursive Tarjan risks the interpreter's stack — an implementation
# detail that would surface as a crash on someone's large module, not on ours.
#
# LAZY ABOUT DEP BODIES. `cfgs` is the root module's map, built eagerly because
# verify already has it. `dep_cfgs` is the Phase-3B `DepCfgs`, which builds a
# dependency CFG only when an edge actually reaches it — the kernel offers 1,053 and
# a real walk follows a handful.
# ─────────────────────────────────────────────────────────────────────────────
"""Call graph over root + dependency method bodies, SCC-condensed."""

from __future__ import annotations

from .ir_cfg import build_ir_cfg  # noqa: F401  (re-export use)
from compiler.evir.ir_walker import iter_nodes
from ..evir import nodes as ir


class CallGraph:
    """`{MethodId: IrCfg}` plus the edges between them.

    `callees(m)` is memoized; `callers(m)` is its inverse ("who calls this?"),
    built once on first use; `postorder()` yields SCC groups bottom-up, so every
    group appears before any group that calls into it.
    """

    __slots__ = ("_cfgs", "_dep", "_callees", "_callers", "_order")

    def __init__(self, cfgs: dict, dep_cfgs=None) -> None:
        """Does:    holds the root module's CFG map and the dependency source, with empty memos.
        When:    whole_program.build, once per verify run; tests/test_callgraph.py,
                 test_escape_summary.py, test_refwalk_report.py and tests/refwalk_census.py.
        Expects: cfgs: the root module's `{MethodId: IrCfg}`, built eagerly by run_verify.
                 dep_cfgs: a DepCfgs that builds a dependency's CFG on demand, or None for a
                 root-only graph.
        Returns: nothing.
        Mutates: self: sets the five slots; the edge, inverse and order memos start empty.
        Fails:   never.
        Errors:  never.
        """
        self._cfgs = cfgs
        self._dep = dep_cfgs
        self._callees: dict = {}
        self._callers: dict | None = None
        self._order: list | None = None

    # ── structure ───────────────────────────────────────────────────────────
    def nodes(self) -> tuple:
        """Does:    lists the root module's methods, the graph's starting nodes.
        When:    postorder, to seed the Tarjan walk; tests/test_callgraph.py and
                 test_whole_program_wiring.py.
        Expects: nothing.
        Returns: a tuple of the MethodIds in the root CFG map, in its insertion order. A
                 dependency method is never a node of its own; it is reached only as a callee.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return tuple(self._cfgs)

    def cfg(self, mid):
        """Does:    finds the body for a method: this module's, else a dependency's.
        When:    callees, for the caller's body and to test each callee; escape_summary.
                 compute_summaries, for each method of a group.
        Expects: mid: a MethodId.
        Returns: the method's IrCfg, from the root map first and then from DepCfgs; None when
                 neither has a body (FOREIGN, a primitive receiver, no dependency source).
        Mutates: nothing here; DepCfgs builds and caches a dependency CFG the first time it is
                 asked for one.
        Fails:   returns None for a method with no body.
        Errors:  none of its own; an error from DepCfgs.get propagates.
        """
        hit = self._cfgs.get(mid)
        if hit is not None:
            return hit
        return self._dep.get(mid) if self._dep is not None else None

    def callees(self, mid) -> tuple:
        """Does:    lists every callee of a method that has a body to descend into.
        When:    callers and postorder, to walk the edges; tests/test_callgraph.py.
        Expects: mid: a MethodId, root or dependency.
        Returns: a tuple of callee MethodIds in first-call order, each once; () when the method
                 has no body or calls nothing with a body.
        Mutates: self._callees: memoizes the answer for `mid`. A dependency body reached here
                 may be built by DepCfgs.
        Fails:   a callee with no body (FOREIGN, a primitive receiver, a type-param receiver
                 awaiting monomorphization) is left out: it is not an edge and not an error.
        Errors:  none of its own; an error from cfg propagates.

        There is nothing to descend into for a bodiless callee. P0.8 measured 188 such sites as
        unresolvable BY DESIGN, and this plan rules they must never trigger a refusal.
        """
        hit = self._callees.get(mid)
        if hit is not None:
            return hit
        cfg = self.cfg(mid)
        out: list = []
        seen: set = set()
        if cfg is not None:
            for block in cfg.blocks.values():
                for stmt in block.stmts:
                    for nd in iter_nodes(stmt):
                        if not isinstance(nd, ir.IrCall):
                            continue
                        c = getattr(nd, "callee", None)
                        if c is None or c in seen:
                            continue
                        if self.cfg(c) is not None:
                            seen.add(c)
                            out.append(c)
        res = tuple(out)
        self._callees[mid] = res
        return res

    def callers(self, mid) -> tuple:
        """Does:    lists every method of this module whose body calls the given method.
        When:    tests/test_callgraph.py; no caller in the compiler.
        Expects: mid: a MethodId.
        Returns: a tuple of root-module callers, in `nodes()` order; () when nothing in this
                 module calls it.
        Mutates: self._callers: built once, on first use, by inverting callees over every node;
                 self._callees fills as a side effect.
        Fails:   callers in a dependency are not enumerated: a dependency is compiled without
                 knowing this module exists.
        Errors:  none of its own; an error from callees propagates.

        The same edges as `callees`, read the other way, so the answer is exactly the calls the
        analyzer resolved (a call's callee is its recorded decision).
        """
        if self._callers is None:
            inverse: dict = {}
            for caller in self._cfgs:
                for callee in self.callees(caller):
                    inverse.setdefault(callee, []).append(caller)
            self._callers = {k: tuple(v) for k, v in inverse.items()}
        return self._callers.get(mid, ())

    # ── ordering ────────────────────────────────────────────────────────────
    def postorder(self) -> list:
        """Does:    groups the methods into strongly connected components, callees before
                 callers, with an iterative Tarjan walk.
        When:    escape_summary.compute_summaries, to summarise bottom-up; refwalk/worklist, to
                 rank methods by call-graph position.
        Expects: nothing.
        Returns: a list of tuples, one per SCC group, every group before any group that calls
                 into it. Dependency methods reached through an edge appear in it too.
        Mutates: self._order: memoizes the list; self._callees fills as edges are read.
        Fails:   never.
        Errors:  none of its own; an error from callees propagates.

        Tarjan emits each SCC only once every member's descendants are finished, which is
        already the bottom-up order a summary walk wants — no reversal.
        """
        if self._order is not None:
            return self._order
        index: dict = {}
        low: dict = {}
        on_stack: set = set()
        stack: list = []
        groups: list = []
        counter = 0

        for start in self.nodes():
            if start in index:
                continue
            # (node, iterator over its callees) — the explicit frame stack that
            # replaces recursion.
            work = [(start, iter(self.callees(start)))]
            index[start] = low[start] = counter
            counter += 1
            stack.append(start)
            on_stack.add(start)
            while work:
                node, it = work[-1]
                advanced = False
                for nxt in it:
                    if nxt not in index:
                        index[nxt] = low[nxt] = counter
                        counter += 1
                        stack.append(nxt)
                        on_stack.add(nxt)
                        work.append((nxt, iter(self.callees(nxt))))
                        advanced = True
                        break
                    if nxt in on_stack:
                        low[node] = min(low[node], index[nxt])
                if advanced:
                    continue
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[node])
                if low[node] == index[node]:
                    grp = []
                    while True:
                        w = stack.pop()
                        on_stack.discard(w)
                        grp.append(w)
                        if w == node:
                            break
                    groups.append(tuple(grp))
        self._order = groups
        return groups
