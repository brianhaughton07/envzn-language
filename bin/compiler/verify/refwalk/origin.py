# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/refwalk/origin.py — step 3a: what does this reference borrow?
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.refwalk.origin
#
# ROOTING, MEASURED BEFORE IT WAS WRITTEN. Over the 325 `=@` bindings in the staged
# modules the origins are: SELF-INDEX 44% · PARAM 17% · CALL-RESULT 11% ·
# SELF-FIELD 9% · LOCAL-CHAIN 7% · IrPipeRead 7% · LOCAL-INDEX 2% · UNKNOWN 0%.
#
# The census is why `IrPipeRead` is handled at all — 24 sites read a pipe-XOR success
# slot with `$=`, and the first draft of this design had no case for it. It would have
# rooted to UNKNOWN, which is a REFUSAL, and 7% of every module's references would
# have failed to compile for want of a case nobody wrote.
#
# THE FOUR ANSWERS. `SELF` and `LOCAL` name storage in THIS frame and are decidable
# here. `PARAM` names storage in the CALLER's frame — an OBLIGATION, not a verdict.
# `CALL` stops rooting and hands over to the callee's summary. `UNKNOWN` is none of
# those and is a refusal: it must never default to SELF, because a shape the walk
# cannot read is exactly what a silent pass would hide.
# ─────────────────────────────────────────────────────────────────────────────
"""Root a reference expression to the storage whose lifetime governs it."""

from __future__ import annotations

from dataclasses import dataclass

from ...evir import nodes as ir
from ..escape_flow import _peel


@dataclass(frozen=True)
class Origin:
    """Where a borrow comes from.

    `kind` ∈ {SELF, PARAM, LOCAL, CALL, UNKNOWN} as rooted here, plus the kinds a
    callee summary carries: NONE (borrows nothing that can die — an owned return, a
    CONSTANT, an IDENTITY static), DANGLING (already decided; the finding propagates),
    TYPE_PARAM (a type-parameter receiver: nothing to follow yet) and RECV_OR_ARGS
    (the callee could not be named; the worst root among receiver and arguments).
    `name` is the local or parameter name; `index` the parameter position (what a
    caller has to discharge against); `call` the node rooting stopped at, for step 3b
    to resolve.
    """

    kind: str
    name: "str | None" = None
    index: "int | None" = None
    call: object = None
    # WHY an UNKNOWN is unknown, when the cause is a CALLEE. The firing
    # step has to choose between two refusal codes: E3045 when the verdict
    # rests on a callee whose body or summary could not be read, E3046 when the walk
    # could not name the owner in THIS frame. Reading that back out of a message
    # string would be a guess, so the fact rides on the origin
    # from the one place that knows it — `resolve_call`. `None` everywhere else.
    cause: "str | None" = None


_UNKNOWN = Origin("UNKNOWN")
_SELF = Origin("SELF")


def pipe_producers(body) -> dict:
    """Does:    maps each pipe-XOR temp in a body to the call that produced it.
    When:    refwalk.method_summaries and refwalk.walk, building each body's entry; loan_flow's
             _method_writes and diagnose_module_full, for the same lookup.
    Expects: body: a method's IR statements, or None.
    Returns: `{temp_name: producing IrCall}` from every IrPipeIf and IrPipeWhile, the first
             producer kept when a name repeats. Empty for an empty body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `$RETURNED` / `$=` reads a temp that NOTHING BINDS: `__pipe_24` appears exactly
    twice in a method — on the `IrPipeRead` that reads it, and on the `IrPipeIf` that
    produced it. Resolving it through statements therefore returns UNKNOWN, which is a
    REFUSAL, and that accounted for all 33 remaining undecided sites in the corpus —
    `Deque.peekFront`, `Queue.peek`, `Set.unionWith`, `SortedList.insert`, every
    `=@ $RETURNED` in the kernel.

    `IrPipeIf.call` and `IrPipeWhile.call` carry the producer, so the map is exact
    rather than inferred. Both forms are collected; a loop's `$RETURNED` is the same
    question as a branch's.
    """
    from compiler.evir.ir_walker import iter_nodes

    out: dict = {}
    for s in body or ():
        for nd in iter_nodes(s):
            if isinstance(nd, (ir.IrPipeIf, ir.IrPipeWhile)):
                nm = getattr(nd, "temp_name", None)
                call = getattr(nd, "call", None)
                if nm and call is not None:
                    out.setdefault(nm, call)
    return out


def root_origin(expr, param_names=(), pipes=None) -> Origin:
    """Does:    follows an expression to the storage it borrows from.
    When:    root_through_locals, for each expression it roots; callresolve.resolve_call, for
             a receiver or an argument; the refwalk origin tests.
    Expects: expr: an IR expression, or None. param_names: the method's parameter names, in
             order. pipes: the body's pipe_producers map, or None.
    Returns: an Origin. SELF for `self` or a self field; NONE for a CONSTANT or an IDENTITY
             static; PARAM with its index for a parameter; LOCAL with its name for any other
             variable or an unmapped pipe temp; LOCAL with no name for a CREATE temporary;
             CALL carrying the call. A field read, index, array cell, address-of or array
             view roots through to the container it reads.
    Mutates: nothing.
    Fails:   returns UNKNOWN for None, an unhandled node, a pipe read with no temp name, or a
             chain deeper than 64 steps: unreadable, never a guessed verdict.
    Errors:  never.
    """
    seen = 0
    cur = expr
    while True:
        seen += 1
        if cur is None or seen > 64:
            # A chain deeper than any real expression — treat as unreadable rather
            # than loop. THE RULING calls a walk that cannot finish a refusal, so
            # this must not quietly return a verdict.
            return _UNKNOWN
        cur = _peel(cur)

        if isinstance(cur, ir.IrSelf):
            return _SELF
        if isinstance(cur, ir.IrVarRef):
            if cur.binding == ir.Binding.SELF_FIELD:
                return _SELF
            if cur.binding == ir.Binding.CONSTANT:
                # A CONSTANT (a class or namespace table) is static data alive for the
                # whole program, as an IDENTITY static is: a borrow of it, or of one of
                # its cells (`FOR w IN WORDS`, `=@ WORDS[i]`), borrows nothing that can die.
                return Origin("NONE")
            if cur.name in param_names:
                return Origin("PARAM", cur.name, list(param_names).index(cur.name))
            return Origin("LOCAL", cur.name)

        # `.a.b` and `arr[i]` borrow from the ROOT of the chain, not the leaf: an
        # element's lifetime is its container's.
        if isinstance(cur, ir.IrFieldRead):
            cur = cur.obj
            continue
        # `m[i, j]` — the N-D subscript is its OWN node, not an `IrIndex`, and
        # it roots the same way: a cell lives exactly as long as its array. Without
        # this arm `diagnostics/core GridOps.readStrings` (`REFERENCE String a =@
        # m[0, 0]`) roots to UNKNOWN and refuses a module that borrows from a
        # parameter.
        if isinstance(cur, (ir.IrIndex, ir.IrMultiIndex, ir.IrProvenReadAt, ir.IrProvenWriteAt)):
            cur = cur.obj
            continue
        # A native array's slot (`_ev_getArrAt(store, i)`) roots in its store, as
        # `arr[i]` roots in `arr`.
        if (store := ir.cell_store(cur)) is not None:
            cur = store
            continue
        if isinstance(cur, ir.IrAddressOf):
            cur = getattr(cur, "value", None) or getattr(cur, "operand", None)
            continue
        # A view of a fixed array roots in the array whose cells it views.
        if isinstance(cur, ir.IrArrayView):
            cur = cur.cells
            continue

        # `$=` — a pipe-XOR success slot. The node does NOT carry the producing
        # call; it carries `temp_name`, the local the pipe result was bound to. So
        # this roots to that LOCAL, and the local's own definition is resolved by
        # the caller the same way any other local is. (The first draft assumed a
        # `source` field and would have rooted 7% of all bindings to UNKNOWN —
        # a refusal — for want of reading the node's real shape.)
        if isinstance(cur, ir.IrPipeRead):
            nm = getattr(cur, "temp_name", None)
            if not nm:
                return _UNKNOWN
            # The producing call, when the body's map was supplied. Without it the
            # temp looks like a local nothing binds, and rooting ends in UNKNOWN.
            prod = (pipes or {}).get(nm)
            if prod is not None:
                cur = prod
                continue
            return Origin("LOCAL", nm)

        if isinstance(cur, ir.IrCall):
            return Origin("CALL", call=cur)
        if isinstance(cur, ir.IrStaticValue) and isinstance(cur.value, ir.IrStringLit):
            # A String literal lent to a borrow is STORED as a static (#706), but the
            # language has not promised it lives for the program: it is judged as the
            # literal it was (literal-string-borrow-static-design.md §5, Option A).
            cur = cur.value
            continue
        if isinstance(cur, ir.IrStaticValue):
            # An IDENTITY static: one instance built once and
            # alive for the whole program. A borrow of it borrows nothing that can die.
            return Origin("NONE")
        if isinstance(cur, (ir.IrCreate, ir.IrIdentityThroughLens)):
            # A temporary with no name and no scope — EP6. Not UNKNOWN: we know
            # exactly what it is, and that it dies at the end of the statement.
            return Origin("LOCAL", None)
        return _UNKNOWN


#: Worst-first, shared with `callresolve`. A slot written on several paths
#: is as dangerous as its worst path.
#: `CALL` sits high because it is UNRESOLVED-HERE, not safe: rooting stopped at a
#: call whose callee still has to be asked. Omitting it from this list silently
#: demoted a successfully-rooted CALL to UNKNOWN — a refusal — which is what kept 12
#: sites undecided after their producers were already being found.
_SEVERITY = ("LOCAL", "CALL", "UNKNOWN", "PARAM", "SELF", "NONE")


def root_through_locals(expr, param_names, lets, writes, seen, pipes=None) -> Origin:
    """Does:    roots an expression and keeps going through any local it lands on: an `=@` alias
             to what it aliases, an undeclared local to what is written to it.
    When:    refwalk._origin_for, rooting a site; callresolve.return_borrow, rooting each
             RETURN value; itself, recursively.
    Expects: expr: an IR expression. param_names: the parameter names. lets: `{name: IrLet}`
             for the body. writes: `{name: [assigned values]}` for bare locals. seen: the
             frozenset of local names already followed. pipes: the pipe_producers map, or
             None.
    Returns: the Origin root_origin gives when it is not a named local, or the local was
             already followed; the local's own LOCAL Origin when it is an owned local; for a
             local with only writes, the worst Origin over all of them, in `_SEVERITY` order.
    Mutates: nothing.
    Fails:   returns UNKNOWN for a local with no declaration and no write.
    Errors:  never.

    A `REFERENCE T c =@ <src>` local is an ALIAS, not storage — stopping at "c is a
    local" is how `Data::DataFrame.column` was called a dangling return when it
    borrows a self field. Six DataFrame methods have that shape, and under THE RULING
    a false positive there rejects a working build.

    A local with no declaration is the SYNTHESIZED RETURN SLOT (`Array.subscript`);
    it is decided by what is WRITTEN to it, worst path first.
    """
    o = root_origin(expr, param_names, pipes)
    if o.kind != "LOCAL" or o.name is None or o.name in seen:
        return o
    nxt = seen | {o.name}

    let = lets.get(o.name)
    if let is not None:
        if let.kind == ir.AssignKind.REFBIND and getattr(let, "init", None) is not None:
            return root_through_locals(let.init, param_names, lets, writes, nxt, pipes)
        return o  # an owned local — it IS this frame's storage

    vals = writes.get(o.name) or ()
    if not vals:
        return Origin("UNKNOWN")  # no declaration and no write: unreadable
    outs = [root_through_locals(v, param_names, lets, writes, nxt, pipes) for v in vals]
    for k in _SEVERITY:
        for x in outs:
            if x.kind == k:
                return x
    return Origin("UNKNOWN")
