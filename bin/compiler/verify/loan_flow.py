# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/loan_flow.py — OFA Layer 2: the borrow/loan analysis.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Tracks live borrows (`=@`) and their SOURCE provenance over the IR, and fires
#   the shared-XOR-mutable rule (E6048: no mutation of a source through another
#   path while it is borrowed). This is the IR-CFG reformulation the AST borrow-
#   prover (analyze/reference_checker.py) says it wants — "reformulated as CFG
#   dataflow" on verify/ir_cfg.
#
#   ADDITIVE, no double-fire: reference_checker's Rule 3 keys only a BARE-LOCAL
#   mutation LHS (`n = 5`) and MODIFY-method calls. This pass fires ONLY on the
#   two LHS shapes it misses — a SELF-FIELD assignment (`.f = x`) and an INDEXED
#   assignment (`coll[#n] = x`) — the `GAP_self_field_assign` / `GAP_index_assign`
#   recall gaps in tests/test_safety_gates.py. Disjoint LHS ⇒ the two provers
#   never fire on the same site.
#
#   CROSS-BLOCK (Part 4): a release-aware loan dataflow on the shared driver
#   (verify/dataflow.py, run_forward, union merge). A borrow is live from its `=@`
#   until its `IrDrop` scope-exit marker (build_ir's Part-1 pass); a self-field /
#   indexed mutation of a source with a live loan fires E6048 even when the borrow
#   was `=@`'d in an earlier block. Envzn's borrow is lexical-scope (a REFERENCE
#   holds its borrow for its whole scope, not NLL — the gate cases fire even when
#   the borrow is never read); releasing at the `IrDrop` is what makes it precise
#   — a borrow in an inner scope is released at that scope's exit, so a mutation
#   after it does NOT fire (kills the `IF { REFERENCE r =@ .x } .x = 9` false
#   positive). Proven false-positive-free across the whole corpus (golden clean).
#
#   Design: docs/specifications-drafted/whole-program-memory-safety-design.md.
# ─────────────────────────────────────────────────────────────────────────────
"""OFA Layer 2 — borrow/loan analysis + shared-XOR-mutable gap-closer (E6048)."""

from __future__ import annotations

from dataclasses import dataclass, field

from compiler.common.dataclass_fields import fields_of, is_dataclass
from compiler.evir.ir_walker import child_field_names
from typing import TYPE_CHECKING

from compiler.common import mutation as _mutation
from ..evir import nodes as ir
from .dataflow import run_forward
from .ir_cfg import IrCfg, build_module_ir_cfgs
from compiler.evir.shape_peel import peel as _peel  # see through #48 shape transitions

if TYPE_CHECKING:
    from ..evir.module import IrModule


# ── source identity (IR analog of reference_checker._source_key:901) ─────────
def _source_key(expr) -> str | None:
    """Does:    builds the string key of the source storage location an expression names.
    When:    _loan_source_key (its fallback) and _gap_mutation_key; tests/test_loan_flow.py.
    Expects: expr: an IR expression; a guard, a proven cell and a #48 shape transition are seen
             through.
    Returns: `var:<n>`, `self`, `self.<f>` for a bare self-field reference, `<base>.<f>` for a
             field, `<base>[#<n>]` for a constant index. The SAME key strings as the AST prover
             (reference_checker._source_key), so the loan model matches.
    Mutates: nothing.
    Fails:   returns None when the shape is not statically pinned: a dynamic index (the deliberate
             C4 residual) or any other expression.
    Errors:  never.
    """
    expr = ir.as_index(expr)  # #19: a guard or a proven cell is the subscript's place
    expr = _peel(expr)  # see through #48 reference-source / shape transitions
    if isinstance(expr, ir.IrVarRef):
        if expr.binding == ir.Binding.SELF_FIELD:
            return f"self.{expr.name}"  # a bare self-field ref (`other`)
        return f"var:{expr.name}"
    if isinstance(expr, ir.IrSelf):
        return "self"
    if isinstance(expr, ir.IrFieldRead):
        base = _source_key(expr.obj)
        return None if base is None else f"{base}.{expr.field}"
    if isinstance(expr, ir.IrIndex):
        if not isinstance(expr.index, ir.IR_INTEGER_LITERALS):
            return None  # dynamic index — untracked (C4)
        base = _source_key(expr.obj)
        return None if base is None else f"{base}[#{expr.index.value}]"
    return None


def _loan_source_key(expr) -> str | None:
    """Does:    builds the source key for a BORROW (`=@ src`): `_source_key`'s, except a DYNAMIC
             index is tracked as a cell-of-unknown-slot (`<base>[#*]`) instead of vanishing to
             None.
    When:    _borrow_binding, _retained_mutation_key and _borrow_places; verify/retention_flow.py
             reuses it verbatim.
    Expects: expr: an IR expression; a guard, a proven cell and a #48 shape transition are seen
             through.
    Returns: a key: a native array cell of a store is `<store>[#*]`; an index is `[#<n>]` when
             constant and `[#*]` when not; an N-D cell `a[i, j]` is `[#i,#j]` when every coordinate
             is constant, else `[#*]`; anything else is _source_key's answer.
    Mutates: nothing.
    Fails:   returns None when the base cannot be keyed.
    Errors:  never.

    Why the split. `_source_key` deliberately drops a dynamic index so that an indexed MUTATION
    (`.data[i] = v`) keys to None and cannot fire; that keeps the kernel's element-swap idioms clean
    and is load-bearing (the C4 note). But dropping it on the BORROW side is what lets a reference
    into a cell escape the model entirely: `REFERENCE T r =@ arr[i]` recorded NO loan at all, so the
    later `arr := other`, which REALLOCATES the buffer `r` points into, had nothing to invalidate,
    and the use-after-free compiled clean.

    The N-D cell (#31) had no branch here, so an N-D cell borrow was invisible to the loan model,
    the whole reason the object-N-D borrow rule (I.J.i(q)) went unenforced.

    A borrow is tracked; whether a given mutation *matches* it is decided by `_invalidates`, which
    is where the conservatism lives.
    """
    expr = ir.as_index(expr)  # #19: a guard or a proven cell is the subscript's place
    expr = _peel(expr)  # a borrow bound through a #48 transition keys to its source
    if (store := ir.cell_store(expr)) is not None:
        base = _loan_source_key(store)
        return None if base is None else f"{base}[#*]"  # a cell of the store, as `arr[i]`
    if isinstance(expr, ir.IrIndex):
        base = _loan_source_key(expr.obj)
        if base is None:
            return None
        if isinstance(expr.index, ir.IR_INTEGER_LITERALS):
            return f"{base}[#{expr.index.value}]"
        return f"{base}[#*]"  # dynamic slot — still a cell of base
    if isinstance(expr, ir.IrMultiIndex):
        # #31 N-D cell `a[i, j]`. This node had NO branch here, so an N-D cell
        # borrow was invisible to the loan model — the whole reason the object-N-D
        # borrow rule (I.J.i(q)) went unenforced.
        base = _loan_source_key(expr.obj)
        if base is None:
            return None
        lits = [ix for ix in expr.indices if isinstance(ix, ir.IR_INTEGER_LITERALS)]
        if len(lits) == len(expr.indices):
            coords = ",".join(f"#{ix.value}" for ix in lits)
            return f"{base}[{coords}]"
        return f"{base}[#*]"
    return _source_key(expr)


# Mutation KINDS. A cell write does not move the buffer; an assignment to the
# owner as a whole does (it reallocates or steals it), which invalidates every
# reference pointing INTO that buffer.
_MUT_CELL = "cell"  # `arr[i] = v` / `.f = v` — the exact location only
_MUT_OWNER = "owner"  # `arr := other`   — the owner's whole storage


def _gap_mutation_key(stmt):
    """Does:    classifies the storage a statement mutates, and how, for the E6048 gap-closer.
    When:    find_loan_violations_full, on every statement; _retained_mutation_key, as its base.
    Expects: stmt: one CFG statement.
    Returns: (key, "cell") for a self-field assignment (`self.<name>.<chain>`) and for an indexed
             assignment whose target keys; (`var:<name>`, "owner") for a bare-local assignment (`arr
             := other` / `arr = other`); None otherwise. A `=@` rebind is a borrow, not a mutation,
             and is excluded.
    Mutates: nothing.
    Fails:   returns None for every other statement, including a `buffer->resize(n, live)` call: the
             code reads the statement's expression for that case but keys nothing.
    Errors:  never.

    A self-field assignment and an indexed assignment are both CELL mutations: they overwrite one
    location and the storage stays put. A bare-local assignment is an OWNER mutation. It was
    previously dropped as "reference_checker owns those, so this stays additive", but
    reference_checker's Rule 3 only fires when the loan key is EXACTLY `var:arr`, and a cell
    borrow's key is `var:arr[#0]`, so the two never met and the case fell through both. That is the
    hole: assigning the array reallocates the buffer, and any live reference into a CELL of it
    dangles (I.J.i(q); ASan-confirmed). The disjointness is preserved deliberately: `_invalidates`
    fires an owner mutation only against a loan on a CELL of that owner, never against a loan on the
    owner itself, which is still Rule 3's.
    """
    if isinstance(stmt, ir.IrAssign) and stmt.self_root and stmt.kind != ir.AssignKind.REFBIND:
        return ("self." + ".".join([stmt.name, *stmt.chain]), _MUT_CELL)
    if isinstance(stmt, ir.IrIndexAssign) and stmt.kind != ir.AssignKind.REFBIND:
        k = _source_key(stmt.target)
        return None if k is None else (k, _MUT_CELL)
    if (
        isinstance(stmt, ir.IrAssign)
        and not stmt.self_root
        and not stmt.chain
        and isinstance(stmt.name, str)
        and stmt.kind != ir.AssignKind.REFBIND
    ):
        return (f"var:{stmt.name}", _MUT_OWNER)
    # `buffer->resize(n, live)` — an OWNER mutation, and the sharpest one there is:
    # the substrate REALLOCATES and memcpy's the live prefix, so every reference
    # into a cell of that storage dangles afterwards (I.J.i(q)). Keyed here rather
    # than left to the assignment shapes above because a resize is an EXPRESSION —
    # it appears as a bare `IrExprStmt` or as the init of a `boolean ok := …`, and
    # neither of those is an assignment TO the buffer, so both would otherwise slip
    # past this classifier and the reallocation would be invisible to the loan
    # model. This is the same hole the bare-local OWNER case above documents.
    _rs = None
    if isinstance(stmt, ir.IrExprStmt):
        _rs = stmt.expr
    elif isinstance(stmt, ir.IrLet):
        _rs = stmt.init
    elif isinstance(stmt, ir.IrAssign):
        _rs = stmt.value
    return None


def module_mutator_names(module) -> frozenset:
    """Does:    collects the method names that structurally mutate their receiver, for THIS module.
    When:    diagnose_module_all and diagnose_module_full, only when a retaining summary is
             supplied.
    Expects: module: an IrModule.
    Returns: a frozenset: the common/mutation.py floor plus the name of every method in the module
             declared MODIFY.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    SHAPE first: every `IrMethod` declared `MODIFY`, a fact the developer wrote, read straight off
    the IR. NAME floor second, for the calls no declaration can answer: `a->clear()` on an `int32[]`
    lowers to `IrCall(callee=MethodId(owner=int32, name="clear"))`, where the owner is the ELEMENT
    type and the callee is a builtin, so there is no `IrMethod` anywhere to carry a MODIFY marker.
    `compiler/common/mutation.py` holds that floor, the same set `reference_checker` uses, so the
    two provers cannot drift.
    """
    names = set(_mutation.STRUCTURAL_MUTATION_METHODS)
    for c in getattr(module, "classes", ()) or ():
        for m in getattr(c, "methods", ()) or ():
            if getattr(m, "is_modify", False):
                names.add(getattr(m, "name", ""))
    names.discard("")
    return frozenset(names)


def _retained_mutation_key(stmt, mutators: frozenset):
    """Does:    classifies the storage a statement mutates FOR THE PURPOSES OF A RETAINED LOAN:
             everything `_gap_mutation_key` keys, plus a structural-mutation method call
             (`a->clear()`, `items->append(x)`).
    When:    find_loan_violations_full, on each statement while a retained loan is live.
    Expects: stmt: one CFG statement. mutators: the method names that mutate their receiver
             (module_mutator_names).
    Returns: _gap_mutation_key's answer when it has one; else (receiver key, "owner") for a call to
             a mutator, bare or as a let's or assignment's value, whose receiver keys; else None.
    Mutates: nothing.
    Fails:   returns None for a statement that mutates nothing it can key.
    Errors:  never.

    The omission is right for a `=@` loan and wrong for a retained one, and the difference is
    ownership of the case, not semantics: `reference_checker` Rule 3 already fires on a mutator call
    against a `=@` borrow, so keying it there too would DOUBLE-REPORT. It never records a retained
    borrow, which is the whole of gh #191, so for this kind there is no twin to collide with, and
    the call shape is the one that matters most: `a->clear()` is exactly the mutation in the issue's
    reproducer. A structural mutator may reallocate the storage, so every borrow INTO it dies, and,
    unlike the `=@` case, so does a borrow OF it, because that borrow is held by an object that
    outlives the statement.
    """
    base = _gap_mutation_key(stmt)
    if base is not None:
        return base
    call = None
    if isinstance(stmt, ir.IrExprStmt):
        call = stmt.expr
    elif isinstance(stmt, ir.IrLet):
        call = stmt.init
    elif isinstance(stmt, ir.IrAssign):
        call = stmt.value
    call = _peel(call)
    if isinstance(call, ir.IrCall):
        name = getattr(getattr(call, "callee", None), "name", None)
        if name in mutators:
            k = _loan_source_key(getattr(call, "recv", None))
            if k is not None:
                # An OWNER mutation: a structural mutator may reallocate the
                # storage, so every borrow INTO it dies — and, unlike the `=@`
                # case, so does a borrow OF it, because that borrow is held by an
                # object that outlives the statement.
                return (k, _MUT_OWNER)
    return None


def _invalidates_retained(mkey: str, kind: str, loan: str) -> bool:
    """Does:    tests whether mutating a key invalidates a RETAINED borrow of a loan key.
    When:    find_loan_violations_full, against each live retained loan.
    Expects: mkey: the mutated key. kind: "cell" or "owner". loan: the retained loan's key.
    Returns: for a cell mutation, True only on an exact match; for an owner mutation, True for the
             owner itself and for any cell or field within it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Stricter than `_invalidates` in exactly one way: an OWNER mutation invalidates a borrow of the
    owner ITSELF, not only of a cell or field within it. For a `=@` loan that case is excluded to
    avoid double-reporting with `reference_checker` Rule 3; a retained loan has no such twin, and it
    is the case the issue is about: `Holder h := CREATE Holder(a)` borrows `var:a`, and `a->clear()`
    mutates exactly `var:a`.
    """
    if kind == _MUT_CELL:
        return loan == mkey
    return loan == mkey or loan.startswith(mkey + "[") or loan.startswith(mkey + ".")


def _invalidates(mkey: str, kind: str, loan: str) -> bool:
    """Does:    tests whether mutating a key, of a given kind, invalidates a live `=@` borrow of a
             loan key.
    When:    find_loan_violations_full, against each live loan.
    Expects: mkey: the mutated key. kind: "cell" or "owner". loan: the loan's key.
    Returns: CELL: True on an exact match only. OWNER: True for a loan on a cell (`var:arr[...]`) or
             a field (`var:arr.f`) of it, never for a loan on the owner name itself.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    CELL is exact. Overwriting `arr[0]` invalidates a borrow of `arr[0]` and nothing else; the
    buffer does not move, so a borrow of `arr[1]` survives. Kept exact so this change adds no new
    firing on the existing corpus.

    OWNER replaces the storage itself, so every borrow INTO it dies. A loan on the owner name itself
    (`var:arr`) is reference_checker Rule 3's case, and firing it here too would double-report.
    """
    if kind == _MUT_CELL:
        return loan == mkey
    return loan.startswith(mkey + "[") or loan.startswith(mkey + ".")


# ── gh #445 Stage 3: borrows through a CALL, and mutations BY a call ──────────
#
# THE RULING (Brian): memory-safe is the floor; a borrow the checker cannot trace
# must be REFUSED, never silently passed — "if it cannot be proven to be safe,
# reject and fail the build." Some good programs may be rejected.
#
# Before this stage the loan model had TWO silent passes, and the four reproducers
# in `negatives/` (refFromMethodAcrossModify, refFromIteratorAcrossNext,
# borrowedElementAcrossClear, borrowedElementAcrossClearInLoop) each walk through
# one of them:
#
#   1. A borrow whose source is a CALL RESULT or a PIPE SLOT (`=@ box->get()`,
#      `=@ $=[0]` after `IF it->next()`) keyed to None, and `_apply_loan` records a
#      loan only for a keyed source — so the borrow was invisible. Nothing could
#      ever invalidate it.
#   2. A MUTATION performed by a CALL (`arr->clear()`, `box->refresh()`, passing
#      `arr` to a MUTABLE REFERENCE parameter) was never keyed against a `=@` loan.
#      `_gap_mutation_key` keys assignments only; the call shape lived on the
#      RETAINED half alone, and its mutator set was built only from the ROOT
#      module, so the kernel's `Array.clear` was never a mutator at all.
#
# The fix is a DERIVED borrow and a CALL MUTATION, both decided from facts the
# program states rather than from names:
#
#   • a borrow of a call result is keyed to what the callee's SUMMARY says the
#     result borrows (its receiver, or argument i) — `refwalk.method_summaries`,
#     the same table the reference walk reasons with, consulted through the walk's
#     own `_callee_borrow` so there is ONE resolver. The receiver/argument is then
#     keyed in the caller's frame with `_loan_source_key`. Such a loan is DERIVED:
#     it points somewhere INTO that place, and the analysis does not know where,
#     so any mutation of the place, of an ancestor of it, or of anything inside it
#     invalidates it.
#   • a call MUTATES a place when it is a MODIFY method of the receiver's class —
#     read off the callee DECLARATION's `is_modify`, root module OR dependency
#     (a monomorphized instance like `Array[String]` is a root class; its generic
#     is a dependency class) — or when it hands the place to a MUTABLE REFERENCE
#     parameter. A read-only call mutates nothing and invalidates nothing.
#   • a `=@` whose source cannot be followed to an owner is REFUSED (E3046), not
#     recorded-as-nothing. The exceptions are the N1 shapes of the reference-walk
#     design §1 — a type-parameter receiver and a FOREIGN call — which have no
#     implementation to follow YET and are not defects.
#
# KEPT DISJOINT FROM `reference_checker` Rule 3, which fires (fatally, in analyze —
# before verify ever runs) only when a mutation's key EQUALS a borrow's key. Every
# new firing here is a mutation of a place STRICTLY ENCLOSING, or strictly inside,
# the borrowed one — never equal — so the two provers still cannot meet on a site.
#
# The pre-existing E6048 path (`_gap_mutation_key` × plain loans) is UNTOUCHED: the
# new verdicts are computed beside it and returned separately, so the old verdicts
# stay byte-identical and `EV_LOANFLOW_REPORT_ONLY=1` can census exactly the new
# ones.

_MUT_INTO = "into"  # a call mutated SOMETHING inside `mkey` (a derived place)
# A self FIELD a MODIFY-on-self callee's body writes (`_method_writes`). Unlike
# `_MUT_OWNER` it also invalidates a borrow of EXACTLY that field: `reload()`
# doing `.cur := CREATE Row(…)` frees the Row a `r =@ .cur` points at, and Rule 3
# cannot see it (an implicit-self call has no receiver to key), so there is no
# twin to avoid. It is the CELL rule's exact match, reached through a call.
_MUT_FIELD = "field"

#: How deep a receiver chain (`a->b()->c()->d()`) is followed before refusing.
_PLACE_DEPTH = 16


@dataclass
class CallCtx:
    """Everything the Stage-3 half needs to read a call, gathered ONCE per build.

    summaries / deps  — `{(class, method): Origin}` for the root module and per
                        dependency module, from `refwalk.method_summaries`.
    decls             — `{class_name: [(owner TypeId, member decl), …]}` over the
                        root and every dependency, classes AND interfaces (an
                        interface method's `IrMethodSig` carries `is_modify` too,
                        and an interface-typed receiver names the interface).
    parents           — `{class_name: parent_name}` for the EXTENDS hop.
    pipes             — the CURRENT body's `{pipe temp: producing call}`; set per
                        method by `diagnose_module_full`.
    """

    summaries: dict
    deps: dict
    module_name: str
    decls: dict
    parents: dict
    pipes: dict = field(default_factory=dict)
    #: `id(decl) -> frozenset` — `_method_writes`' memo, per build.
    writes_memo: dict = field(default_factory=dict)


def _is_literal(e) -> bool:
    """Does:    tests whether an IR node is a literal, by its class name.
    When:    _borrow_places, which treats a literal as borrowing nothing.
    Expects: e: any object.
    Returns: True when the node's class name ends in `Lit`; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return type(e).__name__.endswith("Lit")


def _callee_decls(call, ctx: CallCtx) -> list:
    """Does:    finds the declaration or declarations a call may run, nearest class first.
    When:    _method_writes and _call_mutations.
    Expects: call: an IrCall. ctx: the CallCtx, for its decls and parents.
    Returns: the EXACT overload(s) whose `MethodId.params` match the call (Envzn overloads by type,
             so the name alone is not the method); otherwise every same-named member of the nearest
             class on the EXTENDS chain that declares one, the conservative union.
    Mutates: nothing.
    Fails:   returns an empty list when the callee has no owner or name, or no declaration anywhere
             the build can see (a FOREIGN bind, a lambda invoke).
    Errors:  never: an exception from method_id_of is swallowed and that candidate is left out of
             the exact match.
    """
    from compiler.evir.facts import method_id_of

    mid = getattr(call, "callee", None)
    cn = getattr(getattr(mid, "owner", None), "name", None)
    mn = getattr(mid, "name", None)
    if cn is None or mn is None:
        return []
    seen: set = set()
    cur = cn
    while cur is not None and cur not in seen:
        seen.add(cur)
        cands = [(o, d) for o, d in ctx.decls.get(cur, ()) if getattr(d, "name", None) == mn]
        if cands:
            exact = []
            for o, d in cands:
                try:
                    if method_id_of(o, d).params == tuple(getattr(mid, "params", ())):
                        exact.append(d)
                except Exception:
                    continue
            return exact or [d for _o, d in cands]
        cur = ctx.parents.get(cur)
    return []


def _receiver_places(call, ctx: CallCtx, depth: int):
    """Does:    finds the place a call's RECEIVER names, as (keys, derived).
    When:    _call_result_places and _call_mutations.
    Expects: call: an IrCall. ctx: the CallCtx. depth: the receiver chain depth so far.
    Returns: (("self",), False) for an implicit-self (`m()`), `SUPER->m()` or SELF-receiver call;
             ((), False) for a receiverless call of any other kind (a SINGLETON / NAMESPACE /
             QUALIFIED dispatch); else _borrow_places of the receiver.
    Mutates: nothing.
    Fails:   returns None when the receiver cannot be followed to an owner.
    Errors:  never.
    """
    kind = getattr(call, "kind", None)
    recv = getattr(call, "recv", None)
    if kind in (ir.CallKind.SELF, ir.CallKind.SUPER) or (
        recv is not None and isinstance(_peel(recv), ir.IrSelf)
    ):
        return (("self",), False)
    if recv is None:
        return ((), False)
    return _borrow_places(recv, ctx, depth + 1)


def _borrow_places(expr, ctx: CallCtx, depth: int = 0):
    """Does:    finds what storage a `=@ expr` borrows, in THIS frame, as (keys, derived).
    When:    _apply_derived, _stage3_check, _call_mutations, _receiver_places and
             _call_result_places; tests/test_loan_flow_stage3.py.
    Expects: expr: an IR expression. ctx: the CallCtx. depth: the chain depth so far.
    Returns: (keys, False) when `keys` is the one exact place (`var:arr[#0]`); (keys, True) when the
             borrow points somewhere INTO each of `keys`, the result of a call that borrows its
             receiver or an argument; ((), False) for nothing a named path can mutate: a temporary
             (`CREATE`, a literal), an identity static, an owned call result, a `$!` or `$#` pipe
             slot, or an N1 shape (type-parameter receiver, FOREIGN call).
    Mutates: nothing.
    Fails:   returns None, a REFUSAL (E3046 at the driver), when the source cannot be followed to an
             owner, or when the chain is deeper than _PLACE_DEPTH.
    Errors:  none of its own; an error from refwalk._callee_borrow propagates.

    A native array's slot (`_ev_getArrAt(store, i)`) is a cell of its store, as `arr[i]` is a cell
    of `arr`. An element or field OF something borrows the same place, one step finer when that
    place is exact, or the same derived bases when it is not. A `$=` slot borrows what the pipe call
    bound to its temp borrows.
    """
    expr = ir.as_index(expr)  # #19: a guard or a proven cell is the subscript's place
    if depth > _PLACE_DEPTH:
        return None
    k = _loan_source_key(expr)
    if k is not None:
        return ((k,), False)
    e = _peel(expr)
    if e is None:
        return None
    if isinstance(e, ir.IrSelf):
        return (("self",), False)
    # A native array's slot (`_ev_getArrAt(store, i)`) is a cell of its store, as
    # `arr[i]` is a cell of `arr`: follow the store.
    if (store := ir.cell_store(e)) is not None:
        r = _borrow_places(store, ctx, depth + 1)
        if r is None or not r[0]:
            return r
        keys, derived = r
        if derived or len(keys) != 1:
            return (keys, True)
        return ((f"{keys[0]}[#*]",), False)
    # An element / field OF something: borrow the same place, one step finer when
    # that place is exact, or the same derived bases when it is not.
    if isinstance(e, (ir.IrFieldRead, ir.IrIndex, ir.IrMultiIndex)):
        r = _borrow_places(e.obj, ctx, depth + 1)
        if r is None or not r[0]:
            return r
        keys, derived = r
        if derived or len(keys) != 1:
            return (keys, True)
        if isinstance(e, ir.IrFieldRead):
            return ((f"{keys[0]}.{e.field}",), False)
        if isinstance(e, ir.IrIndex) and isinstance(e.index, ir.IR_INTEGER_LITERALS):
            return ((f"{keys[0]}[#{e.index.value}]",), False)
        return ((f"{keys[0]}[#*]",), False)
    # `$=` — the success slot of the pipe call bound to `temp_name`. The producing
    # call is exact (`IrPipeIf.call`), so the slot borrows what that call borrows.
    # `$!` / `$#` are a message String and an int code, built fresh: nothing named.
    if isinstance(e, ir.IrPipeRead):
        if e.slot_kind is not ir.PipeSlotKind.SLOT:
            return ((), False)
        prod = ctx.pipes.get(e.temp_name)
        if prod is None:
            return None
        return _borrow_places(prod, ctx, depth + 1)
    if isinstance(e, ir.IrCall):
        return _call_result_places(e, ctx, depth)
    if isinstance(e, (ir.IrCreate, ir.IrStaticValue)) or _is_literal(e):
        return ((), False)
    return None


def _call_result_places(call, ctx: CallCtx, depth: int):
    """Does:    finds what a CALL RESULT borrows: the callee's summary, translated into this frame's
             places.
    When:    _borrow_places, for a call.
    Expects: call: an IrCall. ctx: the CallCtx. depth: the chain depth so far.
    Returns: ((), False) for a FOREIGN call, an owned or type-parameter result, and a callee that
             returns a borrow of its own frame (the reference walk reports that dangle at the
             callee's return, E3040); the receiver's places for a SELF borrow and argument i's for a
             PARAM borrow, both derived; the de-duplicated places of the receiver and every
             argument, derived, when the callee could not be named (RECV_OR_ARGS).
    Mutates: nothing.
    Fails:   returns None when the summary is unknown, a PARAM index is out of range, or the
             receiver or argument cannot be followed.
    Errors:  none of its own; an error from refwalk._callee_borrow propagates.
    """
    from .refwalk import _callee_borrow

    kind = getattr(call, "kind", None)
    if getattr(call, "is_foreign", False) or kind is ir.CallKind.FOREIGN:
        return ((), False)  # N1 — FOREIGN, nothing to follow
    o = _callee_borrow(call, ctx.summaries, ctx.deps, ctx.module_name, parents=ctx.parents)
    ok = getattr(o, "kind", None)
    if ok in (None, "UNKNOWN"):
        return None
    if ok in ("NONE", "TYPE_PARAM"):
        return ((), False)  # owned return / N1 type-parameter receiver
    if ok in ("LOCAL", "DANGLING"):
        # The callee returns a borrow of ITS OWN frame — a dangle the reference
        # walk reports at the callee's own return site (E3040). Nothing here can
        # outlive it, so there is no place to key.
        return ((), False)
    if ok == "SELF":
        r = _receiver_places(call, ctx, depth)
        return None if r is None else (r[0], True)
    if ok == "PARAM":
        idx = getattr(o, "index", None)
        args = getattr(call, "args", ()) or ()
        if idx is None or not 0 <= idx < len(args):
            return None
        r = _borrow_places(args[idx], ctx, depth + 1)
        return None if r is None else (r[0], True)
    if ok == "RECV_OR_ARGS":
        # The callee could not be named, so its result may borrow ANY of the doors
        # a callee reaches storage through — its receiver and its arguments (the
        # refwalk's own argument, `resolve_call`). Every one that names a place is
        # keyed; one that names none (a literal, a temporary) is no door at all.
        keys: list = []
        r = _receiver_places(call, ctx, depth)
        if r is not None:
            keys.extend(r[0])
        for a in getattr(call, "args", ()) or ():
            ra = _borrow_places(a, ctx, depth + 1)
            if ra is not None:
                keys.extend(ra[0])
        return (tuple(dict.fromkeys(keys)), True)
    return None


def _mutating_calls(stmt):
    """Does:    lists every IrCall a straight-line statement evaluates, lambda bodies excluded (a
             LAMBDA's calls run when it is invoked, not where it is written).
    When:    _call_mutations.
    Expects: stmt: one CFG statement. Compound statements never reach a CFG block, so its whole
             subtree is evaluated here.
    Returns: a list of IrCalls in pre-order; empty when there are none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: list = []

    def visit(n):
        """Does:    walks one node's subtree, collecting calls and skipping lambdas.
        When:    _mutating_calls, on the statement, then recursively.
        Expects: n: an IR node, or any value in one of its fields.
        Returns: nothing.
        Mutates: the enclosing list of calls.
        Fails:   does nothing for a lambda or a non-dataclass value.
        Errors:  never.
        """
        if isinstance(n, ir.IrLambda):
            return
        if isinstance(n, ir.IrCall):
            out.append(n)
        if not is_dataclass(n):
            return
        # Only the fields that can hold an IR node; the type layer holds no call.
        for field_name in child_field_names(type(n)):
            v = getattr(n, field_name)
            for x in v if isinstance(v, tuple) else (v,):
                if is_dataclass(x) and not isinstance(x, type):
                    visit(x)

    # Compound statements never reach a CFG block (ir_cfg splits them), so the
    # statement is a straight-line one — its whole subtree is evaluated here.
    visit(stmt)
    return out


# ── what a MODIFY method on SELF actually writes ─────────────────────────────
#
# THE CENSUS IS WHY THIS EXISTS. Keying an implicit-self MODIFY call (`advance()`)
# as a mutation of ALL of `self` fired on every kernel iterator: `next()` binds
# `value =@ .keys[.pos]`, then calls `advanceToValid()` — a PRIVATE MODIFY helper
# that writes `.pos` and nothing else — and the borrow of `.keys[…]` it hands back
# was reported as freed. Eleven of thirteen kernel/benchmark hits were that shape.
#
# So a call on SELF is keyed to the fields the callee WRITES, read from its body:
# a self-field assignment, an element store into a self field, a MODIFY call on a
# self field, a self field handed to a MUTABLE REFERENCE parameter, a write
# through a local alias of a self field, and — transitively — whatever an
# implicit-self MODIFY callee writes. Anything the summary cannot pin to one field
# (a body it cannot see, an interface signature, a recursion cycle, a write
# through a borrow of a call result on self) is `_ALL_FIELDS`, which falls back to
# "all of self" — the pre-summary verdict, so the summary only ever REMOVES a
# firing it can prove irrelevant, never adds silence where it cannot see.
#
# SELF ONLY, deliberately. For another receiver (`arr->clear()`) the borrow is
# keyed through the receiver's SURFACE (`var:arr[#0]`) while a write-set is
# phrased in its INTERNALS (`.data`), and nothing maps one to the other — so a
# foreign receiver stays "mutated as a whole".

_ALL_FIELDS = "*"


def _self_field_root(expr, aliases: dict, pipes: dict, depth: int = 0):
    """Does:    finds the self FIELD an expression is rooted at.
    When:    _method_writes, for a `=@` source, an element store's target, a MODIFY call's receiver
             and an argument to a MUTABLE REFERENCE parameter.
    Expects: expr: an IR expression. aliases: local -> the self field it borrows. pipes: pipe temp
             -> producing call. depth: the chain depth so far.
    Returns: a field name; `_ALL_FIELDS` ("*") when rooted at self but not at one known field (bare
             SELF, a SELF or SUPER call, a chain deeper than _PLACE_DEPTH); None when not rooted at
             self.
    Mutates: nothing.
    Fails:   returns `_ALL_FIELDS`, never a narrower answer, when it cannot pin the field.
    Errors:  never.
    """
    expr = ir.as_index(expr)  # #19: a guard or a proven cell is the subscript's place
    if depth > _PLACE_DEPTH:
        return _ALL_FIELDS
    e = _peel(expr)
    if isinstance(e, ir.IrVarRef):
        if e.binding == ir.Binding.SELF_FIELD:
            return e.name
        return aliases.get(e.name)
    if isinstance(e, ir.IrSelf):
        return _ALL_FIELDS
    if (store := ir.cell_store(e)) is not None:
        return _self_field_root(store, aliases, pipes, depth + 1)  # a cell of the store
    if isinstance(e, (ir.IrFieldRead, ir.IrIndex, ir.IrMultiIndex)):
        if isinstance(e, ir.IrFieldRead) and isinstance(_peel(e.obj), ir.IrSelf):
            return e.field
        return _self_field_root(e.obj, aliases, pipes, depth + 1)
    if isinstance(e, ir.IrPipeRead):
        prod = pipes.get(e.temp_name)
        return None if prod is None else _self_field_root(prod, aliases, pipes, depth + 1)
    if isinstance(e, ir.IrCall):
        kind = getattr(e, "kind", None)
        if kind in (ir.CallKind.SELF, ir.CallKind.SUPER):
            return _ALL_FIELDS  # a borrow of SOMETHING in self
        if e.recv is None:
            return None
        r = _self_field_root(e.recv, aliases, pipes, depth + 1)
        return r
    return None


def _method_writes(decl, ctx: CallCtx, stack: tuple = ()) -> frozenset:
    """Does:    finds the self fields a method's body may write.
    When:    _call_mutations, for a MODIFY call on SELF; itself, for an implicit-self MODIFY callee.
    Expects: decl: the callee's declaration. ctx: the CallCtx. stack: the declarations already being
             summarised.
    Returns: a frozenset of field names, or {"*"} (`_ALL_FIELDS`, all of self) when any write cannot
             be pinned.
    Mutates: ctx.writes_memo: the answer is stored by the declaration's id.
    Fails:   answers {"*"}, the pre-summary verdict, for a recursion cycle, a missing, pruned or
             abstract body, and any write it cannot pin to one field.
    Errors:  none of its own; an error from refwalk.origin.pipe_producers propagates.

    A write is a self-field assignment, an element store into a self field, a MODIFY call on a self
    field, a self field handed to a MUTABLE REFERENCE parameter, a write through a local alias of a
    self field, and, transitively, whatever an implicit-self MODIFY callee writes. Aliases are
    flow-insensitive: a local that is EVER a borrow of a self field counts as one everywhere,
    over-approximate, never under.
    """
    from compiler.common.resolved_type import RefShape
    from .refwalk.origin import pipe_producers

    key = id(decl)
    memo = ctx.writes_memo
    if key in memo:
        return memo[key]
    if key in stack:
        return frozenset({_ALL_FIELDS})  # a recursion cycle: give up whole
    body = getattr(decl, "body", None)
    if body is None or getattr(decl, "body_pruned", False) or getattr(decl, "is_abstract", False):
        return frozenset({_ALL_FIELDS})
    pipes = pipe_producers(body)
    aliases: dict = {}
    writes: set = set()
    nodes: list = []
    for s in body:
        nodes.extend(_iter_all(s))
    # Aliases first (flow-insensitive: a local that is EVER a borrow of a self
    # field counts as one everywhere — over-approximate, never under).
    for n in nodes:
        if (
            isinstance(n, (ir.IrLet, ir.IrAssign))
            and n.kind == ir.AssignKind.REFBIND
            and not getattr(n, "self_root", False)
        ):
            src = getattr(n, "init", None) if isinstance(n, ir.IrLet) else n.value
            r = _self_field_root(src, aliases, pipes)
            if r is not None:
                prev = aliases.get(n.name)
                aliases[n.name] = r if prev in (None, r) else _ALL_FIELDS
    stack = (*stack, key)
    for n in nodes:
        if isinstance(n, ir.IrAssign):
            if n.self_root:
                writes.add(n.name)
            elif n.kind != ir.AssignKind.REFBIND and n.name in aliases:
                writes.add(aliases[n.name])
        elif isinstance(n, ir.IrIndexAssign):
            r = _self_field_root(n.target, aliases, pipes)
            if r is not None:
                writes.add(r)
        elif isinstance(n, ir.IrCall):
            decls = _callee_decls(n, ctx)
            kind = getattr(n, "kind", None)
            self_recv = kind in (ir.CallKind.SELF, ir.CallKind.SUPER) or (
                n.recv is not None and isinstance(_peel(n.recv), ir.IrSelf)
            )
            if self_recv and not decls:
                writes.add(_ALL_FIELDS)
                continue
            if any(getattr(d, "is_modify", False) for d in decls):
                if self_recv:
                    for d in _with_overrides(n, decls, ctx):
                        writes |= _method_writes(d, ctx, stack)
                elif n.recv is not None:
                    r = _self_field_root(n.recv, aliases, pipes)
                    if r is not None:
                        writes.add(r)
            for i, a in enumerate(getattr(n, "args", ()) or ()):
                if any(
                    i < len(getattr(d, "params", ()) or ())
                    and (
                        getattr(d.params[i], "ref_shape", None) is RefShape.MUTABLE
                        or getattr(getattr(d.params[i], "type", None), "ref_shape", None)
                        is RefShape.MUTABLE
                    )
                    for d in decls
                ):
                    r = _self_field_root(a, aliases, pipes)
                    if r is not None:
                        writes.add(r)
        if _ALL_FIELDS in writes:
            break
    out = frozenset({_ALL_FIELDS}) if _ALL_FIELDS in writes else frozenset(writes)
    memo[key] = out
    return out


def _iter_all(node):
    """Does:    lists every dataclass node under a node, statements and expressions, nested bodies
             included: a write in any branch is a write.
    When:    _method_writes and _reads.
    Expects: node: an IR node.
    Returns: a list of nodes, the node itself first; empty for a non-dataclass value.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: list = []
    todo = [node]
    while todo:
        n = todo.pop()
        if not is_dataclass(n) or isinstance(n, type):
            continue
        out.append(n)
        for f in fields_of(n):
            v = getattr(n, f.name)
            for x in v if isinstance(v, (tuple, list)) else (v,):
                if is_dataclass(x) and not isinstance(x, type):
                    todo.append(x)
    return out


def _with_overrides(call, decls: list, ctx: CallCtx) -> list:
    """Does:    adds to a call's declarations every same-named member of a class IN VIEW that
             EXTENDS the callee's owner: an implicit-self call dispatches to the most-derived
             override.
    When:    _method_writes and _call_mutations, for a call on SELF.
    Expects: call: an IrCall. decls: its declarations. ctx: the CallCtx.
    Returns: a new list: decls, then the overrides found; decls alone when the callee has no owner.
    Mutates: nothing.
    Fails:   never: a subclass outside this build's view is the open-world residual, and is simply
             not found.
    Errors:  never.
    """
    mid = getattr(call, "callee", None)
    owner = getattr(getattr(mid, "owner", None), "name", None)
    mn = getattr(mid, "name", None)
    out = list(decls)
    if owner is None:
        return out
    for cn in ctx.decls:
        cur, seen = ctx.parents.get(cn), {cn}
        while cur is not None and cur not in seen:
            if cur == owner:
                out.extend(d for _o, d in ctx.decls.get(cn, ()) if getattr(d, "name", None) == mn)
                break
            seen.add(cur)
            cur = ctx.parents.get(cur)
    return out


def _call_mutations(stmt, ctx: CallCtx) -> list:
    """Does:    lists the places the calls in a statement MUTATE, as (mkey, kind) pairs.
    When:    _stage3_check.
    Expects: stmt: one CFG statement. ctx: the CallCtx.
    Returns: a list: (receiver key, "owner") for a MODIFY call and (argument key, "owner") for an
             argument to a MUTABLE REFERENCE parameter, or "into" when the place is itself derived;
             a MODIFY call on SELF yields (`self.<f>`, "field") for each field its body writes.
             Empty when nothing is mutated.
    Mutates: nothing.
    Fails:   never: a callee with no declaration in view, or a place that cannot be followed,
             mutates nothing here.
    Errors:  none of its own; an error from _borrow_places or _method_writes propagates.

    MODIFY is the DECLARATION's flag (`is_modify`), never the method's name; every call the build
    compiles against has a declaration (the root, or a dependency's sidecar). When the place is
    derived, a call result (`box->row()->bump()`), the mutation lands somewhere INSIDE each of its
    bases.
    """
    from compiler.common.resolved_type import RefShape

    out: list = []
    for call in _mutating_calls(stmt):
        decls = _callee_decls(call, ctx)
        if not decls:
            continue
        targets: list = []
        if any(getattr(d, "is_modify", False) for d in decls):
            targets.append(("recv", None))
        nparams = len(getattr(call, "args", ()) or ())
        for i in range(nparams):
            for d in decls:
                ps = getattr(d, "params", ()) or ()
                if i < len(ps) and (
                    getattr(ps[i], "ref_shape", None) is RefShape.MUTABLE
                    or getattr(getattr(ps[i], "type", None), "ref_shape", None) is RefShape.MUTABLE
                ):
                    targets.append(("arg", i))
                    break
        for what, i in targets:
            if what == "recv":
                r = _receiver_places(call, ctx, 0)
                if r is not None and r[0] == ("self",) and not r[1]:
                    # A MODIFY call on SELF mutates the fields its body writes,
                    # not the whole object — see `_method_writes`.
                    w: frozenset = frozenset()
                    for d in _with_overrides(call, decls, ctx):
                        w |= _method_writes(d, ctx)
                    if _ALL_FIELDS not in w:
                        out.extend((f"self.{f}", _MUT_FIELD) for f in sorted(w))
                        continue
            else:
                r = _borrow_places(call.args[i], ctx, 0)
            if r is None or not r[0]:
                continue
            keys, derived = r
            for k in keys:
                out.append((k, _MUT_INTO if derived else _MUT_OWNER))
    return out


def _related(a: str, b: str) -> bool:
    """Does:    tests whether two place keys are the same place or one lies inside the other.
    When:    _invalidates_derived.
    Expects: a, b: place keys.
    Returns: True when equal or when one extends the other by `.` or `[`; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        a == b
        or a.startswith(b + ".")
        or a.startswith(b + "[")
        or b.startswith(a + ".")
        or b.startswith(a + "[")
    )


def _inside(loan: str, mkey: str) -> bool:
    """Does:    tests whether a loan key lies strictly inside a mutated key.
    When:    _invalidates_derived and _stage3_check.
    Expects: loan, mkey: place keys.
    Returns: True when loan extends mkey by `.` or `[`; False otherwise, equality included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return loan.startswith(mkey + "[") or loan.startswith(mkey + ".")


def _invalidates_derived(mkey: str, kind: str, base: str, stmt=None) -> bool:
    """Does:    tests whether mutating a key invalidates a DERIVED borrow somewhere INTO a base.
    When:    _stage3_check, against each live derived borrow.
    Expects: mkey: the mutated key. kind: "cell", "owner", "into" or "field". base: one of the
             borrow's bases. stmt: the mutating statement, for its assignment kind.
    Returns: True when the mutation could reach the borrow; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The borrow's exact cell is unknown, so the test is "could the mutation reach it": an OWNER /
    INTO / FIELD mutation of the base, of an ancestor of it, or of anything inside it. A CELL write
    reaches it when it overwrites the base or an ancestor (`.cur := ...` under a borrow derived from
    `.cur`), or when it writes INSIDE the base with `:=`, the operator that replaces an owned object
    (the `.cur := CREATE Row(...)` inside a MODIFY method). A plain `=` into the base (`.n = .n +
    1`) overwrites a value, frees nothing, and is not counted: counting it would refuse every
    counter bump beside every accessor borrow in the kernel.
    """
    if kind in (_MUT_OWNER, _MUT_INTO, _MUT_FIELD):
        return _related(mkey, base)
    if mkey == base or _inside(base, mkey):
        return True
    if _inside(mkey, base):
        return getattr(stmt, "kind", None) is ir.AssignKind.DEEP
    return False


def _borrow_binding(stmt):
    """Does:    reads a statement that binds a `=@` borrow to a LOCAL (`REFERENCE r =@ src`, or a
             bare-local rebind).
    When:    _apply_loan.
    Expects: stmt: one CFG statement.
    Returns: (binding name, source key); the key is None when the source does not key. The binding
             name is what its scope-exit IrDrop releases.
    Mutates: nothing.
    Fails:   returns None for any other statement, including a self-rooted `=@` (a `.field =@ src`
             store), which is an escape, not a local borrow.
    Errors:  never.
    """
    if isinstance(stmt, ir.IrLet) and stmt.kind == ir.AssignKind.REFBIND:
        return (stmt.name, _loan_source_key(stmt.init))
    if isinstance(stmt, ir.IrAssign) and stmt.kind == ir.AssignKind.REFBIND and not stmt.self_root:
        return (stmt.name, _loan_source_key(stmt.value))
    return None


# ── the loan/liveness lattice ────────────────────────────────────────────────
@dataclass
class LoanState:
    """Live borrows at a CFG point: `binding_name → source_key` it borrows. A
    borrow lives from its `=@` until its `IrDrop` scope-exit marker (Part-1).

    `retained` is the SECOND kind (gh #191): a borrow created by passing a named
    place into a parameter the callee stores into a field, keyed by the HOLDER
    that now owns it. Kept in its own dict rather than folded into `loans`, for
    two reasons that are both about not disturbing what already works:

      • the two kinds are invalidated by DIFFERENT mutation shapes. A `=@` loan
        fires here only on a self-field / indexed assignment, because a
        structural-mutation CALL on one is `reference_checker` Rule 3's and
        firing both would double-report. A RETAINED loan has no such twin —
        `reference_checker` never records one — so the call shape is ours, and
        keeping it off `loans` is what makes that disjointness structural rather
        than a convention someone must remember.
      • the existing pass then stays byte-identical, which is the whole reason
        its verdicts can be trusted while a new one is added beside it.
    """

    loans: dict = field(default_factory=dict)
    retained: dict = field(default_factory=dict)
    # gh #445 Stage 3 — `binding → (place key, …)` for a borrow whose exact cell is
    # NOT known: the result of a call that borrows its receiver / an argument, an
    # alias of such a borrow, or an element of one. Populated only when a
    # `CallCtx` is supplied, so every caller that does not pass one sees the old
    # two-dict state exactly. Released by the same `IrDrop` as the other kinds —
    # which is also what makes a per-iteration re-borrow in a loop clean: the drop
    # at the end of the body runs before the back edge.
    derived: dict = field(default_factory=dict)

    def copy(self) -> "LoanState":
        """Does:    copies the state, each of its three dicts shallowly.
        When:    _transfer_loans and find_loan_violations_full, before applying statements.
        Expects: nothing.
        Returns: a new LoanState.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return LoanState(dict(self.loans), dict(self.retained), dict(self.derived))


def merge_loans(states: list) -> LoanState:
    """Does:    joins loan states: a borrow live on ANY reaching path is live (union).
    When:    find_loan_violations_full, as the forward dataflow's merge and for each block's entry
             state.
    Expects: states: a list of LoanStates.
    Returns: a new LoanState; for a derived binding the bases of every path, de-duplicated in order.
             Empty for an empty list.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Conservative: scope-based release via IrDrop keeps a borrow from leaking past its scope, so the
    union does not over-report across a branch that released it. One path may have derived a
    binding from `a`, another from `b`; live on either, so both bases hold it.
    """
    out: dict = {}
    ret: dict = {}
    der: dict = {}
    for s in states:
        out.update(s.loans)
        ret.update(s.retained)
        for k, v in s.derived.items():
            # Union of bases: one path may have derived the binding from `a`,
            # another from `b`; live on either, so both bases hold it.
            der[k] = tuple(dict.fromkeys((*der.get(k, ()), *v)))
    return LoanState(out, ret, der)


def _apply_loan(
    st: LoanState, stmt, retaining: dict | None = None, ctx: "CallCtx | None" = None
) -> None:
    """Does:    applies one statement's effect on the live-borrow set: a `=@` adds a loan, a call
             into a retaining position adds a RETAINED loan, an IrDrop releases every kind.
    When:    _transfer_loans and find_loan_violations_full.
    Expects: st: the state. stmt: one CFG statement. retaining: the module's retention summary
             (verify/retention_flow.py), or None. ctx: the CallCtx, or None.
    Returns: nothing.
    Mutates: st: its loans, retained and derived dicts.
    Fails:   does nothing for a statement that binds, drops and retains nothing.
    Errors:  none of its own; an error from _apply_derived or _retained_bindings propagates.

    Passed retaining=None (the standalone path) this behaves exactly as before, which keeps the `=@`
    model provably untouched. `ctx` (gh #445 Stage 3) additionally records DERIVED borrows; passed
    None, nothing below the first branch changes. ONE drop releases every kind: the holder of a
    retained borrow is an ordinary local, so its scope exit is the borrow's end just as a REFERENCE
    binding's is. That is why the retained loan is keyed by the HOLDER and not by the callee or the
    source.
    """
    if ctx is not None:
        _apply_derived(st, stmt, ctx)
    b = _borrow_binding(stmt)
    if b is not None and b[1] is not None:
        st.loans[b[0]] = b[1]
        return
    if isinstance(stmt, ir.IrDrop):
        # ONE drop releases both kinds: the holder of a retained borrow is an
        # ordinary local, so its scope exit is the borrow's end just as a
        # REFERENCE binding's is. That is why the retained loan is keyed by the
        # HOLDER and not by the callee or the source.
        st.loans.pop(stmt.var, None)
        st.retained.pop(stmt.var, None)
        st.derived.pop(stmt.var, None)
        return
    if retaining:
        for holder, key in _retained_bindings(stmt, retaining):
            if holder and key:
                st.retained[holder] = key


def _retained_bindings(stmt, retaining: dict) -> list:
    """Does:    lists (holder name, source key) for every retaining call in a statement.
    When:    _apply_loan, when a retaining summary is supplied.
    Expects: stmt: one CFG statement. retaining: the module's retention summary.
    Returns: a list of pairs from retention_flow.collect_retain_sites_in; empty when there are none.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from collect_retain_sites_in propagates.

    Two statement shapes carry one, and the HOLDER differs between them, which is the detail that
    must not be got wrong, because the holder is what the IrDrop releases:

        Holder h := CREATE Holder(a)   IrLet   -> holder is the LET NAME
        h->adopt(a)                    IrCall  -> holder is the RECEIVER

    Taking the enclosing binding in the second case attributes the borrow to the wrong lifetime and
    fires at the wrong place.
    """
    from .retention_flow import collect_retain_sites_in

    out = []
    for site in collect_retain_sites_in(stmt, retaining):
        out.append((site.holder, site.source_key))
    return out


def _borrow_expr(stmt):
    """Does:    reads the binding and source expression of a LOCAL `=@` (the _borrow_binding
             shapes).
    When:    _apply_derived, _kills, borrow_liveness and _stage3_check.
    Expects: stmt: one CFG statement.
    Returns: (binding name, source expression) for a `=@` IrLet, or a `=@` IrAssign to a plain,
             unchained local.
    Mutates: nothing.
    Fails:   returns None for any other statement.
    Errors:  never.
    """
    if isinstance(stmt, ir.IrLet) and stmt.kind == ir.AssignKind.REFBIND:
        return stmt.name, stmt.init
    if (
        isinstance(stmt, ir.IrAssign)
        and stmt.kind == ir.AssignKind.REFBIND
        and not stmt.self_root
        and not stmt.chain
        and isinstance(stmt.name, str)
    ):
        return stmt.name, stmt.value
    return None


def _root_var(key: str) -> str | None:
    """Does:    reads the local a `var:` key is rooted at: `var:a.f[#0]` -> `a`.
    When:    _apply_derived.
    Expects: key: a place key.
    Returns: the local's name; None for a key that is not `var:` (a `self...` key).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not key.startswith("var:"):
        return None
    rest = key[4:]
    for i, ch in enumerate(rest):
        if ch in ".[":
            return rest[:i]
    return rest


def _apply_derived(st: LoanState, stmt, ctx: "CallCtx") -> None:
    """Does:    records, or replaces, the DERIVED half of a `=@` binding's borrow.
    When:    _apply_loan, when a CallCtx is supplied.
    Expects: st: the state. stmt: one CFG statement. ctx: the CallCtx.
    Returns: nothing.
    Mutates: st.derived: forgets the binding's previous derivation, then stores its new bases when
             there are any.
    Fails:   does nothing for a statement that is not a local `=@`, and records nothing for a source
             that cannot be followed or borrows nothing.
    Errors:  none of its own; an error from _borrow_places propagates.

    Two sources of derivation: the source is a call result, pipe slot, or element of one (the places
    _borrow_places reports with derived=True); or the source is keyed EXACTLY but rooted at another
    REFERENCE local that is itself live (`b =@ a` / `b =@ a.f` where `a =@ box->row()`). `b` is then
    an alias of whatever `a` borrows, so it inherits `a`'s places as derived bases; otherwise a
    second hop of aliasing would launder the borrow out of the model, the same hole the reference
    walk's `root_through_locals` closes for lifetimes.
    """
    be = _borrow_expr(stmt)
    if be is None:
        return
    name, src = be
    st.derived.pop(name, None)
    r = _borrow_places(src, ctx)
    if r is None or not r[0]:
        return
    keys, derived = r
    bases: list = list(keys) if derived else []
    for k in keys:
        rv = _root_var(k)
        if rv is None or rv == name:
            continue
        if rv in st.loans:
            bases.append(st.loans[rv])
        bases.extend(st.derived.get(rv, ()))
    if bases:
        st.derived[name] = tuple(dict.fromkeys(bases))


def _transfer_loans(
    in_state: LoanState, block, retaining: dict | None = None, ctx: "CallCtx | None" = None
) -> LoanState:
    """Does:    applies every statement of a block to a copy of the incoming loan state.
    When:    find_loan_violations_full, as the forward dataflow's transfer function.
    Expects: in_state: the state entering the block. block: a CFG block. retaining, ctx: as
             _apply_loan takes them.
    Returns: the new LoanState leaving the block.
    Mutates: nothing; in_state is copied first.
    Fails:   never.
    Errors:  none of its own; an error from _apply_loan propagates.
    """
    st = in_state.copy()
    for stmt in block.stmts:
        _apply_loan(st, stmt, retaining, ctx)
    return st


# ── the (cross-block) shared-XOR-mutable check ───────────────────────────────
# ── NON-LEXICAL borrows: a loan ends at its LAST USE (Brian, 2026-10-24) ──────
#
# THE RULING: a borrow is live from its `=@` up to the last READ of the borrow on
# any path from that point — not to the end of its scope. A mutation of the
# borrowed place AFTER the last use is legal; a read after the mutation is still
# E6048. (Until this ruling the model was lexical: "a REFERENCE holds its borrow
# for its whole scope … the gate cases fire even when the borrow is never read".)
#
# Implemented as a LIVENESS QUESTION over the method CFG, not by moving IrDrops:
# backward dataflow over the borrow names, where a statement that READS a name
# makes it live before that statement, and a REBIND (`n =@ …`, a fresh `IrLet n`)
# or its `IrDrop` kills it. Loop back-edges are ordinary edges to the fixpoint, so
# a borrow read at the top of the next iteration is live across the bottom of this
# one — and a borrow RE-BOUND at the top of the next iteration is not.
#
# ALIASES. A later read of an ALIAS (`b =@ a`, `b =@ a.f`) must keep `a`'s place
# borrowed. That is carried by the alias's OWN entry, not by stretching `a`'s
# liveness: `_apply_derived` gives `b` `a`'s places as derived bases, so `b` being
# live is what keeps them invalidatable. `a` itself may die at its own last read.
#
# The IrDrop release stays the UPPER bound (a dropped borrow is never live), and
# the state the forward pass carries is unchanged — liveness only FILTERS which
# live loans a mutation is checked against.
#
# SCOPE: applied when a `CallCtx` is given — i.e. the real build path
# (`diagnose_module_full`, which the verify driver calls). The legacy entry points
# (`find_loan_violations` / `diagnose_module_all` / `diagnose_module_loans`) keep
# the lexical verdicts their existing tests pin. `reference_checker` Rule 3
# (analyze/) is still lexical and is outside this file.


def _reads(stmt) -> set:
    """Does:    collects the names a statement READS: every non-self-field IrVarRef in its subtree.
    When:    borrow_liveness's step.
    Expects: stmt: one CFG statement.
    Returns: a set of names; empty when it reads none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A write THROUGH a borrow (`b.x = 1`, `b->m()`) reads `b` too: it uses the reference.
    """
    return {
        n.name
        for n in _iter_all(stmt)
        if isinstance(n, ir.IrVarRef) and n.binding != ir.Binding.SELF_FIELD
    }


def _kills(stmt) -> str | None:
    """Does:    names the borrow a statement ends: its drop, a fresh binding, or a `=@` rebind.
    When:    borrow_liveness's step.
    Expects: stmt: one CFG statement.
    Returns: the dropped name for an IrDrop, the bound name for any IrLet, the rebound name for a
             local `=@` assignment; None otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(stmt, ir.IrDrop):
        return stmt.var
    if isinstance(stmt, ir.IrLet):
        return stmt.name
    be = _borrow_expr(stmt)
    return be[0] if be is not None else None


def borrow_liveness(cfg: IrCfg) -> dict:
    """Does:    computes the borrow names LIVE just before each statement: read by it, or by a later
             statement on some path, before being re-bound or dropped.
    When:    find_loan_violations_full, when a CallCtx is supplied (the real build path).
    Expects: cfg: a method's IR CFG.
    Returns: {(block id, statement index): frozenset of names}; {} when the CFG binds no local `=@`.
             A block the backward pass does not reach has no entries.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from dataflow.run_backward propagates.

    The 2026-10-24 ruling (Brian): a loan ends at its LAST USE. Backward dataflow over the borrow
    names; loop back-edges are ordinary edges to the fixpoint.
    """
    from .dataflow import run_backward

    names: set = set()
    for b in cfg.blocks.values():
        for s in b.stmts:
            be = _borrow_expr(s)
            if be is not None:
                names.add(be[0])
    if not names:
        return {}

    def step(live: frozenset, s) -> frozenset:
        """Does:    moves liveness backward over one statement.
        When:    borrow_liveness's transfer, and its per-statement pass.
        Expects: live: the names live after the statement. s: the statement.
        Returns: the names live before it: live, minus the one it kills, plus the borrow names it
                 reads.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        k = _kills(s)
        out = set(live)
        if k is not None:
            out.discard(k)
        return frozenset(out | (_reads(s) & names))

    def transfer(out_state, block):
        """Does:    moves liveness backward over a whole block.
        When:    dataflow.run_backward, as the transfer function.
        Expects: out_state: the names live leaving the block. block: a CFG block.
        Returns: the names live entering it.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        live = out_state
        for s in reversed(block.stmts):
            live = step(live, s)
        return live

    ins = run_backward(
        cfg, bottom=frozenset, transfer=transfer, merge=lambda xs: frozenset().union(*xs)
    )
    out: dict = {}
    for bid, block in cfg.blocks.items():
        if bid not in ins:
            continue
        succs = [e.dst for e in cfg.successors(bid) if e.dst in ins]
        live = frozenset().union(*(ins[x] for x in succs)) if succs else frozenset()
        for i in range(len(block.stmts) - 1, -1, -1):
            live = step(live, block.stmts[i])
            out[(bid, i)] = live
    return out


def find_loan_violations(
    cfg: IrCfg, retaining: dict | None = None, mutators: frozenset = frozenset()
) -> tuple:
    """Does:    finds the E6048 and E6087 violations in one method's CFG, without the Stage-3
             verdicts.
    When:    diagnose_module_all.
    Expects: cfg: a method's IR CFG. retaining: the module's retention summary, or None. mutators:
             the module's mutator names.
    Returns: (loan_violations, retained_violations): `[(mutation_node, source_key)]` for E6048,
             unchanged; `[(mutation_node, source_key, holder)]` for E6087, the gh #191 case, empty
             unless `retaining` is supplied.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; it reports nothing itself, and an error from find_loan_violations_full
             propagates.

    E6048 half: a self-field / indexed mutation of a source that has a LIVE borrow. CROSS-BLOCK:
    the borrow may be `=@`'d in an earlier block; liveness flows on the release-aware loan
    dataflow (run_forward, union merge), released at the borrow's IrDrop scope-exit so a mutation
    after the scope ends does not fire (kills the `IF { REFERENCE r =@ .x } .x = 9` false
    positive). The gh #445 Stage-3 verdicts need a CallCtx; see find_loan_violations_full.
    """
    v, r, _n, _u = find_loan_violations_full(cfg, retaining, mutators, None)
    return v, r


def find_loan_violations_full(
    cfg: IrCfg,
    retaining: dict | None = None,
    mutators: frozenset = frozenset(),
    ctx: "CallCtx | None" = None,
) -> tuple:
    """Does:    finds every loan verdict in one method's CFG from one forward dataflow pass.
    When:    find_loan_violations (ctx None) and diagnose_module_full;
             tests/test_loan_flow_stage3.py.
    Expects: cfg: a method's IR CFG. retaining: the module's retention summary, or None. mutators:
             the module's mutator names. ctx: the CallCtx, or None.
    Returns: (loan_violations, retained_violations, call_violations, refusals). The first two
             are find_loan_violations'. call_violations, `[(node, source_key, reason)]` for
             E6048 (gh #445 Stage 3): a CALL mutation (MODIFY receiver / MUTABLE REFERENCE
             argument) of a place a live borrow points into, or ANY mutation that reaches a live
             DERIVED borrow. refusals, `[(node, reason)]` for E3046: a local `=@` whose source
             could not be followed to an owner. The last two are empty when ctx is None.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; it reports nothing itself (verify/driver.run_verify does), and an
             error from the dataflow or the Stage-3 readers propagates.

    The first two are computed exactly as before; the Stage-3 state rides beside them and never
    feeds their checks. With a CallCtx, last-use liveness (the 2026-10-24 ruling) filters which
    loans a mutation is checked against. A REBIND (`a =@ ...` on an already-live `a`) is checked
    with `a`'s own old borrow EXCLUDED: the statement overwrites `a`, so the old borrow it held is
    dead at the moment the call inside the rebind runs. Without that, the ordinary iteration idiom
    `a =@ it->next()` would invalidate its own previous value and fire on every loop.

    The RETAINED half rides the dataflow rather than a structural "is this key ever mutated in this
    body" test because it is order-sensitive: EIGHT kernel sites (Channel, Future, WorkerPool,
    WorkerPoolCore) initialise a field and THEN borrow it, and a structural test fires on every one
    of them.
    """
    out_states = run_forward(
        cfg,
        bottom=LoanState,
        transfer=lambda st, blk: _transfer_loans(st, blk, retaining, ctx),
        merge=merge_loans,
    )
    reachable = cfg.reachable_from_entry()
    violations: list = []
    retained_violations: list = []
    call_violations: list = []
    refusals: list = []
    # Last-use liveness (the 2026-10-24 ruling) — real-build path only; see the
    # banner above `borrow_liveness`.
    liveness = borrow_liveness(cfg) if ctx is not None else None
    for bid in reachable:
        block = cfg.blocks[bid]
        preds = [e.src for e in cfg.predecessors(bid) if e.src in reachable]
        if bid == cfg.entry or not preds:
            st = LoanState()
        else:
            st = merge_loans([out_states[p] for p in preds])
        # point-wise: check each mutation against the borrows live *before* it,
        # then apply the statement's own borrow/release effect.
        st = st.copy()
        for idx, stmt in enumerate(block.stmts):
            live = None if liveness is None else liveness.get((bid, idx), frozenset())
            m = _gap_mutation_key(stmt)
            if m is not None:
                mkey, kind = m
                # Fire once per mutation, naming the borrow it invalidates.
                hit = next(
                    (
                        ln
                        for nm, ln in st.loans.items()
                        if (live is None or nm in live) and _invalidates(mkey, kind, ln)
                    ),
                    None,
                )
                if hit is not None:
                    violations.append((stmt, hit))
            # gh #191 — the RETAINED half, checked against its own live set with
            # its own mutation shapes. Order-sensitivity is the whole reason this
            # rides the dataflow rather than a structural "is this key ever
            # mutated in this body" test: EIGHT kernel sites (Channel, Future,
            # WorkerPool, WorkerPoolCore) initialise a field and THEN borrow it,
            # and a structural test fires on every one of them.
            if st.retained and retaining is not None:
                rm = _retained_mutation_key(stmt, mutators)
                if rm is not None:
                    mkey, kind = rm
                    hold = next(
                        (
                            (h, ln)
                            for h, ln in st.retained.items()
                            if _invalidates_retained(mkey, kind, ln)
                        ),
                        None,
                    )
                    if hold is not None:
                        retained_violations.append((stmt, hold[1], hold[0]))
            if ctx is not None:
                _stage3_check(st, stmt, m, ctx, violations, call_violations, refusals, live)
            _apply_loan(st, stmt, retaining, ctx)
    return violations, retained_violations, call_violations, refusals


def _stage3_check(
    st: LoanState,
    stmt,
    gap,
    ctx: "CallCtx",
    violations: list,
    call_violations: list,
    refusals: list,
    live: "frozenset | None" = None,
) -> None:
    """Does:    computes the gh #445 Stage-3 verdicts for ONE statement, against the live set BEFORE
             it.
    When:    find_loan_violations_full, on each statement when a CallCtx is supplied.
    Expects: st: the loan state before the statement. stmt: the statement. gap: its
             _gap_mutation_key, or None. ctx: the CallCtx. violations: the E6048 list so far.
             call_violations, refusals: the lists it appends to. live: the last-use live names, or
             None for all.
    Returns: nothing.
    Mutates: refusals: at most one, for a local `=@` whose source cannot be followed.
             call_violations: at most one, for the first live borrow (other than the statement's own
             binding) that a call mutation or the gap mutation invalidates.
    Fails:   adds no call violation for a statement the E6048 half already reported, so a site is
             never reported twice.
    Errors:  none of its own; an error from _borrow_places or _call_mutations propagates.
    """
    be = _borrow_expr(stmt)
    own = be[0] if be is not None else None
    if be is not None and _borrow_places(be[1], ctx) is None:
        refusals.append(
            (
                stmt,
                f"the walk could not follow the reference `{own}` "
                f"to its owner, so nothing could prove that no "
                f"mutation frees what it points at",
            )
        )
    # A statement the old half already reported is not reported twice.
    already = bool(violations) and violations[-1][0] is stmt
    if already:
        return
    cm = _call_mutations(stmt, ctx)
    if cm:
        for name, ln in st.loans.items():
            if name == own or (live is not None and name not in live):
                continue
            for mkey, kind in cm:
                if _inside(ln, mkey) or (kind == _MUT_FIELD and ln == mkey):
                    call_violations.append(
                        (
                            stmt,
                            ln,
                            f"`{name}` borrows `{_disp(ln)}`, which this call may free or move",
                        )
                    )
                    return
    muts = list(cm)
    if gap is not None:
        muts.append(gap)
    if not muts:
        return
    for name, bases in st.derived.items():
        if name == own or (live is not None and name not in live):
            continue
        for base in bases:
            for mkey, kind in muts:
                if _invalidates_derived(mkey, kind, base, stmt):
                    call_violations.append(
                        (
                            stmt,
                            base,
                            f"`{name}` borrows into "
                            f"`{_disp(base)}`, which this "
                            f"statement may free or move",
                        )
                    )
                    return


def _disp(key: str) -> str:
    """Does:    renders a place key as the developer wrote it: `var:arr[#*]` -> `arr[...]`.
    When:    _stage3_check, building violation reasons.
    Expects: key: a place key.
    Returns: the key without its `var:` prefix, with `[#*]` shown as `[...]` and `[#` as `[`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    k = key[4:] if key.startswith("var:") else key
    return k.replace("[#*]", "[…]").replace("[#", "[")


def diagnose_module_loans(module: "IrModule", cfgs: dict | None = None) -> list:
    """Does:    lists the E6048 result over every INIT, method and cleanup body of a module,
             UNCHANGED.
    When:    tests/test_loan_flow.py and tests/test_safety_gates.py; no caller in the compiler.
    Expects: module: an IrModule. cfgs: the shared {MethodId: IrCfg} cache the verify driver builds
             ONCE and threads in, or None to build its own.
    Returns: a list of (class_id, method_name, mutation_node, source_key).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from diagnose_module_all propagates.

    Kept at its original signature deliberately. gh #191 added a second violation kind, and the
    reflex was to widen this to a tuple, which broke every caller for the benefit of one.
    diagnose_module_all returns both; this stays the stable name that `tests/test_loan_flow.py`,
    `tests/test_safety_gates.py` and any future E6048 caller can rely on. The `cfgs` cache is
    item #5.
    """
    return diagnose_module_all(module, cfgs)[0]


def diagnose_module_all(
    module: "IrModule", cfgs: dict | None = None, retaining: dict | None = None
) -> tuple:
    """Does:    lists both violation kinds over every member of a module from ONE dataflow pass.
    When:    diagnose_module_loans.
    Expects: module: an IrModule. cfgs: the shared CFG cache, or None to build one. retaining: the
             module's retention summary, or None.
    Returns: (loans, retained): `[(class_id, method_name, mutation_node, source_key)]` for E6048,
             and `[(class_id, method_name, mutation_node, source_key, holder)]` for E6087 (gh #191),
             empty unless `retaining` is supplied.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from CFG building or find_loan_violations propagates.

    One pass, not two: find_loan_violations walks the CFG once and checks both live sets at each
    statement. Splitting this into two entry points that each ran run_forward would double the
    dataflow over every method in the program, and compile speed is a graded axis. The cache is
    keyed by MethodId since Phase 3 (the tuple key collapsed overloads).
    """
    if cfgs is None:
        cfgs = build_module_ir_cfgs(module)
    mutators = module_mutator_names(module) if retaining else frozenset()
    out: list = []
    ret: list = []
    # Keyed by `MethodId` since Phase 3 (the tuple key collapsed overloads).
    for _mid, cfg in cfgs.items():
        cid, mname = _mid.owner, _mid.name
        loans, retained = find_loan_violations(cfg, retaining, mutators)
        for node, key in loans:
            out.append((cid, mname, node, key))
        for node, key, holder in retained:
            ret.append((cid, mname, node, key, holder))
    return out, ret


def build_call_ctx(module: "IrModule", deps=()) -> CallCtx:
    """Does:    builds the CallCtx for a module and its dependency modules (gh #445 Stage 3).
    When:    diagnose_module_full.
    Expects: module: the root IrModule. deps: the dependency IrModules in view.
    Returns: a new CallCtx: the reference walk's method summaries for the root and each dependency,
             the module name (`?` when it has none), every class's and interface's declarations, and
             each one's EXTENDS parent by base name.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from refwalk.cached_method_summaries propagates.

    DEPENDENCIES ARE READ TOO, and that is the point: module_mutator_names reads only the root's
    MODIFY methods, which is why the kernel's `Array.clear` was never a mutator. Here every class
    and interface the build can see contributes its declarations, so `is_modify` is read wherever
    the method was declared. The summaries are shared with the walk, so the table is built once per
    module per build. `Queue EXTENDS Stack[T]` arrives as `Stack<T>`; the base NAME identifies the
    declaring class.
    """
    from .refwalk import cached_method_summaries

    decls: dict = {}
    parents: dict = {}
    for m in (module, *deps):
        for host_field in ("classes", "interfaces"):
            for h in getattr(m, host_field, ()) or ():
                hid = getattr(h, "id", None)
                cn = getattr(hid, "name", None)
                if cn is None:
                    continue
                lst = decls.setdefault(cn, [])
                for d in getattr(h, "methods", ()) or ():
                    lst.append((hid, d))
                ex = getattr(h, "extends", None)
                nm = getattr(ex, "name", None) if ex is not None else None
                if nm and cn not in parents:
                    # `Queue EXTENDS Stack[T]` arrives as `Stack<T>` — the base
                    # NAME is what identifies the declaring class (refwalk's note).
                    parents[cn] = nm.split("<", 1)[0]
    return CallCtx(
        summaries=cached_method_summaries(module),
        deps={
            getattr(d, "name", f"dep{i}"): cached_method_summaries(d) for i, d in enumerate(deps)
        },
        module_name=getattr(module, "name", None) or "?",
        decls=decls,
        parents=parents,
    )


def diagnose_module_full(
    module: "IrModule", cfgs: dict | None = None, retaining: dict | None = None, deps=()
) -> tuple:
    """Does:    lists every loan verdict over every member of a module from ONE pass.
    When:    verify/driver.run_verify, which reports loans and calls as E6048, retained as E6087 and
             refusals as E3046 (fatal, so the build fails); tests/test_loan_flow_stage3.py.
    Expects: module: the root IrModule. cfgs: the shared CFG cache, or None to build one. retaining:
             the module's retention summary, or None. deps: the dependency IrModules the build has
             in view (`evir.deps`).
    Returns: (loans, retained, calls, refusals): loans and retained exactly diagnose_module_all's;
             calls `[(class_id, method_name, node, source_key, reason)]`, the gh #445 Stage-3
             verdicts (borrow through / mutation by a call); refusals `[(class_id, method_name,
             node, reason)]`, a `=@` the analysis could not follow to an owner.
    Mutates: ctx.pipes on the CallCtx it builds, set per member.
    Fails:   never.
    Errors:  none of its own; it reports nothing itself, and an error from the dataflow propagates.
    """
    from .ir_cfg import member_keys
    from .refwalk.origin import pipe_producers

    if cfgs is None:
        cfgs = build_module_ir_cfgs(module)
    mutators = module_mutator_names(module) if retaining else frozenset()
    ctx = build_call_ctx(module, tuple(deps or ()))
    bodies = {key: body for key, _n, body, _d in member_keys(module)}
    out: list = []
    ret: list = []
    calls: list = []
    refusals: list = []
    for _mid, cfg in cfgs.items():
        cid, mname = _mid.owner, _mid.name
        ctx.pipes = pipe_producers(bodies.get(_mid, ()) or ())
        loans, retained, cv, rf = find_loan_violations_full(cfg, retaining, mutators, ctx)
        for node, key in loans:
            out.append((cid, mname, node, key))
        for node, key, holder in retained:
            ret.append((cid, mname, node, key, holder))
        for node, key, why in cv:
            calls.append((cid, mname, node, key, why))
        for node, why in rf:
            refusals.append((cid, mname, node, why))
    return out, ret, calls, refusals
