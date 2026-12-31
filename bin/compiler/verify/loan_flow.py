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
#   ADDITIVE, no double-fire: reference_checker's Rule 3 keys a BARE-LOCAL
#   mutation LHS (`n = 5`) against a loan on that exact local, and MODIFY-method
#   calls. This pass fires on the shapes Rule 3 misses: a SELF-FIELD assignment
#   (`.f = x`) and an INDEXED assignment (`coll[#n] = x`) — the
#   `GAP_self_field_assign` / `GAP_index_assign` recall gaps in
#   tests/test_safety_gates.py — and a bare-local OWNER assignment (`arr := other`)
#   against a loan on a CELL of that owner, never on the owner itself (Rule 3's).
#   With a CallCtx it also judges borrows through a CALL and mutations BY a call.
#   The two provers never fire on the same site.
#
#   CROSS-BLOCK: a release-aware loan dataflow on the shared driver
#   (verify/dataflow.py, run_forward, union merge). A borrow is live from its `=@`
#   until its `IrDrop` scope-exit marker (build_ir's drop pass); a mutation of a
#   source with a live loan fires E6048 even when the borrow was `=@`'d in an
#   earlier block. The legacy entry points keep the lexical model (a REFERENCE
#   holds its borrow for its whole scope). The build path, `diagnose_module_full`,
#   applies the last-use ruling: a loan ends at its last read (see
#   "NON-LEXICAL borrows" below), with the `IrDrop` release as the upper bound —
#   a borrow in an inner scope is released at that scope's exit, so a mutation
#   after it does NOT fire (`IF { REFERENCE r =@ .x } .x = 9`).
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
from compiler.evir.shape_peel import peel as _peel  # see through shape transitions

if TYPE_CHECKING:
    from ..evir.module import IrModule


# ── source identity (IR analog of reference_checker._source_key:901) ─────────
def _source_key(expr) -> str | None:
    """Does:    builds the string key of the source storage location an expression names.
    When:    _loan_source_key (its fallback) and _gap_mutation_key; tests/test_loan_flow.py.
    Expects: expr: an IR expression; a guard, a proven cell and a shape transition are seen
             through.
    Returns: `var:<n>`, `self`, `self.<f>` for a bare self-field reference, `<base>.<f>` for a
             field, `<base>[#<n>]` for a constant index. The SAME key strings as the AST prover
             (reference_checker._source_key), so the loan model matches.
    Mutates: nothing.
    Fails:   returns None when the shape is not statically pinned: a dynamic index (the deliberate
             C4 residual) or any other expression.
    Errors:  never.
    """
    expr = ir.as_index(expr)  # a guard or a proven cell is the subscript's place
    expr = _peel(expr)  # see through reference-source / shape transitions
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
    Expects: expr: an IR expression; a guard, a proven cell and a shape transition are seen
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

    The N-D cell had no branch here, so an N-D cell borrow was invisible to the loan model,
    the whole reason the object-N-D borrow rule (I.J.i(q)) went unenforced.

    A borrow is tracked; whether a given mutation *matches* it is decided by `_invalidates`, which
    is where the conservatism lives.
    """
    expr = ir.as_index(expr)  # a guard or a proven cell is the subscript's place
    expr = _peel(expr)  # a borrow bound through a transition keys to its source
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
        # N-D cell `a[i, j]`. Without this branch an N-D cell borrow is invisible
        # to the loan model, and the object-N-D borrow rule (I.J.i(q)) goes
        # unenforced.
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
    Returns: (key, "cell") for a field assignment, whatever its root: `self.<name>.<chain>` for a
             self-field store, `var:<name>.<chain>` for one rooted at a local, a parameter or a
             REFERENCE local (`xl.h := …`, `t.y := …`, `mr.h := …`), and for an indexed assignment
             whose target keys; (`var:<name>`, "owner") for a bare-local assignment (`arr := other`
             / `arr = other`); None otherwise. A `=@` rebind is a borrow, not a mutation, and is
             excluded. The key is LITERAL: a store through a REFERENCE local is resolved to the
             place it writes by `_resolve_mutations`, against the live loan state.
    Mutates: nothing.
    Fails:   returns None for every other statement.
    Errors:  never.

    A self-field assignment and an indexed assignment are both CELL mutations: they overwrite one
    location and the storage stays put. A bare-local assignment is an OWNER mutation. It is not
    left to reference_checker: its Rule 3 only fires when the loan key is EXACTLY `var:arr`, and a
    cell borrow's key is `var:arr[#<n>]`, so the two never meet and the case would fall through
    both. That is the hole: assigning the array reallocates the buffer, and any live reference into
    a CELL of it dangles (I.J.i(q); ASan-confirmed). The disjointness is preserved deliberately:
    `_invalidates` fires an owner mutation only against a loan on a CELL of that owner, never
    against a loan on the owner itself, which is still Rule 3's.

    A field store rooted anywhere but SELF is the same CELL mutation as a self-field store (gh
    #730): `xl.h := CREATE B()` frees the old `xl.h` and everything it owns, exactly as `.h := …`
    does. Keyed only for SELF, a store rooted at an owning local, a parameter or a REFERENCE local
    was no mutation at all, so a live holder of `xl.h.y` read freed memory (I.I.v(d)). ONE rule:
    the key is `_source_key` of the crystallized LHS, so the root only chooses the prefix
    (`self.` / `var:`) and an indexed root keys as its cell. A dynamic index keys to None, the
    indexed store's C4 residual.
    """
    if isinstance(stmt, ir.IrAssign) and stmt.self_root and stmt.kind != ir.AssignKind.REFBIND:
        return ("self." + ".".join([stmt.name, *stmt.chain]), _MUT_CELL)
    if (
        isinstance(stmt, ir.IrAssign)
        and stmt.chain
        and isinstance(stmt.name, str)
        and stmt.kind != ir.AssignKind.REFBIND
    ):
        if stmt.lhs_chain is not None:
            # The crystallized LHS keys the place exactly, an indexed root included
            # (`arr[#0].f`); a dynamic index keys to None, as an indexed store does (C4).
            k = _source_key(stmt.lhs_chain)
            return None if k is None else (k, _MUT_CELL)
        root = "self." if stmt.binding == ir.Binding.SELF_FIELD else "var:"
        return (root + ".".join([stmt.name, *stmt.chain]), _MUT_CELL)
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
    borrow, so for this kind there is no twin to collide with, and the call shape is the one that
    matters most: `a->clear()` is exactly the mutation that strands a retained borrow. A structural
    mutator may reallocate the storage, so every borrow INTO it dies, and, unlike the `=@` case, so
    does a borrow OF it, because that borrow is held by an object that outlives the statement.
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
    Returns: for a cell mutation, True on the stored place itself and on every place below it
             (`_covers`); for an owner mutation, True for the owner itself and for any cell or field
             within it.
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
        return _covers(mkey, loan)
    return loan == mkey or loan.startswith(mkey + "[") or loan.startswith(mkey + ".")


def _invalidates(mkey: str, kind: str, loan: str) -> bool:
    """Does:    tests whether mutating a key, of a given kind, invalidates a live `=@` borrow of a
             loan key.
    When:    find_loan_violations_full, against each live loan.
    Expects: mkey: the mutated key. kind: "cell" or "owner". loan: the loan's key.
    Returns: CELL: True on the stored place itself and on every place below it (`_covers`). OWNER:
             True for a loan on a cell (`var:arr[...]`) or a field (`var:arr.f`) of it, never for a
             loan on the owner name itself.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    CELL covers the place and what is below it. Overwriting `arr[0]` invalidates a borrow of
    `arr[0]` and of anything inside it (`arr[0].f`), and nothing else; the buffer does not move, so
    a borrow of `arr[1]` survives.

    OWNER replaces the storage itself, so every borrow INTO it dies. A loan on the owner name itself
    (`var:arr`) is reference_checker Rule 3's case, and firing it here too would double-report.
    """
    if kind == _MUT_CELL:
        return _covers(mkey, loan)
    return loan.startswith(mkey + "[") or loan.startswith(mkey + ".")


def _covers(mkey: str, loan: str) -> bool:
    """Does:    tests whether a CELL store to a key reaches a loan: the loan is on the stored place
             or on any place below it.
    When:    _invalidates and _invalidates_retained, for a CELL mutation.
    Expects: mkey: the stored key. loan: a loan's key.
    Returns: True when the loan equals mkey or extends it by `.` or `[`; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A store frees the old value and everything it owns (gh #730, I.I.v(d)), so `xl.h := CREATE
    B()` reaches a holder of `xl.h.y` as surely as one of `xl.h`. A loan ABOVE the store (`mr`'s
    own borrow of `x.xx` when `mr.h` is written) is not reached: the object it names stays alive.
    This is the model's S1 release rule on keys (m3-checker-redesign.md §3.2).
    """
    return loan == mkey or _inside(loan, mkey)


# ── borrows through a CALL, and mutations BY a call ───────────────────────────
#
# THE RULE: memory-safe is the floor; a borrow the checker cannot trace
# must be REFUSED, never silently passed — "if it cannot be proven to be safe,
# reject and fail the build." Some good programs may be rejected.
#
# Without this half the loan model has TWO silent passes, and the four reproducers
# in `negatives/` (refFromMethodAcrossModify, refFromIteratorAcrossNext,
# borrowedElementAcrossClear, borrowedElementAcrossClearInLoop) each walk through
# one of them:
#
#   1. A borrow whose source is a CALL RESULT or a PIPE SLOT (`=@ box->get()`,
#      `=@ $=[0]` after `IF it->next()`) keys to None, and `_apply_loan` records a
#      loan only for a keyed source — so the borrow is invisible. Nothing can
#      ever invalidate it.
#   2. A MUTATION performed by a CALL (`arr->clear()`, `box->refresh()`, passing
#      `arr` to a MUTABLE REFERENCE parameter) is never keyed against a `=@` loan.
#      `_gap_mutation_key` keys assignments only; the call shape lives on the
#      RETAINED half alone, and a mutator set built only from the ROOT module
#      misses the kernel's `Array.clear`.
#
# The answer is a DERIVED borrow and a CALL MUTATION, both decided from facts the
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
#     recorded-as-nothing. The exceptions — a type-parameter receiver and a
#     FOREIGN call — have no implementation to follow YET and are not defects.
#
# KEPT DISJOINT FROM `reference_checker` Rule 3, which fires (fatally, in analyze —
# before verify ever runs) only when a mutation's key EQUALS a borrow's key. Every
# new firing here is a mutation of a place STRICTLY ENCLOSING, or strictly inside,
# the borrowed one — never equal — so the two provers still cannot meet on a site.
#
# The plain E6048 path (`_gap_mutation_key` × plain loans) stays separate: the
# call verdicts are computed beside it and returned separately, so
# `EV_LOANFLOW_REPORT_ONLY=1` can census exactly the call verdicts.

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
    """Everything the call half needs to read a call, gathered ONCE per build.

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
    #: `{(class, member_key): frozenset[ParamBind]}` — the binds each member makes into
    #: a parameter's REFERENCE field (retention_flow.param_bind_summary, gh #729).
    param_binds: dict = field(default_factory=dict)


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
    Returns: (keys, False) when `keys` is the one exact place (`var:arr[#<n>]`); (keys, True) when
             the borrow points somewhere INTO each of `keys`, the result of a call that borrows its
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
    expr = ir.as_index(expr)  # a guard or a proven cell is the subscript's place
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
# keyed through the receiver's SURFACE (`var:arr[#<n>]`) while a write-set is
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
    expr = ir.as_index(expr)  # a guard or a proven cell is the subscript's place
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
             store), which is an escape, not a local borrow, and a `=@` into a field of a local or
             a parameter (`x.r =@ b`), which binds the FIELD, not `x`: `x` becomes a holder of
             `b`'s place (_field_bind, gh #729).
    Errors:  never.
    """
    if isinstance(stmt, ir.IrLet) and stmt.kind == ir.AssignKind.REFBIND:
        return (stmt.name, _loan_source_key(stmt.init))
    if (
        isinstance(stmt, ir.IrAssign)
        and stmt.kind == ir.AssignKind.REFBIND
        and not stmt.self_root
        and not stmt.chain
    ):
        return (stmt.name, _loan_source_key(stmt.value))
    return None


def _field_bind(stmt):
    """Does:    reads a `=@` into a REFERENCE field of a local, a parameter or a REFERENCE local
             (`x.r =@ b`, `st.r =@ t`, any chain depth).
    When:    _apply_loan.
    Expects: stmt: one CFG statement.
    Returns: (holder key, source expression): the key of the bound field (`var:x.r`), literal,
             for _resolve_place to re-root.
    Mutates: nothing.
    Fails:   returns None for any other statement, a self-rooted `.f =@ src` included (the SELF
             holder is the retention summary's), and for a field the walk cannot key.
    Errors:  never.
    """
    if not (
        isinstance(stmt, ir.IrAssign)
        and stmt.kind == ir.AssignKind.REFBIND
        and not stmt.self_root
        and stmt.chain
        and isinstance(stmt.name, str)
    ):
        return None
    if stmt.lhs_chain is not None:
        key = _loan_source_key(stmt.lhs_chain)
    else:
        root = "self." if stmt.binding == ir.Binding.SELF_FIELD else "var:"
        key = root + ".".join([stmt.name, *stmt.chain])
    return None if key is None else (key, stmt.value)


# ── the loan/liveness lattice ────────────────────────────────────────────────
@dataclass
class LoanState:
    """Live borrows at a CFG point: `binding_name → source_key` it borrows. A
    borrow lives from its `=@` until its `IrDrop` scope-exit marker.

    `retained` is the SECOND kind: a borrow created by passing a named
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
    # `binding → (place key, …)` for a borrow whose exact cell is
    # NOT known: the result of a call that borrows its receiver / an argument, an
    # alias of such a borrow, or an element of one. Populated only when a
    # `CallCtx` is supplied, so every caller that does not pass one sees the old
    # two-dict state exactly. Released by the same `IrDrop` as the other kinds —
    # which is also what makes a per-iteration re-borrow in a loop clean: the drop
    # at the end of the body runs before the back edge.
    derived: dict = field(default_factory=dict)
    # `slot → (place key, …)` for a holder whose held place is NOT exact: a callee keeps
    # something at or below the place (gh #729). Invalidated as a derived borrow is.
    retained_deep: dict = field(default_factory=dict)
    # `binding → (place key, …)` for a REFERENCE local `=@`'d to DIFFERENT places on the
    # paths that join here: it names any of them (m3-checker-redesign.md S3, H3). `loans`
    # keeps one of them, as it always has; a holder bound to the local keeps them all.
    alts: dict = field(default_factory=dict)

    def copy(self) -> "LoanState":
        """Does:    copies the state, each of its dicts shallowly.
        When:    _transfer_loans and find_loan_violations_full, before applying statements.
        Expects: nothing.
        Returns: a new LoanState.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return LoanState(
            dict(self.loans),
            dict(self.retained),
            dict(self.derived),
            dict(self.retained_deep),
            dict(self.alts),
        )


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
    deep: dict = {}
    alts: dict = {}
    for s in states:
        out.update(s.loans)
        for k, v in s.retained.items():
            # A holder keeps what it was given on ANY path (gh #729): union, not last-wins.
            ret[k] = _union_keys(ret.get(k), v)
        for k, v in s.derived.items():
            # Union of bases: one path may have derived the binding from `a`,
            # another from `b`; live on either, so both bases hold it.
            der[k] = tuple(dict.fromkeys((*der.get(k, ()), *v)))
        for k, v in s.retained_deep.items():
            deep[k] = tuple(dict.fromkeys((*deep.get(k, ()), *v)))
        for k, v in s.loans.items():
            alts[k] = tuple(dict.fromkeys((*alts.get(k, ()), *s.alts.get(k, (v,)))))
    alts = {k: v for k, v in alts.items() if len(v) > 1}
    return LoanState(out, ret, der, deep, alts)


def _union_keys(a, b):
    """Does:    unions two retained values (a key, or a tuple of keys).
    When:    merge_loans and _keep.
    Expects: a: the value so far, or None. b: the value to add.
    Returns: b alone when a is None or equal to it; else a tuple of both's keys, in order.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if a is None or a == b:
        return b
    ka = a if isinstance(a, tuple) else (a,)
    kb = b if isinstance(b, tuple) else (b,)
    return tuple(dict.fromkeys((*ka, *kb)))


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

    Passed retaining=None (the standalone path) this is the plain `=@` model alone. `ctx`
    additionally records DERIVED borrows; passed
    None, nothing below the first branch changes. ONE drop releases every kind: the holder of a
    retained borrow is an ordinary local, so its scope exit is the borrow's end just as a REFERENCE
    binding's is. That is why the retained loan is keyed by the HOLDER and not by the callee or the
    source.
    """
    be = _borrow_binding(stmt)
    if be is not None:
        # `name` is about to move: what other holders reach THROUGH it is re-rooted at the
        # place it refers to now, before either half of the new binding lands (gh #738).
        _reroot_dependants(st, be[0])
    if ctx is not None:
        _apply_derived(st, stmt, ctx)
    b = be
    if b is not None and b[1] is not None:
        if _root_var(b[1]) == b[0]:
            # `r =@ r.next`: the source names r's OLD referent (gh #734).
            _rebind_below_self(st, b[0], b[1])
            return
        st.loans[b[0]] = b[1]
        st.alts.pop(b[0], None)
        return
    if isinstance(stmt, ir.IrDrop):
        # ONE drop releases both kinds: the holder of a retained borrow is an
        # ordinary local, so its scope exit is the borrow's end just as a
        # REFERENCE binding's is. That is why the retained loan is keyed by the
        # HOLDER and not by the callee or the source.
        st.loans.pop(stmt.var, None)
        st.derived.pop(stmt.var, None)
        st.alts.pop(stmt.var, None)
        _release_holder(st, stmt.var)
        return
    fb = _field_bind(stmt)
    if fb is not None:
        # `x.r =@ src`: the object at `x` keeps `src`'s place in its field `r` for as
        # long as it lives, exactly as `W x := CREATE W(src)` does (gh #729). The bind
        # REPLACES what that field kept before.
        _bind_field(st, fb[0], stmt.value, ctx)
    elif (
        isinstance(stmt, ir.IrAssign)
        and not stmt.self_root
        and not stmt.chain
        and isinstance(stmt.name, str)
        and stmt.kind != ir.AssignKind.REFBIND
        and stmt.binding != ir.Binding.SELF_FIELD
        and stmt.name not in st.loans
        and stmt.name not in st.derived
    ):
        # `x := …` replaces the object at `x` wholesale: the old one, and every
        # REFERENCE its fields kept, is gone (the over-strictness guard, gh #729).
        # Checked against the state BEFORE the statement, so the replacement itself
        # is still judged against what the old holder kept.
        _release_holder(st, stmt.name)
    else:
        fk = _field_store_key(stmt)
        if fk is not None:
            # `x.h := …` replaces the object at `x.h`: every REFERENCE it, and anything
            # below it, kept is gone with it (gh #732; checked before the statement).
            _release_place(st, fk)
    if ctx is not None and ctx.param_binds:
        _install_param_binds(st, stmt, ctx)
    _install_create_store(st, stmt, retaining, ctx)
    if retaining:
        deep: frozenset = getattr(retaining, "through_reference", frozenset())
        for holder, key, position in _retained_bindings(stmt, retaining):
            if holder and key:
                # A REFERENCE local handed to a holder that keeps it in a REFERENCE field
                # is itself a loan: the holder keeps what that local holds a REFERENCE
                # to, for as long as the holder lives.
                rv = _root_var(key)
                bases = [st.loans[rv]] if position in deep and rv in st.loans else []
                bases += list(st.derived.get(rv, ())) if position in deep else []
                st.retained[holder] = tuple(dict.fromkeys([key, *bases])) if bases else key


# How many steps below its root a self-rebound reference's place may be recorded exactly.
# A walk `WHILE … { c =@ c.next }` adds one `.next` per iteration; past this depth the
# place is kept as a DERIVED base (somewhere at or below the prefix), so the loop's
# dataflow reaches a fixed point.
_REBIND_DEPTH = 8


def _key_steps(key: str) -> list:
    """Does:    splits a place key into its root and the steps below it: `var:a.f[#0]` ->
             [`var:a`, `.f`, `[#0]`].
    When:    _rebind_below_self.
    Expects: key: a place key (an index step carries no `.` or `[` inside its brackets).
    Returns: the list of pieces; joined, they give the key back.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: list = []
    start = 0
    for i, ch in enumerate(key):
        if ch in ".[" and i > start:
            out.append(key[start:i])
            start = i
    out.append(key[start:])
    return out


def _rebind_below_self(st: LoanState, name: str, key: str) -> None:
    """Does:    records the loan of a REFERENCE local rebound to a place below itself
             (`cursor =@ cursor.next`), on the place it refers to AFTER the rebind (gh #734).
    When:    _apply_loan, for a local `=@` whose source key is rooted at the binding itself.
    Expects: st: the state BEFORE the rebind. name: the binding. key: the source's literal key,
             rooted at `name`.
    Returns: nothing.
    Mutates: st.loans / st.alts: the source re-rooted through every place `name` referred to
             before (`st.alts` after a join, else `st.loans`), exact; st.derived: a place past
             _REBIND_DEPTH steps, cut to that depth (a loop-carried walk).
    Fails:   records no exact loan when `name` had no exact place before (a REFERENCE
             parameter, a call result): the literal self-rooted key names no place, and the
             derived half (_apply_derived) carries what the old binding kept.
    Errors:  never.

    The literal key `var:cursor.next` named the place as WRITTEN, rooted at `cursor` itself; once
    `cursor` moves it described a place below the reference's own new referent, and a later
    `cursor.next := node` matched it exactly (a false E6048). Re-rooting is the same resolution
    _resolve_mutations and _apply_derived do, one hop, through the binding's OWN old place.
    """
    exact, wide = _reroot(st, name, key)
    st.loans.pop(name, None)
    st.alts.pop(name, None)
    if exact:
        st.loans[name] = exact[0]
        if len(exact) > 1:
            st.alts[name] = tuple(exact)
    if wide:
        st.derived[name] = tuple(dict.fromkeys((*st.derived.get(name, ()), *wide)))


def _reroot(st: LoanState, name: str, key: str) -> tuple:
    """Does:    re-roots a place key written through REFERENCE local `name` at the place(s) `name`
             refers to NOW, one hop: `var:c.next` with `c =@ head` -> `var:head.next`.
    When:    _rebind_below_self (the binding's own key) and _reroot_dependants (another holder's
             key), both against the state BEFORE `name` is rebound.
    Expects: st: the state before the rebind. name: the REFERENCE local. key: a key rooted at it.
    Returns: (exact, wide): the re-rooted keys at most _REBIND_DEPTH steps below their root, and
             the rest cut to that depth (to be kept as DERIVED bases), each de-duplicated in order.
             Both empty when `name` has no exact place (a REFERENCE parameter, a call result).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    rest = key[len("var:") + len(name) :]
    prior = st.alts.get(name) or ((st.loans[name],) if name in st.loans else ())
    exact: list = []
    wide: list = []
    for p in dict.fromkeys(p + rest for p in prior):
        steps = _key_steps(p)
        if len(steps) - 1 <= _REBIND_DEPTH:
            exact.append(p)
        else:
            wide.append("".join(steps[: _REBIND_DEPTH + 1]))
    return exact, list(dict.fromkeys(wide))


def _reroot_dependants(st: LoanState, name: str) -> None:
    """Does:    before REFERENCE local `name` is rebound, re-roots every OTHER entry whose key is
             written through it at the place `name` refers to now (gh #738).
    When:    _apply_loan, on any local `=@` to `name`, before the new binding (and its derived
             half) is applied.
    Expects: st: the state before the rebind. name: the binding about to move.
    Returns: nothing.
    Mutates: st.loans / st.alts: another binding's exact keys rooted at `name`, re-rooted
             (_reroot); one past _REBIND_DEPTH moves to its st.derived. st.derived and
             st.retained_deep: bases rooted at `name`, re-rooted, plus `name`'s own derived
             bases. st.retained: holder keys rooted at `name`, re-rooted; past the depth they
             move to st.retained_deep.
    Fails:   an exact key through a `name` with no exact place is dropped, never kept literal
             (gh #734's choice): what it named is carried by the holder's derived half, which
             _apply_derived seeded from `name`'s bases when the borrow was taken.
    Errors:  never.

    `keep =@ c.next` records `var:c.next`; once `c =@ c.next` (or `c =@ other`) moves `c`, that
    literal names a different place, and a store freeing what `keep` refers to no longer meets
    its exact key. Re-rooted first, `keep` holds `var:head.next` whatever `c` does next.
    """

    def through(k: str) -> bool:
        return _root_var(k) == name

    for b in [b for b in st.loans if b != name]:
        keys = st.alts.get(b) or (st.loans[b],)
        if not any(through(k) for k in keys):
            continue
        exact: list = []
        wide: list = []
        for k in keys:
            if through(k):
                e, w = _reroot(st, name, k)
                exact += e
                wide += w
            else:
                exact.append(k)
        exact = list(dict.fromkeys(exact))
        st.loans.pop(b)
        st.alts.pop(b, None)
        if exact:
            st.loans[b] = exact[0]
            if len(exact) > 1:
                st.alts[b] = tuple(exact)
        if wide:
            st.derived[b] = tuple(dict.fromkeys((*st.derived.get(b, ()), *wide)))
    fallback = tuple(st.derived.get(name, ()))
    for d in (st.derived, st.retained_deep):
        for b, bases in list(d.items()):
            if b == name or not any(through(k) for k in bases):
                continue
            out: list = []
            for k in bases:
                if through(k):
                    e, w = _reroot(st, name, k)
                    out += [*e, *w, *fallback]
                else:
                    out.append(k)
            if out:
                d[b] = tuple(dict.fromkeys(out))
            else:
                del d[b]
    for slot, v in list(st.retained.items()):
        keys = v if isinstance(v, tuple) else (v,)
        if not any(through(k) for k in keys):
            continue
        kept: list = []
        deep: list = []
        for k in keys:
            if through(k):
                e, w = _reroot(st, name, k)
                kept += e
                deep += w
            else:
                kept.append(k)
        kept = list(dict.fromkeys(kept))
        del st.retained[slot]
        if kept:
            st.retained[slot] = kept[0] if len(kept) == 1 else tuple(kept)
        if deep:
            st.retained_deep[slot] = tuple(dict.fromkeys((*st.retained_deep.get(slot, ()), *deep)))


def _slot_root(slot: str) -> str:
    """Does:    names the local a holder slot lives in: `w.r` -> `w`.
    When:    _release_holder.
    Expects: slot: a key of LoanState.retained / retained_deep (a holder name, or a place key
             without its `var:` prefix).
    Returns: the text before the first `.` or `[`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for i, ch in enumerate(slot):
        if ch in ".[":
            return slot[:i]
    return slot


def _release_holder(st: LoanState, name: str) -> None:
    """Does:    ends every holder entry that lives in a local: the local is dropped or replaced.
    When:    _apply_loan, on an IrDrop and on a wholesale `name := …`.
    Expects: st: the state. name: the local.
    Returns: nothing.
    Mutates: st.retained and st.retained_deep: every slot rooted at `name` is removed.
    Fails:   never.
    Errors:  never.
    """
    for d in (st.retained, st.retained_deep):
        for slot in [k for k in d if _slot_root(k) == name]:
            del d[slot]


def _resolve_place(st: LoanState, key: str, depth: int = 0, stack: frozenset = frozenset()) -> list:
    """Does:    resolves a place key through the REFERENCE locals it is rooted at, to every place
             it may name.
    When:    _bind_field and _install_param_binds, for a holder's place and a source's.
    Expects: st: the loan state before the statement. key: a literal place key.
    Returns: a list of (key, exact): the key re-rooted through `st.loans` (every place of
             `st.alts` after a join), hop by hop; a binding whose borrow is only DERIVED gives its
             bases, inexact. The literal key alone when it is not rooted at a REFERENCE local.
    Mutates: nothing.
    Fails:   never: a loop or a chain past _PLACE_DEPTH stops at the key reached.
    Errors:  never.

    The same re-rooting `_resolve_mutations` does for the mutation side, so the held place and
    the written place meet on one vocabulary (m3-checker-redesign.md S4: a keeper is storage).
    """
    rv = _root_var(key)
    if rv is None or depth > _PLACE_DEPTH or rv in stack:
        return [(key, True)]
    rest = key[len("var:") + len(rv) :]
    bases = st.alts.get(rv) or ((st.loans[rv],) if rv in st.loans else ())
    out: list = []
    for b in bases:
        out.extend(_resolve_place(st, b + rest, depth + 1, stack | {rv}))
    if rv in st.derived:
        out.extend((b, False) for b in st.derived[rv])
        if not bases:
            out.append((key, True))
    return list(dict.fromkeys(out)) or [(key, True)]


def _source_places(st: LoanState, expr, ctx: "CallCtx | None", path: str = "") -> list:
    """Does:    lists the places a holder keeps when it is given `expr` (plus a callee's `path`).
    When:    _bind_field and _install_param_binds.
    Expects: st: the loan state. expr: the source expression; None stands for SELF. ctx: the
             CallCtx, or None. path: a key suffix below the source.
    Returns: a list of (key, exact); empty for a temporary (E3021's case) or a source nothing
             can follow.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from _borrow_places propagates.
    """
    key = "self" if expr is None else _loan_source_key(expr)
    if key is not None:
        return _resolve_place(st, key + path)
    if ctx is None:
        return []
    r = _borrow_places(expr, ctx)
    if r is None or not r[0]:
        return []
    keys, derived = r
    out: list = []
    for k in keys:
        out.extend((p, False) if derived or path else (p, ex) for p, ex in _resolve_place(st, k))
    return out


def _keep(st: LoanState, slot: str, places: list, replace: bool) -> None:
    """Does:    records the places a holder slot keeps.
    When:    _bind_field (replacing) and _install_param_binds (adding).
    Expects: st: the state. slot: the holder slot (`x.r`). places: (key, exact) pairs.
             replace: True when the bind overwrites the field, so what it kept before ends.
    Returns: nothing.
    Mutates: st.retained (exact places) and st.retained_deep (inexact ones) at `slot`.
    Fails:   records nothing for no places (and, replacing, still ends the old entry).
    Errors:  never.
    """
    if replace:
        st.retained.pop(slot, None)
        st.retained_deep.pop(slot, None)
    exact = tuple(dict.fromkeys(k for k, ex in places if ex))
    deep = tuple(dict.fromkeys(k for k, ex in places if not ex))
    if exact:
        st.retained[slot] = _union_keys(st.retained.get(slot), exact)
    if deep:
        st.retained_deep[slot] = tuple(dict.fromkeys((*st.retained_deep.get(slot, ()), *deep)))


def _holder_slots(st: LoanState, key: str) -> list:
    """Does:    names the slots a holder place lives in, resolved through REFERENCE locals.
    When:    _bind_field and _install_param_binds.
    Expects: st: the loan state. key: the holder's literal place key (`var:mr.r`).
    Returns: a list of slots: the resolved key without its `var:` prefix (`w.r` for `mr =@ w`);
             a place reached only through a DERIVED borrow is prefixed `?`, so no drop ends it
             (its owner is not known).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = []
    for k, exact in _resolve_place(st, key):
        slot = k[len("var:") :] if k.startswith("var:") else k
        out.append(slot if exact else "?" + slot)
    return list(dict.fromkeys(out))


def _bind_field(st: LoanState, holder_key: str, src, ctx: "CallCtx | None") -> None:
    """Does:    records `x.r =@ src`: the object at `x` keeps `src`'s place in `r`.
    When:    _apply_loan.
    Expects: st: the state. holder_key: the bound field's literal key. src: the source
             expression. ctx: the CallCtx, or None.
    Returns: nothing.
    Mutates: st.retained / st.retained_deep at the holder's slot, replacing what it kept.
    Fails:   never.
    Errors:  none of its own.
    """
    places = _source_places(st, src, ctx)
    slots = _holder_slots(st, holder_key)
    for slot in slots:
        # A holder that resolves to ONE place is rebound there; two (after a join) may each
        # still keep their old reference, so neither is cleared.
        _keep(st, slot, places, replace=len(slots) == 1)


def _install_param_binds(st: LoanState, stmt, ctx: "CallCtx") -> None:
    """Does:    installs, at a call or CREATE, the holder entries its callee's binds into a
             parameter's REFERENCE field make (gh #729; m3-checker-redesign.md §3.4).
    When:    _apply_loan, after the statement's own effects, when the CallCtx has a summary.
    Expects: st: the state. stmt: one CFG statement. ctx: the CallCtx.
    Returns: nothing.
    Mutates: st.retained / st.retained_deep: the holder argument's place keeps the source
             argument's place, below it by the callee's path. Added, never replacing: a
             summary is an over-approximation.
    Fails:   installs nothing for a temporary holder (it dies with the statement) or source.
    Errors:  none of its own; an error from the summary readers propagates.

    Installed with the statement's own effects, so the call's exceptional successor carries
    them too: the CFG splits AFTER a statement that may throw (ir_cfg), which is the run's
    order, the callee bound before it could PANIC (I.I.v(d), S2).
    """
    from .retention_flow import collect_param_bind_sites_in

    for site in collect_param_bind_sites_in(stmt, ctx.param_binds):
        hkey = "self" if site.holder is None else _loan_source_key(site.holder)
        if hkey is None:
            continue
        places = _source_places(st, site.source, ctx, site.source_path)
        if not site.exact:
            places = [(k, False) for k, _ex in places]
        if not places:
            continue
        for slot in _holder_slots(st, hkey + site.holder_path):
            _keep(st, slot, places, replace=False)


def _field_store_key(stmt) -> str | None:
    """Does:    keys the place a store into a field or a cell replaces (`x.h := …`, `.h := …`,
             `mr.h := …`, `arr[#0] := …`), literally, as the store's own mutation keys it.
    When:    _apply_loan (to end the old object's holders) and _create_store.
    Expects: stmt: one CFG statement.
    Returns: the key; None for a `=@`, a bare-local store, or anything else.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not isinstance(stmt, (ir.IrAssign, ir.IrIndexAssign)) or stmt.kind == ir.AssignKind.REFBIND:
        return None
    m = _gap_mutation_key(stmt)
    return m[0] if m is not None and m[1] == _MUT_CELL else None


def _create_store(stmt):
    """Does:    reads a store whose value is a CREATE: `P := CREATE C(args)` with P a field or a
             cell (form 41 of m3-checker-redesign.md §3.5).
    When:    _install_create_store.
    Expects: stmt: one CFG statement.
    Returns: (P's literal key, the IrCreate); None for any other statement.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    key = _field_store_key(stmt)
    if key is None:
        return None
    val = _peel(getattr(stmt, "value", None))
    return (key, val) if isinstance(val, ir.IrCreate) else None


def _release_place(st: LoanState, key: str) -> None:
    """Does:    ends every holder entry that lives in the object a field store replaces: the
             slot at the stored place and every slot below it.
    When:    _apply_loan, on a store into a field or a cell.
    Expects: st: the state. key: the stored place's literal key.
    Returns: nothing.
    Mutates: st.retained and st.retained_deep.
    Fails:   releases nothing when the place resolves to more than one slot (after a join either
             may still hold the old object), as _bind_field replaces only a single slot.
    Errors:  never.
    """
    slots = _holder_slots(st, key)
    if len(slots) != 1:
        return
    s = slots[0]
    for d in (st.retained, st.retained_deep):
        for k in [k for k in d if k == s or k.startswith(s + ".") or k.startswith(s + "[")]:
            del d[k]


def _install_create_store(
    st: LoanState, stmt, retaining: dict | None, ctx: "CallCtx | None"
) -> None:
    """Does:    installs what the object a `P := CREATE C(args)` builds keeps, as holder entries on
             P's slot (gh #732; m3-checker-redesign.md §2.3 defect 4, §3.5 form 41).
    When:    find_loan_violations_full BEFORE the store's own mutation is checked, and _apply_loan
             after the old object's entries are released.
    Expects: st: the state. stmt: one CFG statement. retaining: the retention summary, or None.
             ctx: the CallCtx, or None.
    Returns: nothing.
    Mutates: st.retained / st.retained_deep: P's slot keeps each kept argument's place, resolved
             through REFERENCE locals; with a CallCtx, the INIT's binds into its other arguments
             too (_install_param_binds, add-only, so installing again later is a no-op).
    Fails:   does nothing for a statement that is not a CREATE stored into a field or a cell, or
             a CREATE whose INIT keeps no argument.
    Errors:  none of its own.

    The INIT runs before the store frees the old value at P, so its binds are live when the store
    is checked: `x.h := CREATE B3(x.h.y)` frees the place the new object keeps (E6087), while
    `x.h := CREATE B3(o.y)` keeps `o.y` for as long as `x.h` holds that object.
    """
    cs = _create_store(stmt)
    if cs is None:
        return
    key, node = cs
    if ctx is not None and ctx.param_binds:
        _install_param_binds(st, stmt, ctx)
    if not retaining:
        return
    from .retention_flow import _call_lookup

    got, args, _recv, _on_self = _call_lookup(node, retaining)
    places: list = []
    for j in sorted(got or ()):
        if j < len(args):
            places.extend(_source_places(st, args[j], ctx))
    if not places:
        return
    for slot in _holder_slots(st, key):
        _keep(st, slot, places, replace=False)


def _retained_bindings(stmt, retaining: dict) -> list:
    """Does:    lists (holder name, source key, (callee, index)) for every retaining call in a
             statement.
    When:    _apply_loan, when a retaining summary is supplied.
    Expects: stmt: one CFG statement. retaining: the module's retention summary.
    Returns: a list of triples from retention_flow.collect_retain_sites_in; empty when there
             are none.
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
        out.append((site.holder, site.source_key, (site.callee, site.arg_index)))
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
    """Does:    reads the local a `var:` key is rooted at: `var:a.f[#<n>]` -> `a`.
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


def _resolve_mutations(st: LoanState, m) -> list:
    """Does:    resolves a mutation's LITERAL key through the REFERENCE locals it is rooted at.
    When:    find_loan_violations_full, on the gap and retained mutation keys of each statement.
    Expects: st: the loan state before the statement. m: a (key, kind) pair from
             _gap_mutation_key or _retained_mutation_key, or None.
    Returns: a list of (key, kind): empty for None; else the literal key first, then, for each
             REFERENCE local the key is rooted at, the key re-rooted at the place that local
             borrows (`mr.h` with `mr =@ x.xx` -> `x.xx.h`), followed hop by hop.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The mutation side resolves through the same alias map the reference side does: `st.loans`,
    rooted by `_root_var`, which `_apply_derived` consults to give an alias the places of the
    REFERENCE local it is rooted at. Without it a store `mr.h := …` keys only `var:mr.h` and never
    meets a holder of `x.xx.h.y` (gh #730; m3-checker-redesign.md §2.3, defect 2). A key with no
    path below its root (`mr := …`) is a store to the binding itself and is not resolved: owner
    semantics for a bare-local store are unchanged. A binding whose borrow is only DERIVED (a call
    result) has no exact place to re-root at and is not resolved here.
    """
    if m is None:
        return []
    key, kind = m
    out = [m]
    seen: set = set()
    for _ in range(_PLACE_DEPTH):
        rv = _root_var(key)
        if rv is None or rv in seen or rv not in st.loans:
            break
        rest = key[len("var:") + len(rv) :]
        if not rest:
            break
        seen.add(rv)
        key = st.loans[rv] + rest
        out.append((key, kind))
    return out


def _written_through(gaps: list) -> frozenset:
    """Does:    names the bindings a resolved mutation writes THROUGH: the root of each of its keys
             that has a path below the root.
    When:    _stage3_check, to spare those bindings' own DERIVED borrows.
    Expects: gaps: _resolve_mutations' list.
    Returns: a frozenset of local names; empty when no key has a path (`mr := …`).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A store `mr.h := …` writes strictly below the place `mr` refers to, so `mr`'s own borrow is
    never what it frees: the object `mr` names stays alive (S1, m3-checker-redesign.md §3.2). The
    reference side skips the same binding (`rv == name` in `_apply_derived`). A derived base is
    "somewhere at or below" a place, so a `:=` written through the binding lands inside its own
    base and `_invalidates_derived` would fire on it: the walk `WHILE … { cursor =@ cursor.next }`
    keeps cursor past _REBIND_DEPTH as a derived base, and a later `cursor.next := node` writes
    inside it (kernel LinkedList.append). An alias `a =@ x.f` of a live `x =@ o.p` inherits
    `o.p` as a derived base the same way. The exact-loan half no longer needs it (gh #734:
    a self-rebind's loan is re-rooted, never the literal `var:cursor.next`).
    """
    out = set()
    for key, _kind in gaps:
        rv = _root_var(key)
        if rv is not None and len(key) > len("var:") + len(rv):
            out.add(rv)
    return frozenset(out)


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
    prior = st.derived.pop(name, ())
    r = _borrow_places(src, ctx)
    if r is None or not r[0]:
        return
    keys, derived = r
    bases: list = list(keys) if derived else []
    for k in keys:
        rv = _root_var(k)
        if rv is None:
            continue
        if rv == name:
            # `r =@ r.next`: below whatever r borrowed into before (gh #734); its exact
            # place is re-rooted by _rebind_below_self.
            bases.extend(prior)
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
# ── NON-LEXICAL borrows: a loan ends at its LAST USE ──────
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

    THE RULE: a loan ends at its LAST USE. Backward dataflow over the borrow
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
    """Does:    finds the E6048 and E6087 violations in one method's CFG, without the call
             verdicts.
    When:    diagnose_module_all.
    Expects: cfg: a method's IR CFG. retaining: the module's retention summary, or None. mutators:
             the module's mutator names.
    Returns: (loan_violations, retained_violations): `[(mutation_node, source_key)]` for E6048,
             unchanged; `[(mutation_node, source_key, holder)]` for E6087, the retained-borrow case,
             empty unless `retaining` is supplied.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; it reports nothing itself, and an error from find_loan_violations_full
             propagates.

    E6048 half: a self-field / indexed mutation of a source that has a LIVE borrow. CROSS-BLOCK:
    the borrow may be `=@`'d in an earlier block; liveness flows on the release-aware loan
    dataflow (run_forward, union merge), released at the borrow's IrDrop scope-exit so a mutation
    after the scope ends does not fire (kills the `IF { REFERENCE r =@ .x } .x = 9` false
    positive). The call verdicts need a CallCtx; see find_loan_violations_full.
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
             E6048: a CALL mutation (MODIFY receiver / MUTABLE REFERENCE
             argument) of a place a live borrow points into, or ANY mutation that reaches a live
             DERIVED borrow. refusals, `[(node, reason)]` for E3046: a local `=@` whose source
             could not be followed to an owner. The last two are empty when ctx is None.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; it reports nothing itself (verify/driver.run_verify does), and an
             error from the dataflow or the call readers propagates.

    The first two are computed as find_loan_violations computes them; the call state rides
    beside them and never feeds their checks. With a CallCtx, last-use liveness filters which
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
    # Last-use liveness — real-build path only; see the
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
            gaps = _resolve_mutations(st, m)
            if gaps:
                # Fire once per mutation, naming the borrow it invalidates.
                # DEAD-CANDIDATE 2026-12-17 — the self-rooted loan key it worked around is fixed
                # (gh #734); remove after a clean full-suite run. An exact loan is now never
                # rooted at its own binding, and a store below a loan never reaches it (_covers),
                # so sparing the written-through binding here changes no verdict. The derived
                # half (_stage3_check) still needs it.
                #     through = _written_through(gaps)
                hit = next(
                    (
                        ln
                        for mkey, kind in gaps
                        for nm, ln in st.loans.items()
                        if (live is None or nm in live)
                        # DEAD-CANDIDATE 2026-12-17 (gh #734), see above:
                        #     and nm not in through
                        and _invalidates(mkey, kind, ln)
                    ),
                    None,
                )
                if hit is not None:
                    violations.append((stmt, hit))
            # The RETAINED half, checked against its own live set with
            # its own mutation shapes. Order-sensitivity is the whole reason this
            # rides the dataflow rather than a structural "is this key ever
            # mutated in this body" test: EIGHT kernel sites (Channel, Future,
            # WorkerPool, WorkerPoolCore) initialise a field and THEN borrow it,
            # and a structural test fires on every one of them.
            # A CREATE stored into a field runs its INIT before the store frees the old
            # value: install what the new object keeps first, so the store's own release
            # is checked against it (gh #732, m3-checker-redesign.md §3.5 form 41).
            _install_create_store(st, stmt, retaining, ctx)
            if (st.retained or st.retained_deep) and retaining is not None:
                rms = _resolve_mutations(st, _retained_mutation_key(stmt, mutators))
                if rms:
                    hold = next(
                        (
                            (h, ln)
                            for mkey, kind in rms
                            for h, lns in st.retained.items()
                            for ln in (lns if isinstance(lns, tuple) else (lns,))
                            if _invalidates_retained(mkey, kind, ln)
                        ),
                        None,
                    )
                    if hold is None:
                        # A holder of a place it keeps SOMEWHERE at or below a key (a
                        # callee's inexact summary) is reached as a derived borrow is.
                        hold = next(
                            (
                                (h, ln)
                                for mkey, kind in rms
                                for h, lns in st.retained_deep.items()
                                for ln in lns
                                if _invalidates_derived(mkey, kind, ln, stmt)
                            ),
                            None,
                        )
                    if hold is not None:
                        retained_violations.append((stmt, hold[1], hold[0].lstrip("?")))
            if ctx is not None:
                _stage3_check(st, stmt, gaps, ctx, violations, call_violations, refusals, live)
            _apply_loan(st, stmt, retaining, ctx)
    return violations, retained_violations, call_violations, refusals


def _stage3_check(
    st: LoanState,
    stmt,
    gaps: list,
    ctx: "CallCtx",
    violations: list,
    call_violations: list,
    refusals: list,
    live: "frozenset | None" = None,
) -> None:
    """Does:    computes the call verdicts for ONE statement, against the live set BEFORE it.
    When:    find_loan_violations_full, on each statement when a CallCtx is supplied.
    Expects: st: the loan state before the statement. stmt: the statement. gaps: its
             _gap_mutation_key resolved by _resolve_mutations (empty when it mutates nothing). ctx: the CallCtx. violations: the E6048 list so far.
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
    muts.extend(gaps)
    if not muts:
        return
    through = _written_through(gaps)
    for name, bases in st.derived.items():
        if name == own or name in through or (live is not None and name not in live):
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

    Kept at its original signature deliberately. Retained borrows are a second violation kind,
    and widening this to a tuple would break every caller for the benefit of one.
    diagnose_module_all returns both; this stays the stable name that `tests/test_loan_flow.py`,
    `tests/test_safety_gates.py` and any future E6048 caller can rely on.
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
             and `[(class_id, method_name, mutation_node, source_key, holder)]` for E6087,
             empty unless `retaining` is supplied.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from CFG building or find_loan_violations propagates.

    One pass, not two: find_loan_violations walks the CFG once and checks both live sets at each
    statement. Splitting this into two entry points that each ran run_forward would double the
    dataflow over every method in the program, and compile speed is a graded axis. The cache is
    keyed by MethodId (a name tuple would collapse overloads).
    """
    if cfgs is None:
        cfgs = build_module_ir_cfgs(module)
    mutators = module_mutator_names(module) if retaining else frozenset()
    out: list = []
    ret: list = []
    # Keyed by `MethodId` (a name tuple would collapse overloads).
    for _mid, cfg in cfgs.items():
        cid, mname = _mid.owner, _mid.name
        loans, retained = find_loan_violations(cfg, retaining, mutators)
        for node, key in loans:
            out.append((cid, mname, node, key))
        for node, key, holder in retained:
            ret.append((cid, mname, node, key, holder))
    return out, ret


def build_call_ctx(module: "IrModule", deps=()) -> CallCtx:
    """Does:    builds the CallCtx for a module and its dependency modules.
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
    from .retention_flow import param_bind_summary

    return CallCtx(
        param_binds=param_bind_summary((module, *deps)),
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
             calls `[(class_id, method_name, node, source_key, reason)]`, the call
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
