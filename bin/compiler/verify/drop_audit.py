# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/drop_audit.py — the corpus instrument for IrDrop placement.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.drop_audit
#
# WHY THIS EXISTS. The C++ backend renders every IrDrop as a `// IrDrop <name>`
# comment (`cxx_emit/emitter/stmt_return._s_IrDrop`) and relies on clang's RAII, so
# the emitted C++ is correct no matter what the drop set says. Smokes, negatives
# and the battery therefore stay green through ANY drop defect — a missing drop, a
# doubled drop, a drop of a moved-out local — and golden shows it only as a moved
# comment. Under LLVM there are no destructors and the
# backend owes every one of them, so a frame that emits `ret` without its drops
# LEAKS and a frame that drops twice is a double free.
#
# This is the only instrument that can see that class of defect over the whole
# corpus. Modelled on `analyze/cfg_crosscheck.py` — env-gated, RECORDS ONLY, never
# raises, never alters emit. The aggregator turns the sharded ledger into
# {signature: count} and the harness ratchets it against a banked baseline.
#
# Records rather than gates, deliberately and for now: banked against CURRENT
# behaviour it is the BEFORE picture, so the exit-precision step that follows
# succeeds exactly when the "missing drop on an early-exit path" signature reaches
# zero. A gate that starts red teaches nothing.
# ─────────────────────────────────────────────────────────────────────────────
"""The IrDrop placement ledger: an env-gated corpus instrument that records, never raises."""

from __future__ import annotations

import json
import os

from ..evir import nodes as ir
from ..common.arg_op_effects import ArgOpEffect, arg_op_effect
from ..evir.shape_queries import is_owning_handle, moved_source_name


def _sink() -> str:
    """Does:    reads the ledger path the audit appends to.
    When:    audit_module, first, to decide whether to run at all.
    Expects: nothing.
    Returns: the value of `$EV_DROP_AUDIT`, or "" when it is unset.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return os.environ.get("EV_DROP_AUDIT", "")


def _kind_of(let) -> str:
    """Does:    classifies how a binding earns its drop: the two jobs
             drop_insertion._droppable serves.
    When:    _exit_gaps, deciding which lets are live; _record, labelling each row's binding
             and choosing which never-dropped lets to report.
    Expects: let: an IrLet.
    Returns: "borrow" for a `=@` binding; `owning:<KIND>` for an owning handle; `other:<KIND>`
             otherwise, with "?" when the type has no kind.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from shape_queries.is_owning_handle propagates.
    """
    if getattr(let, "kind", None) == ir.AssignKind.REFBIND:
        return "borrow"
    t = getattr(let, "type", None)
    k = getattr(getattr(t, "kind", None), "name", "?")
    return f"owning:{k}" if is_owning_handle(t) else f"other:{k}"


def _scan(stmts, lets: dict, drops: list) -> None:
    """Does:    collects the droppable IrLets and the IrDrops of one body, recursing through
             every nested-scope carrier and every lambda block body.
    When:    _record, once per body; _scan_lambdas, for a lambda's block body.
    Expects: stmts: a statement tuple, or None. lets: the name-to-IrLet map being filled.
             drops: the IrDrop list being filled.
    Returns: nothing.
    Mutates: lets: the FIRST IrLet of each name. drops: every IrDrop, in walk order.
    Fails:   a method-body CONSTANT let is not collected: it owes no drop.
    Errors:  never.

    Flat by design: this counts and pairs, it does not reason about paths — that is what the
    CFG half is for.
    """
    for s in stmts or ():
        # A method-body CONSTANT lowers to `static constexpr` storage, never a
        # heap value, so no drop is owed and none is placed. Counting it reported
        # `CONSTANT int32[] PRIMES = [2, 3, 5]` as a never-dropped LEAK.
        if isinstance(s, ir.IrLet) and not getattr(s, "is_constant", False):
            lets.setdefault(s.name, s)
        elif isinstance(s, ir.IrDrop):
            drops.append(s)
        for attr in ("body", "then_body", "else_body", "finally_body", "default_body", "cleanup"):
            sub = getattr(s, attr, None)
            if isinstance(sub, tuple):
                _scan(sub, lets, drops)
        for attr in ("clauses", "arms", "catches"):
            for sub in getattr(s, attr, None) or ():
                _scan(getattr(sub, "body", ()) or (), lets, drops)
        # A LAMBDA block body is a scope too, and it hides in an EXPRESSION — the
        # same reachability gap `drop_insertion._map_lambdas` exists to close. An
        # instrument blind to it would report a clean sheet for the one shape most
        # likely to leak.
        _scan_lambdas(s, lets, drops)


def _scopes(stmts):
    """Does:    lists every statement LIST in a body, the outer one first: the same
             nested-scope carriers _scan walks, yielded whole so a per-scope probe can run
             over each.
    When:    _record, for the early-exit and same-scope double-drop probes;
             _returned_vars, _moved_into_call_vars and _moved_into_slot_vars, to recurse into
             a statement's inner scopes.
    Expects: stmts: a statement tuple, or None.
    Returns: a list of statement tuples, the outer list first; `[()]` for None. Lambda
             bodies are not included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = [tuple(stmts or ())]
    for s in stmts or ():
        for attr in ("body", "then_body", "else_body", "finally_body", "default_body", "cleanup"):
            sub = getattr(s, attr, None)
            if isinstance(sub, tuple):
                out.extend(_scopes(sub))
        for attr in ("clauses", "arms", "catches"):
            for sub in getattr(s, attr, None) or ():
                out.extend(_scopes(getattr(sub, "body", ()) or ()))
    return out


def _scan_lambdas(e, lets: dict, drops: list) -> None:
    """Does:    finds every IrLambda under an IR node's expressions and scans its block body.
    When:    _scan, for each statement; itself, for each nested expression.
    Expects: e: an IR node or any other value; anything that is not an `Ir*` dataclass is
             ignored. lets, drops: _scan's collectors.
    Returns: nothing.
    Mutates: lets and drops, through _scan.
    Fails:   nested statements are skipped here (_scan reaches them).
    Errors:  never.
    """
    import dataclasses as _dc

    if isinstance(e, ir.IrLambda):
        _scan(e.body_stmts, lets, drops)
    if not _dc.is_dataclass(e) or not type(e).__name__.startswith("Ir"):
        return
    for f in _dc.fields(e):
        v = getattr(e, f.name, None)
        if isinstance(v, ir.IrStmt):
            continue  # a nested statement — `_scan` handles it
        if isinstance(v, tuple):
            if v and isinstance(v[0], ir.IrStmt):
                continue
            for x in v:
                _scan_lambdas(x, lets, drops)
        elif _dc.is_dataclass(v):
            _scan_lambdas(v, lets, drops)


_EXIT_KINDS = ("IrReturn", "IrMultiReturn", "IrBreak", "IrContinue")


def _exit_gaps(stmts, rows, owner_kind, mod, owner, name) -> None:
    """Does:    counts EARLY EXITS that leave droppable locals behind them uncovered.
    When:    _record, once per statement list of a body.
    Expects: stmts: one statement list. rows: the ledger rows being built. owner_kind, mod,
             owner, name: the row's identity fields.
    Returns: nothing.
    Mutates: rows: one `early_exit_uncovered` row per RETURN/MULTI-RETURN/BREAK/CONTINUE
             with at least one owning or borrow IrLet declared above it and no IrDrop
             immediately before it; the row names the latest such let and the count.
    Fails:   never.
    Errors:  never.

    The probe, stated narrowly on purpose: within ONE statement list. That is the shape the
    textual-end placement of Part 1 produced everywhere — the drop sits at the end of the
    list, which the terminator jumps straight over.

    Deliberately NOT a mirror of `drop_insertion`'s terminator table. It asks a coarser
    question (this scope only, no label resolution, no barriers), so it cannot agree with the
    pass by construction — an instrument that reimplements the thing it measures proves only
    that the code was copied correctly. The cost of the coarseness is a residue under a
    correct pass: a move-out legitimately leaves an exit uncovered, and so does an
    owning-param transfer. The number is a LEDGER to be triaged, never a verdict.
    """
    live: list = []
    prev_drop = False
    for s in stmts or ():
        kind = type(s).__name__
        if kind == "IrLet":
            if _kind_of(s).startswith("owning") or _kind_of(s) == "borrow":
                live.append(s.name)
            prev_drop = False
            continue
        if kind == "IrDrop":
            prev_drop = True
            continue
        if kind in _EXIT_KINDS and live and not prev_drop:
            rows.append(
                {
                    "module": mod,
                    "owner_kind": owner_kind,
                    "owner": owner,
                    "method": name,
                    "var": live[-1],
                    "count": len(live),
                    "binding": "exit",
                    "signature": "early_exit_uncovered",
                }
            )
        prev_drop = False


def _returned_vars(stmts) -> set:
    """Does:    collects every bare local name flowing out through a RETURN, at any depth.
    When:    _record, to split returned locals out of the never-dropped signature.
    Expects: stmts: a statement tuple, or None.
    Returns: a set of local names returned as a bare IrVarRef (through any IrCoerce
             wrappers) by an IrReturn or IrMultiReturn; empty when there are none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: set = set()
    for s in stmts or ():
        vals: tuple = ()
        if type(s).__name__ == "IrReturn":
            vals = (s.value,) if getattr(s, "value", None) is not None else ()
        elif type(s).__name__ == "IrMultiReturn":
            vals = tuple(getattr(s, "values", ()) or ())
        for v in vals:
            # A returned scalar may arrive `IrCoerce`-wrapped (a
            # widen/narrow into the declared return type) — peel it so a
            # wrapped `IrVarRef` is still named here. Harmless today (no
            # RETURN of a droppable OWNING local is ever a scalar crossing),
            # kept so the ledger stays honest if that ever changes. Matches
            # this file's `type(x).__name__` style rather than importing `ir`.
            while type(v).__name__ == "IrCoerce":
                v = v.value
            if type(v).__name__ == "IrVarRef":
                out.add(v.name)
        for scope in _scopes((s,))[1:]:
            out |= _returned_vars(scope)
    return out


def _moved_into_call_vars(stmts) -> set:
    """Does:    collects every bare local name whose OWNERSHIP LEAVES through a call or
             CREATE argument.
    When:    _record, to split transferred locals out of the never-dropped signature.
    Expects: stmts: a statement tuple, or None.
    Returns: a set of local names passed as a bare IrVarRef (through any IrCoerce) in an
             argument whose stamped op has the TRANSFER effect; empty when there are none.
    Mutates: nothing.
    Fails:   an argument past the end of a short `arg_ops` (the unstamped tail)
             is not counted as a transfer.
    Errors:  never.

    The same shape as `_returned_vars`, for the same reason. A local moved into a structure is
    never dropped BY DESIGN — ownership went to the callee, and a drop here would be a
    use-after-free — so reading it as a leak sends the next session hunting phantom bugs.
    That lesson is already recorded for RETURNED locals; this is the other half of it, and it
    was the larger half.

    THE DECISION IS READ, NOT RE-DERIVED. `normalize_arg_ops` stamps the per-argument
    ownership op on every call and CREATE precisely so consumers stop rebuilding it: `MOVE` is
    the transfer op, and the others (CLONE_BORROWED / DUPLICATE / CLONE_REF) copy, leaving the
    original owned here and genuinely owing a drop. An instrument that guesses on the
    ambiguous case reports the ambiguity as a fact.

        char32[] out := CREATE(n + m)          # kernel String.concat
        ...
        String result := CREATE String(out, out.length)   # arg_ops[0] == MOVE
        RETURN (result)                        # `out` is transferred, not leaked
    """
    import dataclasses as _dc

    out: set = set()

    def visit(e) -> None:
        """Does:    walks one expression tree and records each local whose argument op
                 transfers ownership.
        When:    _moved_into_call_vars, for each expression field of each statement; itself, for
                 nested expressions.
        Expects: e: an IR node or any other value; anything that is not an `Ir*` dataclass is
                 ignored.
        Returns: nothing.
        Mutates: the enclosing `out` set: adds each transferred local's name.
        Fails:   a tuple field is read only up to its first statement; nested statements are
                 left to the caller's scope walk.
        Errors:  never.
        """
        if not _dc.is_dataclass(e) or not type(e).__name__.startswith("Ir"):
            return
        ops = tuple(getattr(e, "arg_ops", ()) or ())
        if ops:
            for i, a in enumerate(tuple(getattr(e, "args", ()) or ())):
                while type(a).__name__ == "IrCoerce":
                    a = a.value
                # A SHORT arg_ops means the tail is unstamped, not that the tail
                # is a copy: only an argument with its own stamp is read.
                #
                # THE OP'S EFFECT, NOT ITS SPELLING (`nodes.ARG_OP_EFFECT`). A call
                # stamps `MOVE` (transfer by name) and a CREATE stamps `MOVE_EXPR`
                # (move the emitted expression); both TRANSFER. `PASS_CALLARG` LENDS
                # — a concrete-class INIT param binds by const-ref and the local is
                # passed by name, so ownership stays
                # and the drop is still owed.
                if (
                    i < len(ops)
                    and arg_op_effect(ops[i]) is ArgOpEffect.TRANSFER
                    and type(a).__name__ == "IrVarRef"
                ):
                    out.add(a.name)
        for f in _dc.fields(e):
            v = getattr(e, f.name, None)
            if isinstance(v, ir.IrStmt):
                continue  # a statement — the walk below has it
            if isinstance(v, tuple):
                for x in v:
                    if isinstance(x, ir.IrStmt):
                        break
                    visit(x)
            else:
                visit(v)

    for s in stmts or ():
        for f in _dc.fields(s) if _dc.is_dataclass(s) else ():
            v = getattr(s, f.name, None)
            if isinstance(v, ir.IrStmt):
                continue
            if isinstance(v, tuple):
                for x in v:
                    if isinstance(x, ir.IrStmt):
                        break
                    visit(x)
            else:
                visit(v)
        for scope in _scopes((s,))[1:]:
            out |= _moved_into_call_vars(scope)
    return out


def _moved_into_slot_vars(stmts) -> set:
    """Does:    collects every bare local name whose ownership leaves through a MOVE `:=`.
    When:    _record, to split slot-moved locals out of the never-dropped signature.
    Expects: stmts: a statement tuple, or None.
    Returns: a set of local names, from shape_queries.moved_source_name on each statement
             at any depth; empty when there are none.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from moved_source_name propagates.

    Three carriers, one fact — and the placement pass already has the reading, so this calls
    `moved_source_name` rather than writing a second one:

        Payload second := first          # IrLet,         source is `init`
        .head.next := newNode            # IrAssign,      source is `value`
        result[rlen] := whole            # IrIndexAssign, source is `value`

    My own version of this read `value` on all three and so missed every DECLARATION move — it
    reported `moveSmoke`, the smoke that exists to prove moves work, as a leak. The field name
    was the whole difference, which is the argument for having one derivation instead of two.

    `is_move` is stamped by move analysis and marked INERT TO EMIT: inert to the C++ backend, where
    RAII covers both cases, and decisive under LLVM, where one is a transfer and the other a leak.
    """
    out: set = set()
    for s in stmts or ():
        n = moved_source_name(s)
        if n:
            out.add(n)
        for scope in _scopes((s,))[1:]:
            out |= _moved_into_slot_vars(scope)
    return out


def _record(rows: list, owner_kind: str, mod: str, owner: str, name: str, body) -> None:
    """Does:    audits one body's drops and appends its ledger rows.
    When:    audit_module, for every method, INIT, extra INIT and cleanup of every class, every
             namespace method, and every conversions operator and helper.
    Expects: rows: the ledger rows being built. owner_kind: "class", "namespace" or
             "conversions". mod: the module name. owner: the owning type's name. name: the
             member's name (`<init>`, `<cleanup>` or `<op>` for the unnamed ones). body: the
             statement tuple.
    Returns: nothing.
    Mutates: rows: `early_exit_uncovered` rows; a `single_drop` or `multi_drop` row per
             dropped var; a `same_scope_double_drop` row per name dropped twice with the same
             type kind in one statement list; and, for each owning or borrow let never
             dropped, `returned_not_dropped`, `moved_into_call`, `moved_into_slot` or
             `droppable_never_dropped`.
    Fails:   never.
    Errors:  none of its own; an error from a helper propagates (audit_module swallows it).
    """
    lets: dict = {}
    drops: list = []
    _scan(body, lets, drops)
    for scope in _scopes(body):
        _exit_gaps(scope, rows, owner_kind, mod, owner, name)
    seen: dict = {}
    for d in drops:
        seen[d.var] = seen.get(d.var, 0) + 1
    for var, n in seen.items():
        # `d.name` is an object held by the stack struct `d`: the
        # struct owes no drop, the object in its field does.
        let = lets.get(var.split(".", 1)[0])
        binding = (
            "struct_field"
            if "." in var and let is not None
            else _kind_of(let)
            if let is not None
            else "unknown"
        )
        rows.append(
            {
                "module": mod,
                "owner_kind": owner_kind,
                "owner": owner,
                "method": name,
                "var": var,
                "count": n,
                "binding": binding,
                # A var dropped more than once in one body is not automatically a
                # double free — two sibling scopes may each declare and drop their
                # own `w`. Recorded as a signature to be triaged, not as a verdict.
                "signature": "multi_drop" if n > 1 else "single_drop",
            }
        )
    # WHY `multi_drop` IS NOT TRIAGED PER ROW, and does not need to be.
    #
    # It reached 1,195 corpus-wide once exits carried their own drops, which is a number
    # too large to read. A `multi_tail_drop` signature could split it — EXIT drops
    # (emitted before a terminator, each on a different jump path) from TAIL drops (a
    # statement list's textual end) — on the theory that two TAIL drops for one var
    # would share a path.
    #
    # It does not exist, because that shape is structurally impossible for one BINDING:
    # a `let` belongs to exactly one frame, that frame emits at most one tail
    # drop, and every exit drop sits on the jump path of a distinct terminator.
    # Two tail drops for one NAME are therefore always two different bindings in
    # sibling scopes — which is what both kernel hits were: `HashBucket.lookup`
    # declares `REFERENCE ... node =@` twice and `Set.unionWith` declares
    # `REFERENCE V t =@` three times, each in its own scope, and all of them are
    # borrows that emit nothing anyway. Same false positive as `modeFlipSmoke`:
    # a drop is identified by name AND binding, never by name.
    #
    # So the residual double-free risk is exactly what `same_scope_double_drop`
    # below measures — two drops in ONE statement list, where no branch can
    # separate them — and it reads zero.

    # SAME-SCOPE DOUBLE DROP — the only unambiguous double free this instrument can
    # name. `multi_drop` counts a var dropped more than once ANYWHERE in a body,
    # which after exit-precise placement is usually correct: one copy per exit, on
    # disjoint paths. Two drops in ONE statement list share a path, so no branch
    # can excuse them. Split out because `multi_drop` rose to 1045 corpus-wide the
    # moment exits carried their own drops, and a number that large hides the one
    # shape that actually corrupts memory.
    for scope in _scopes(body):
        per: dict = {}
        for st in scope:
            if type(st).__name__ == "IrDrop":
                t = getattr(st, "type", None)
                per.setdefault(st.var, []).append(getattr(getattr(t, "kind", None), "name", "?"))
        for var, kinds in per.items():
            # SAME NAME + SAME KIND. A name carrying two drops of DIFFERENT kinds
            # is a REBIND, not a double free — `modeFlipSmoke` declares `Counter
            # local :=` and then rebinds `local =@ holder->storedRef()`, giving one
            # CLASS teardown and one REFERENCE release marker in one scope. Both
            # are owed, they are distinct bindings sharing a source name, and the
            # emitter separates them by the type the drop carries. Keying on the
            # name alone reported that as a double free — a false positive on the
            # first corpus run, and the reason this predicate is narrower now.
            if len(kinds) > 1 and len(set(kinds)) == 1:
                rows.append(
                    {
                        "module": mod,
                        "owner_kind": owner_kind,
                        "owner": owner,
                        "method": name,
                        "var": var,
                        "count": len(kinds),
                        # The TYPE KINDS of the colliding drops. Two drops of one name
                        # with DIFFERENT kinds are a REBIND (the `modeFlipSmoke` shape:
                        # an owning handle, then the same name rebound `=@` to a
                        # borrow) — two distinct bindings that merely share a source
                        # name, each owing its own scope-exit action, and the emitter
                        # tells them apart by the type the drop carries. Same kind
                        # twice is the real double free.
                        "binding": "+".join(kinds),
                        "signature": "same_scope_double_drop",
                    }
                )
    returned = _returned_vars(body)
    moved = _moved_into_call_vars(body)
    slotted = _moved_into_slot_vars(body)
    for var, let in lets.items():
        if var not in seen and (_kind_of(let).startswith("owning") or _kind_of(let) == "borrow"):
            rows.append(
                {
                    "module": mod,
                    "owner_kind": owner_kind,
                    "owner": owner,
                    "method": name,
                    "var": var,
                    "count": 0,
                    "binding": _kind_of(let),
                    # A RETURNED local is never dropped BY DESIGN — ownership went to
                    # the caller, and a drop there is a use-after-free. Split out so
                    # the residual signature stays a triage list: measured on the
                    # kernel, 90 "never dropped" collapsed to a handful once the
                    # returned ones were named, and reading them as leaks would have
                    # sent the next session hunting 90 phantom bugs.
                    # THREE POPULATIONS, NOT ONE. Returned and moved-into-a-call are
                    # both TRANSFERS — ownership left, and dropping here would be a
                    # use-after-free. What remains is the signature that means what it
                    # says: nothing took it, and nothing dropped it.
                    # FOUR POPULATIONS. Returned, moved into a call, and moved into a
                    # slot are all TRANSFERS — ownership left, and a drop here would be
                    # a use-after-free. What remains is the signature that means what it
                    # says: nothing took it, and nothing dropped it.
                    "signature": (
                        "returned_not_dropped"
                        if var in returned
                        else "moved_into_call"
                        if var in moved
                        else "moved_into_slot"
                        if var in slotted
                        else "droppable_never_dropped"
                    ),
                }
            )


def audit_module(module, mod_name: str = "") -> None:
    """Does:    appends one JSONL ledger row per finding for every body of a module to
             `$EV_DROP_AUDIT`.
    When:    verify/driver.run_verify, on every build (the last point the module still
             carries its IrDrops); tests/test_verify_instruments.py.
    Expects: module: an IrModule. mod_name: the name to record, or "" to use the module's.
    Returns: nothing.
    Mutates: the `$EV_DROP_AUDIT` file: one append of one buffer holding every row.
    Fails:   a no-op when `$EV_DROP_AUDIT` is unset (an ordinary build pays one
             `os.environ` read) or when there are no rows; any exception is swallowed and the
             rows are dropped.
    Errors:  never: an instrument that can fail a build is a gate, and this is deliberately
             not one yet.
    """
    sink = _sink()
    if not sink:
        return
    try:
        rows: list = []
        mod = mod_name or getattr(module, "name", "") or ""
        for c in getattr(module, "classes", None) or []:
            for m in getattr(c, "methods", None) or []:
                _record(rows, "class", mod, c.id.name, m.name, m.body)
            if getattr(c, "init", None) is not None:
                _record(rows, "class", mod, c.id.name, "<init>", c.init.body)
            for ii in getattr(c, "extra_inits", ()) or ():
                _record(rows, "class", mod, c.id.name, "<init>", ii.body)
            if getattr(c, "cleanup", None):
                _record(rows, "class", mod, c.id.name, "<cleanup>", c.cleanup)
        # The two kinds of body `_map_module_bodies` reaches beyond classes —
        # recorded separately so their coverage is measurable, not merely asserted.
        for n in getattr(module, "namespaces", ()) or ():
            for m in n.methods:
                _record(rows, "namespace", mod, n.id.name, m.name, m.body)
        for cv in getattr(module, "conversions", ()) or ():
            for o in cv.operators or ():
                _record(
                    rows,
                    "conversions",
                    mod,
                    cv.name,
                    getattr(o, "return_name", "") or "<op>",
                    o.body,
                )
            for h in cv.helpers or ():
                _record(rows, "conversions", mod, cv.name, h.name, h.body)
        if not rows:
            return
        # ONE append of ONE buffer. The cfg_crosscheck harness learned this the
        # hard way: concurrent workers appending line-by-line split JSON lines, and
        # the corruption reads as corpus drift rather than as corruption.
        with open(sink, "a", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rows))
    except Exception:  # noqa: BLE001 — an instrument never fails a build
        return
