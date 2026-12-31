# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/retention_flow.py — OFA Layer 2: RETAINED-BORROW provenance.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A borrow can be created two ways. `loan_flow` sees the first — a `=@`
#   STATEMENT, where the borrow and its source sit in one method. It cannot see
#   the second: passing a NAMED argument into a parameter the callee stores into
#   a field, which retains the borrow for the lifetime of the constructed object.
#
#       Holder h := CREATE Holder(a, 8)   // INIT does `.source =@ src`
#       a->clear()                        // accepted today — no diagnostic
#       h->total()                        // reads a cleared array
#
#   Three passes each correctly decide this is someone else's:
#     • analyze/temporary_borrow_diagnostics.py computes the retaining
#       positions, fires E3021 on a TEMPORARY argument, and defers a NAMED one —
#       "proving that a named place outlives the holder is the reference
#       checker's job, not this pass's";
#     • analyze/reference_checker's `_step_rule2` populates `ref_state` from three
#       `=@` STATEMENT forms, so a call argument never becomes a loan at all;
#     • verify/driver.run_verify's escape check classifies the field-store's
#       source PARAM and declines — "inter-procedural → NOT rejected".
#   The hand-off between the first two exists as a comment, not as code.
#
# ── STATUS: THIS MODULE RECORDS; loan_flow FIRES. ────────────────────────────
#   `module_retaining_summary` feeds loan_flow.diagnose_module_full, whose
#   retained verdicts run_verify reports as E6087. Built with the same discipline
#   escape_flow took: compute and record the classification first, prove the
#   shape over the whole corpus, and only then let a later phase consume it.
#   escape_flow measured 0 METHOD_LOCAL corpus-wide BEFORE rejecting on it, so
#   its rejection fires 0x on clean code. Same gate here: measure the tripping
#   set first, and never revoke what the structural path already accepts.
#
#   Nothing in this module reports a diagnostic. `EV_RETAIN_DUMP` prints the
#   observations; with it unset the walk still runs and says nothing. Golden
#   stays byte-identical either way.
#
# ── FIRST-PARTY ONLY, and that is a MEASURED limitation ──────────────────────
#   This walks `evir.root`, so it sees retaining positions declared in the module
#   under compilation. Of the 16 retaining positions across the kernel and 15
#   modules, 13 are KERNEL classes (ArrayIterator, the dict/list iterators,
#   Subscription, ThreadCondition, WorkerBody) — cross-module from any consumer,
#   and invisible here. Closing those reads the dependency's `.evir`, which
#   carries its `INIT`/`MODIFY` bodies; `_load_dep_sidecar` (driver/sidecars.py)
#   opens it on every build. The summary below is written to run over a dep
#   IrModule unchanged; running it there is not built yet.
#
# ── ONE RULE, TWO READERS (and why that is not the blittability mistake) ─────
#   The retaining rule is one sentence: *a parameter that is the SOURCE of a
#   self-field REFBIND is retained*. `analyze/temporary_borrow_diagnostics.py`
#   asks it of an AST MethodDecl (it must fire before IR exists); this module
#   asks it of an IrInit/IrMethod. Only the node access differs — the rule does
#   not, which is the `shape_peel` shape, not a second authority.
#
#   The distinction is load-bearing. A second BLITTABILITY walk over IR
#   disagrees with the analyzer on 26 of 98 types — calling `Lock` and all 13
#   `Atomic*` byte-copyable — because it re-derives the RULE rather than
#   re-reading the DATA. Re-implementing a rule
#   is the error; re-reading a node is not.
# ─────────────────────────────────────────────────────────────────────────────
"""OFA Layer 2 — retained-borrow provenance. Inert: it records, and fires nothing."""

from __future__ import annotations

import os
from dataclasses import dataclass

from compiler.common.dataclass_fields import is_dataclass
from compiler.evir.ir_walker import child_field_names, iter_nodes

from compiler.common import retention as _retention
from ..evir import nodes as ir
from .loan_flow import _create_store, _loan_source_key
from compiler.evir.shape_peel import peel as _peel


# ── the summary: which parameter positions retain their borrow ───────────────
def _param_names(member) -> list[str]:
    """Does:    lists a member's parameter names in declaration order.
    When:    retaining_indices.
    Expects: member: an IrInit / IrMethod.
    Returns: the names, "" for a parameter with none; empty for a member with no params.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return [getattr(p, "name", "") for p in (getattr(member, "params", None) or ())]


def _refbind_source_names(member):
    """Does:    yields every name appearing as the SOURCE of a self-field REFBIND
             (`.f =@ name`) in this body, nested bodies included — the IR half of the
             retention rule.
    When:    retaining_indices.
    Expects: member: an IrInit / IrMethod, or anything with a `body`.
    Returns: a generator of names; a source that is not a plain variable (after
             peeling shape transitions) yields nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Node access only; the decision belongs to `compiler.common.retention`, which the
    AST side calls with the same contract.
    """
    for st in _iter_body_stmts(getattr(member, "body", None)):
        if not (isinstance(st, ir.IrAssign) and st.self_root and st.kind == ir.AssignKind.REFBIND):
            continue
        src = _peel(getattr(st, "value", None))
        if isinstance(src, ir.IrVarRef):
            yield src.name


def retaining_indices(member) -> frozenset[int]:
    """Does:    lists the parameter INDICES whose borrow this member stores into a field.
    When:    module_retaining_summary, for every INIT and method.
    Expects: member: an IrInit / IrMethod.
    Returns: a frozenset of 0-based parameter positions; empty when it retains none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Delegates the decision to `compiler.common.retention.retaining_indices` — the SAME
    call `analyze/temporary_borrow_diagnostics.py` makes, so the two phases can
    never drift on what "retained" means. Only the extraction above is
    IR-specific.
    """
    return _retention.retaining_indices(_param_names(member), _refbind_source_names(member))


# DEAD-CANDIDATE 2026-12-17 superseded by _iter_body_stmts (gh #736): its only caller,
# _refbind_source_names, now walks IF clauses and MATCH arms too; remove after a clean
# full-suite run. Restoring it means re-importing fields_of from compiler.common.dataclass_fields.
# def _iter_stmts(body):
#     """Does:    yields every statement in `body`, recursing into whatever nested bodies a
#              statement carries.
#     When:    _refbind_source_names.
#     Expects: body: a sequence of IR statements, or None.
#     Returns: a generator, each statement before its nested ones; a nested body is any
#              dataclass field holding a non-empty list/tuple whose first element is an
#              IrStmt.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#
#     Deliberately structural rather than CFG-based: a retaining store is a property of
#     the BODY, not of any path through it — a `.f =@ p` inside an `IF` retains just as
#     surely as one at the top level.
#     """
#     for s in body or ():
#         yield s
#         if is_dataclass(s):
#             for f in fields_of(s):
#                 v = getattr(s, f.name, None)
#                 if isinstance(v, (list, tuple)) and v and isinstance(v[0], ir.IrStmt):
#                     yield from _iter_stmts(v)


def _iter_body_stmts(body):
    """Does:    yields every statement in `body`, IF clauses and MATCH arms included.
    When:    _MemberPlaces, _member_param_binds (the param-bind summary) and
             _refbind_source_names (the retention summary).
    Expects: body: a sequence of IR statements, or None.
    Returns: ref_lifecycle._iter_stmts' generator, each statement before its nested ones.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The retired _iter_stmts above did not descend into an IrIf's clauses (each IrClause
    holds its own body), so a bind inside `IF … THEN { st.r =@ u }` was never summarized
    (gh #731), nor a `.f =@ p` inside an IF or MATCH arm (gh #736). Both summaries now walk
    the same statements.
    """
    from .ref_lifecycle import _iter_stmts as _deep

    return _deep(body)


class RetentionSummary(dict):
    """The retention summary the loan pass reads: `{(class_name, member_name): frozenset of
    parameter indices}`, plus `through_reference`, the `(callee, index)` positions (callee
    spelled as RetainSite.callee) the reference walk proves are kept in a REFERENCE field.
    A holder at one of those positions keeps the loan its argument has on a source, for as
    long as it lives; a SHARED field co-owns its referent, so it keeps no such loan."""

    def __init__(self, entries=(), through_reference=frozenset()):
        """Does:    builds the summary.
        When:    verify/driver.py run_verify, before the loan pass.
        Expects: entries: the `{(class, member): indices}` items. through_reference: the
                 `(callee, index)` pairs kept in a REFERENCE field.
        Returns: nothing.
        Mutates: self.
        Fails:   never.
        Errors:  never.
        """
        super().__init__(entries)
        self.through_reference = frozenset(through_reference)


def module_retaining_summary(module) -> dict:
    """Does:    summarizes which parameter positions of which class members are retained.
    When:    verify/driver.py run_verify, before the loan pass; observe_module_retention;
             refwalk_shadow._cross_module_retention, to leave out the root's own members.
    Expects: module: an IrModule.
    Returns: `{(class_name, member_name): frozenset[int]}` for every retaining member;
             empty when none retains. A class with no id name is keyed "?".
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `member_name` is `"INIT"` for the primary constructor, `"INIT#<n>"` for an
    extra one, else the method name. Runs over any IrModule — root today, a
    or a dependency's decoded sidecar — which is the whole point of
    keying it on IR rather than on the AST.
    """
    out: dict = {}
    for c in getattr(module, "classes", ()) or ():
        cname = getattr(getattr(c, "id", None), "name", None) or "?"
        members = []
        if getattr(c, "init", None) is not None:
            members.append(("INIT", c.init))
        for i, ei in enumerate(getattr(c, "extra_inits", ()) or ()):
            members.append((f"INIT#{i + 1}", ei))
        for m in getattr(c, "methods", ()) or ():
            members.append((getattr(m, "name", "?"), m))
        for mname, member in members:
            idx = retaining_indices(member)
            if idx:
                out[(cname, mname)] = idx
    return out


# ── binds into a PARAMETER's REFERENCE field (gh #729) ────────────────────────
#
#   The rule above covers a bind into SELF (`.f =@ p`): the receiver, or the object a
#   CREATE builds, becomes the holder. A bind into ANOTHER parameter's field
#   (`st.r =@ t`, in a method or an INIT) makes the CALLER's argument the holder of the
#   caller's other argument, and nothing recorded it, so the caller could replace `t`'s
#   storage while `w.r` still referred to it (I.I.v(d); m3-checker-redesign.md §2.3,
#   defect 1, and §3.4, the callee's summary).
#
#   The summary is a set of ParamBinds per member: "argument `holder` keeps, at
#   `holder_path` below it, a REFERENCE to argument `source`'s place `source_path`".
#   A path is a key suffix (`.h.y`), so the call site keys the held place as the
#   argument's full place plus the suffix: `keepBelow(w, xl)` holds `xl.h.y`, which a
#   store to `xl.h` covers. A source the callee reaches through something the walk
#   cannot follow exactly (a call result, a loop-carried REFERENCE local) is INEXACT:
#   the caller treats it as "somewhere at or below that place".
#
#   Forwarding composes to a fixpoint: `pass(t, st) { keep(st, t) }` keeps what `keep`
#   keeps, with the arguments mapped back onto `pass`'s parameters. A call whose
#   receiver is a parameter and whose callee keeps an argument in a SELF field (the
#   rule above) is a bind into that parameter too.
#
#   Index -1 names the receiver of a METHOD. In an INIT it names the object under
#   construction, and only as a SOURCE: an INIT that binds a caller's holder to a part of
#   SELF (`REFERENCE G u =@ .g; st.r =@ u`) records "argument `st` keeps a place in the NEW
#   object" (gh #731; m3-checker-redesign.md §2.3 defect 3, §3.5). An INIT's SELF is
#   never a holder here: what the new object keeps is the CREATE's own holder machinery.
#   The call-site check is reference_flow.new_object_binds; loan_flow skips such an entry
#   (a CREATE has no receiver argument to name it).


@dataclass(frozen=True)
class ParamBind:
    """One bind a member makes into a parameter's REFERENCE field."""

    holder: int  # parameter index of the holder; -1 = the receiver
    holder_path: str  # key suffix of the bound field below the holder (`.r`)
    source: int  # parameter index of the source; -1 = the receiver (an INIT's new object)
    source_path: str  # key suffix of the held place below the source (`.h.y`)
    exact: bool  # False: the held place is somewhere at or below `source_path`


_SUMMARY_DEPTH = 16  # path segments kept before a place is widened to inexact
_FIXPOINT_LIMIT = 32  # forwarding rounds before the summary stops growing


def _split_root(key: str) -> tuple[str | None, str]:
    """Does:    splits a place key into its root name and the suffix below it.
    When:    _MemberPlaces.resolve.
    Expects: key: a loan_flow place key (`var:a.f[#0]`, `self.f`).
    Returns: (root, suffix): `("a", ".f[#0]")`; `("self", ".f")` for a SELF key.
    Mutates: nothing.
    Fails:   returns (None, "") for a key with neither prefix.
    Errors:  never.
    """
    if key == "self" or key.startswith("self.") or key.startswith("self["):
        return "self", key[len("self") :]
    if not key.startswith("var:"):
        return None, ""
    rest = key[len("var:") :]
    for i, ch in enumerate(rest):
        if ch in ".[":
            return rest[:i], rest[i:]
    return rest, ""


def _depth(path: str) -> int:
    """Does:    counts the segments of a key suffix.
    When:    _MemberPlaces.resolve and _compose, to bound a recursive path.
    Expects: path: a key suffix.
    Returns: the number of `.` and `[` separators in it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return path.count(".") + path.count("[")


class _MemberPlaces:
    """Resolves a place in one member's body back to the parameter it is rooted at."""

    def __init__(self, member, is_init: bool):
        """Does:    reads a member's parameters and the REFERENCE locals of its body.
        When:    _member_param_binds.
        Expects: member: an IrInit / IrMethod. is_init: True for an INIT.
        Returns: nothing.
        Mutates: self.
        Fails:   never.
        Errors:  never.

        Every `=@` to a bare local, from its declaration and from each rebind, is one of
        the places that local may name; the flow-insensitive union is the conservative
        read for a summary (a local `=@`'d on two paths names both).
        """
        params = list(getattr(member, "params", None) or ())
        self.index = {getattr(p, "name", ""): i for i, p in enumerate(params)}
        self.index.pop("", None)
        self.owned = {getattr(p, "name", "") for p in params if getattr(p, "owns", False)}
        self.is_init = is_init
        self.aliases: dict = {}
        for st in _iter_body_stmts(getattr(member, "body", None)):
            if isinstance(st, ir.IrLet) and st.kind == ir.AssignKind.REFBIND:
                self.aliases.setdefault(st.name, []).append(st.init)
            elif (
                isinstance(st, ir.IrAssign)
                and st.kind == ir.AssignKind.REFBIND
                and not st.self_root
                and not st.chain
                and isinstance(st.name, str)
            ):
                self.aliases.setdefault(st.name, []).append(st.value)

    def resolve_expr(self, expr) -> set:
        """Does:    resolves an expression's place to the parameters it is rooted at.
        When:    _member_param_binds, for a bind's holder and source and a call's arguments.
        Expects: expr: an IR expression, or None.
        Returns: a set of (param index, suffix, exact); -1 is the receiver, or in an INIT
                 the object under construction.
                 An unkeyable expression (a call result) is INEXACT at every parameter or
                 REFERENCE local it reads. Empty for a place rooted at an owning local.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if expr is None:
            return set()
        key = _loan_source_key(expr)
        if key is not None:
            return self.resolve(key, frozenset())
        return self._reads_inexact(expr, frozenset())

    def _reads_inexact(self, expr, stack: frozenset) -> set:
        """Does:    widens an expression the walk cannot key to every place it reads.
        When:    resolve_expr and resolve, for a source with no exact place.
        Expects: expr: an IR expression. stack: the REFERENCE locals being resolved.
        Returns: a set of (param index, "", False) for each parameter, receiver or
                 REFERENCE local (through to its own places) the expression reads.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        out: set = set()
        for n in iter_nodes(expr) if is_dataclass(expr) else ():
            if isinstance(n, ir.IrSelf):
                out.add((-1, "", False))
            elif isinstance(n, ir.IrVarRef):
                if n.binding == ir.Binding.SELF_FIELD:
                    out.add((-1, "", False))
                    continue
                for i, path, _ex in self.resolve(f"var:{n.name}", stack):
                    out.add((i, path, False))
        return out

    def resolve(self, key: str, stack: frozenset) -> set:
        """Does:    resolves a place key to the parameters it is rooted at, through the
                 member's REFERENCE locals.
        When:    resolve_expr; itself, hop by hop.
        Expects: key: a place key. stack: the REFERENCE locals already on this path.
        Returns: a set of (param index, suffix, exact). A loop through a REFERENCE local
                 (`cur =@ cur.next`), or a path deeper than _SUMMARY_DEPTH, widens to
                 inexact at the place it started from.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        root, rest = _split_root(key)
        if root is None:
            return set()
        if root == "self":
            return {(-1, rest, True)}  # the receiver, or an INIT's new object (gh #731)
        if root in self.index and root not in self.aliases:
            if root in self.owned:
                return set()  # dies with the body: E3040's case, not a caller's
            if _depth(rest) > _SUMMARY_DEPTH:
                return {(self.index[root], "", False)}
            return {(self.index[root], rest, True)}
        if root not in self.aliases:
            return set()  # an owning local: it dies with this body
        if root in stack:
            return {(-2, "", False)}  # a cycle: the caller widens what it hangs off
        out: set = set()
        for src in self.aliases[root]:
            k = _loan_source_key(src)
            if k is None:
                out |= self._reads_inexact(src, stack | {root})
                continue
            got = self.resolve(k + rest, stack | {root})
            if any(i == -2 for i, _p, _e in got):
                # Loop-carried: the place is somewhere below where the loop started.
                got = {(i, p, False) for i, p, _e in got if i != -2}
                got |= {(i, "", False) for i, _p, _e in self.resolve(k, stack | {root})}
                got = {g for g in got if g[0] != -2}
            out |= got
        return out


def _compose(base: tuple, path: str, exact: bool):
    """Does:    appends a callee's path to an argument's resolved place.
    When:    _member_param_binds, mapping a callee's ParamBind back onto the caller.
    Expects: base: (param index, suffix, exact) of the argument. path: the callee's suffix.
             exact: the callee's exactness.
    Returns: (param index, suffix, exact); widened to inexact at the argument's own place
             when the result would pass _SUMMARY_DEPTH.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    i, p, ex = base
    if not ex:
        return (i, p, False)
    full = p + path
    if _depth(full) > _SUMMARY_DEPTH:
        return (i, p, False)
    return (i, full, exact)


def _call_lookup(node, summary: dict):
    """Does:    finds a call's or a CREATE's summary entries and its argument list.
    When:    _member_param_binds and collect_param_bind_sites_in.
    Expects: node: an IrCall or IrCreate. summary: a param-bind or retaining summary keyed
             `(class_name, member_key)` with INITs under `INIT/<arity>`.
    Returns: (entries or None, args, receiver expr or None, receiver_is_self).
    Mutates: nothing.
    Fails:   returns (None, (), None, False) for any other node.
    Errors:  never.
    """
    if isinstance(node, ir.IrCreate):
        cname = getattr(getattr(node, "cls", None), "name", None)
        args = tuple(getattr(node, "args", ()) or ())
        got = summary.get((cname, f"INIT/{len(args)}")) or summary.get((cname, "INIT"))
        return got, args, None, False
    if isinstance(node, ir.IrCall):
        cid = getattr(node, "callee", None)
        owner = getattr(getattr(cid, "owner", None), "name", None)
        got = summary.get((owner, getattr(cid, "name", None)))
        recv = getattr(node, "recv", None)
        # The receiver is SELF exactly when loan_flow._receiver_places says so.
        on_self = getattr(node, "kind", None) in (ir.CallKind.SELF, ir.CallKind.SUPER) or (
            recv is not None and isinstance(_peel(recv), ir.IrSelf)
        )
        return got, tuple(getattr(node, "args", ()) or ()), recv, on_self
    return None, (), None, False


def _member_param_binds(member, is_init: bool, summary: dict, keeps: dict) -> frozenset:
    """Does:    computes one member's ParamBinds from its body and its callees' summaries.
    When:    param_bind_summary, each fixpoint round.
    Expects: member: an IrInit / IrMethod. is_init: True for an INIT. summary: the
             param-bind summary so far. keeps: the SELF-field retaining summary, keyed as
             `summary` is.
    Returns: a frozenset of ParamBinds; empty when the member binds into no parameter.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    places = _MemberPlaces(member, is_init)
    if not places.index and is_init:
        return frozenset()
    out: set = set()

    def add(holders: set, sources: set, hpath: str = "", spath: str = "", exact: bool = True):
        """Does:    records a ParamBind for every holder place against every source place.
        When:    _member_param_binds, for a direct bind and for each callee's entry.
        Expects: holders, sources: sets of (param index, suffix, exact). hpath, spath: the
                 callee's suffixes to append. exact: the callee's exactness.
        Returns: nothing.
        Mutates: `out`, the enclosing set.
        Fails:   records nothing for an INIT's SELF as a holder, a cycle marker, or a
                 place bound to itself. An INIT's SELF as a SOURCE is recorded (-1, gh #731).
        Errors:  never.
        """
        for h in holders:
            if h[0] < 0 and (is_init or h[0] == -2):
                continue  # an INIT's SELF as a holder is the CREATE's own holder machinery
            hi, hp, _hex = _compose(h, hpath, True)
            for s in sources:
                if s[0] == -2:
                    continue
                si, sp, sex = _compose(s, spath, exact)
                if hi == si and hp == sp:
                    continue
                out.add(ParamBind(hi, hp, si, sp, sex))

    for st in _iter_body_stmts(getattr(member, "body", None)):
        if (
            isinstance(st, ir.IrAssign)
            and st.kind == ir.AssignKind.REFBIND
            and not st.self_root
            and st.chain
            and isinstance(st.name, str)
        ):
            hkey = (
                _loan_source_key(st.lhs_chain)
                if st.lhs_chain is not None
                else "var:" + ".".join([st.name, *st.chain])
            )
            if hkey is not None:
                add(places.resolve(hkey, frozenset()), places.resolve_expr(st.value))
        # `st.w := CREATE W(t)`: the new object at `st.w` keeps what W's INIT keeps, so the
        # store binds into its holder parameter as `st.w.r =@ t` would (gh #732). A holder
        # rooted at the RECEIVER (`.w := CREATE W(t)` in a method) is not recorded: the
        # receiver keeping its own field reads as a self-mutation at every MODIFY call
        # (kernel ProHashDictionaryIterator.openWindow), which wants its own rule.
        cs = _create_store(st)
        if cs is not None:
            kept, cargs, _r, _s = _call_lookup(cs[1], keeps)
            hs = {h for h in places.resolve(cs[0], frozenset()) if h[0] >= 0}
            for j in sorted(kept or ()):
                if j < len(cargs):
                    add(hs, places.resolve_expr(cargs[j]))
        if not is_dataclass(st):
            continue
        for nd in iter_nodes(st):
            if not isinstance(nd, (ir.IrCall, ir.IrCreate)):
                continue
            got, args, recv, on_self = _call_lookup(nd, summary)
            if on_self:
                recv_places = {(-1, "", True)}
            elif isinstance(nd, ir.IrCreate):
                # A CREATE's -1 is the object it builds (gh #731): its place is where the
                # store puts it (`.inner := CREATE In(st)` in an INIT is SELF's `.inner`). A
                # new object held by an owning local, a temporary or a call is the site
                # check's (reference_flow.new_object_binds), not a caller's.
                recv_places = (
                    places.resolve(cs[0], frozenset()) if cs is not None and cs[1] is nd else set()
                )
            else:
                recv_places = places.resolve_expr(recv)
            for pb in got or ():
                hs = (
                    recv_places
                    if pb.holder < 0
                    else (places.resolve_expr(args[pb.holder]) if pb.holder < len(args) else set())
                )
                ss = (
                    recv_places
                    if pb.source < 0
                    else (places.resolve_expr(args[pb.source]) if pb.source < len(args) else set())
                )
                add(hs, ss, pb.holder_path, pb.source_path, pb.exact)
            # A callee that keeps an argument in a SELF field binds into its receiver.
            if isinstance(nd, ir.IrCall) and not on_self:
                kept, _a, _r, _s = _call_lookup(nd, keeps)
                for j in sorted(kept or ()):
                    if j < len(args):
                        add(recv_places, places.resolve_expr(args[j]), "", "", False)
    return frozenset(out)


_PB_CACHE: list = []


def param_bind_summary(modules) -> dict:
    """Does:    summarizes, for every member of the given modules, the binds it makes into a
             parameter's REFERENCE field, forwarding calls composed to a fixpoint.
    When:    loan_flow.build_call_ctx, over the root and every dependency in view.
    Expects: modules: the IrModules (root first).
    Returns: `{(class_name, member_key): frozenset[ParamBind]}`, INITs keyed `INIT/<arity>`
             (and the primary one also `INIT`), methods by name, overloads unioned;
             empty when no member binds into a parameter.
    Mutates: `_PB_CACHE`, keyed by the identity of the module tuple.
    Fails:   a member whose body is not in view (a dependency's, without its sidecar body)
             records nothing, as the reference walk's retention summary does.
    Errors:  never.
    """
    mods = tuple(modules)
    for held, table in _PB_CACHE:
        if len(held) == len(mods) and all(a is b for a, b in zip(held, mods)):
            return table
    from .ref_lifecycle import _members

    members: list = []
    keeps: dict = {}
    for mod in mods:
        for c in getattr(mod, "classes", ()) or ():
            cname = getattr(getattr(c, "id", None), "name", None) or "?"
            for key, member in _members(c):
                members.append(((cname, key), member, key.startswith("INIT")))
                idx = retaining_indices(member)
                if idx:
                    keeps[(cname, key)] = frozenset(keeps.get((cname, key), frozenset()) | idx)
            if getattr(c, "init", None) is not None:
                members.append(((cname, "INIT"), c.init, True))
    summary: dict = {}
    for _ in range(_FIXPOINT_LIMIT):
        changed = False
        for key, member, is_init in members:
            got = _member_param_binds(member, is_init, summary, keeps)
            if got and not got <= summary.get(key, frozenset()):
                summary[key] = summary.get(key, frozenset()) | got
                changed = True
        if not changed:
            break
    if len(_PB_CACHE) >= 64:
        _PB_CACHE.clear()
    _PB_CACHE.append((mods, summary))
    return summary


@dataclass(frozen=True)
class ParamBindSite:
    """One call or CREATE that makes one argument the holder of another's place."""

    holder: object  # the holder argument's expression; None = the caller's SELF
    holder_path: str
    source: object  # the source argument's expression; None = the caller's SELF
    source_path: str
    exact: bool
    node: object


def _pick_arg(i: int, args: tuple, recv, on_self: bool):
    """Does:    picks the expression a ParamBind index names at one call.
    When:    collect_param_bind_sites_in.
    Expects: i: a parameter index, -1 for the receiver. args: the call's arguments. recv: its
             receiver expression, or None. on_self: True when the receiver is the caller's SELF.
    Returns: (expression, found): None with found True stands for the caller's own SELF.
    Mutates: nothing.
    Fails:   found is False for an index past the arguments, or -1 on a receiverless call.
    Errors:  never.
    """
    if i < 0:
        return (None, True) if on_self else (recv, recv is not None)
    return (args[i], True) if i < len(args) else (None, False)


def collect_param_bind_sites_in(stmt, summary: dict) -> list:
    """Does:    lists every ParamBindSite one statement's calls and CREATEs make.
    When:    loan_flow._apply_loan, per statement, when a CallCtx carries a summary.
    Expects: stmt: one CFG statement. summary: param_bind_summary's table.
    Returns: a list of ParamBindSites; empty when no callee in the statement binds into a
             parameter, or the summary is empty.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not summary or not is_dataclass(stmt):
        return []
    out: list = []
    for nd in iter_nodes(stmt):
        if not isinstance(nd, (ir.IrCall, ir.IrCreate)):
            continue
        got, args, recv, on_self = _call_lookup(nd, summary)
        for pb in got or ():
            h, hok = _pick_arg(pb.holder, args, recv, on_self)
            s, sok = _pick_arg(pb.source, args, recv, on_self)
            if hok and sok:
                out.append(ParamBindSite(h, pb.holder_path, s, pb.source_path, pb.exact, nd))
    return out


# ── the observation: a NAMED argument reaching a retaining position ──────────
@dataclass(frozen=True)
class RetainSite:
    """One call that hands a named place into a position the callee retains."""

    holder: str | None  # local the constructed/receiving object is bound to
    callee: str  # "Class.INIT" / "Class.method"
    arg_index: int
    source_key: str  # the borrowed place, in loan_flow's key vocabulary
    node: object

    def __str__(self) -> str:
        """Does:    renders the site as one `RETAIN` line for the EV_RETAIN_DUMP report.
        When:    observe_module_retention; refwalk_shadow._cross_module_retention, printing
                 a cross-module dangle.
        Expects: nothing.
        Returns: `RETAIN <callee> arg#<i> borrows <source> into <holder> @ <file>:<line>`,
                 with `<unbound>` for no holder and `?` / 0 for a missing span.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        sp = getattr(self.node, "span", None)
        where = f"{getattr(sp, 'file', '?')}:{getattr(sp, 'line', 0)}"
        held = self.holder or "<unbound>"
        return (
            f"RETAIN {self.callee} arg#{self.arg_index} "
            f"borrows {self.source_key} into {held} @ {where}"
        )


def _named_source_key(expr) -> str | None:
    """Does:    keys the borrowed place of a NAMED argument.
    When:    _collect, for each argument in a retained position and for a call's receiver.
    Expects: expr: an IR expression, or None.
    Returns: loan_flow's source key (`var:<n>` / `self.f.g` / `<base>[#<n>]`).
    Mutates: nothing.
    Fails:   None for a temporary (or anything with no keyable base).
    Errors:  never.

    This is `loan_flow._loan_source_key` verbatim, deliberately — the key strings
    ARE the loan model's vocabulary (`var:<n>` / `self.f.g` / `<base>[#<n>]`), and
    the retained verdicts register these keys into the very lattice that pass owns.
    A private key function here would be a second authority on source identity: one
    that recognised only `IrVarRef` would score every `CREATE ArrayIterator(.storage)`
    as a temporary — 23 sites in the kernel, the iterator-invalidation case,
    silently missing from the count. A field read is a NAMED PLACE.

    A temporary correctly keys to None: that case is E3021's, which fires on
    exactly it, and is why this pass has only the named half to do.
    """
    return _loan_source_key(expr)


def collect_retain_sites(module, summary: dict | None = None) -> list:
    """Does:    collects every RetainSite in `module`'s classes.
    When:    observe_module_retention.
    Expects: module: an IrModule. summary: its module_retaining_summary, or None to
             compute it here.
    Returns: a list of RetainSites; empty when nothing in the summary retains.
    Mutates: nothing; pure observation — no diagnostics, no mutation of the IR.
    Fails:   never.
    Errors:  never.

    NOT CFG-based, on purpose. This answers "how many call sites hand a named
    place into a retained position?" — a question about the program's TEXT. The
    follow-on question the retained verdicts need ("...and is that place then mutated while
    the holder is live?") is a dataflow one and belongs on loan_flow's existing
    release-aware lattice, not on a second walk grown here.
    """
    summary = module_retaining_summary(module) if summary is None else summary
    if not summary:
        return []
    out: list = []
    for c in getattr(module, "classes", ()) or ():
        out.extend(_collect(c, summary))
    return out


def _collect(root, summary: dict) -> list:
    """Does:    walks any IR node for calls and CREATEs that hand a named place into a
             retained position.
    When:    collect_retain_sites (per class) and collect_retain_sites_in (per
             statement).
    Expects: root: any IR node, list or tuple. summary: a non-empty retention summary
             keyed `(class_name, member_name)`.
    Returns: a list of RetainSites, in walk order; empty when none is found.
    Mutates: nothing outside its own list.
    Fails:   a CREATE matches its class's primary INIT (`INIT`) or the `INIT/<arity>` entry
             of the reference walk's summary, never an extra `INIT#<n>`; a node more than 60
             levels deep is not visited.
    Errors:  never.

    ONE body, two entry points — the holder-attribution rule below is the part that is
    easy to get wrong.
    """
    sites: list = []

    def visit(node, holder: str | None):
        """Does:    records a RetainSite for each named argument in a retained position of
                 one CREATE or call.
        When:    walk, at every IrCreate and IrCall.
        Expects: node: an IrCreate or IrCall. holder: the enclosing IrLet's name, or None.
        Returns: nothing.
        Mutates: `sites`, the enclosing _collect's list.
        Fails:   records nothing when the callee does not retain, a retained index is past
                 the arguments, or the argument is a temporary.
        Errors:  never.

        For a CREATE the holder is the enclosing `IrLet`; for a call it is the
        RECEIVER's name, `self` when there is no receiver, or the enclosing binding
        when the receiver is a temporary.
        """
        idx: frozenset[int] | None = None
        callee = ""  # str, not None: `RetainSite.callee` is a plain str,
        # and an unresolved owner should read as "?" in the
        # report rather than widen the field's type.
        args: tuple = ()
        if isinstance(node, ir.IrCreate):
            cname = getattr(getattr(node, "cls", None), "name", None)
            args = getattr(node, "args", ()) or ()
            # the primary INIT, or the INIT of this arity (the reference walk's key)
            idx = summary.get((cname, "INIT")) or summary.get((cname, f"INIT/{len(args)}"))
            callee = f"{cname}.INIT"
        elif isinstance(node, ir.IrCall):
            cid = getattr(node, "callee", None)
            owner = getattr(getattr(cid, "owner", None), "name", None) or getattr(
                cid, "owner", None
            )
            mname = getattr(cid, "name", None)
            idx = summary.get((owner, mname))
            callee, args = f"{owner}.{mname}", getattr(node, "args", ()) or ()
            # For a method call the RECEIVER is the holder — `h->adopt(a)` retains
            # into `h`, whatever enclosing `IrLet` happens to be in scope. Taking
            # the enclosing binding here (as the IrCreate case correctly does)
            # attributes the loan to the wrong lifetime, which is the one thing
            # the retained verdicts must not get wrong: the loan is released at the HOLDER's drop.
            recv_key = _named_source_key(getattr(node, "recv", None))
            holder = (
                recv_key.split(":", 1)[-1]
                if recv_key
                else ("self" if getattr(node, "recv", None) is None else holder)
            )
        if idx:
            for i in sorted(idx):
                if i >= len(args):
                    continue
                key = _named_source_key(args[i])
                if key is not None:
                    sites.append(RetainSite(holder, callee, i, key, node))

    def walk(obj, holder: str | None, depth: int = 0):
        """Does:    descends an IR tree, carrying the nearest enclosing `IrLet` name as the
                 holder, and visits every CREATE and call.
        When:    _collect, from its root; itself, recursively.
        Expects: obj: an IR node, list, tuple or None. holder: the holder in scope, or
                 None. depth: the recursion depth.
        Returns: nothing.
        Mutates: `sites`, through visit.
        Fails:   does nothing for None or past depth 60.
        Errors:  never.
        """
        if obj is None or depth > 60:
            return
        # An `IrLet` names the holder for anything constructed in its initializer:
        # `Holder h := CREATE Holder(a, 8)` binds the retained borrow's lifetime to
        # `h`, which is what a later phase releases at `h`'s IrDrop.
        if isinstance(obj, ir.IrLet):
            holder = getattr(obj, "name", None) or holder
        if isinstance(obj, (ir.IrCreate, ir.IrCall)):
            visit(obj, holder)
        if is_dataclass(obj):
            # Only the fields that can hold an IR node; the type layer holds no call.
            for field_name in child_field_names(type(obj)):
                walk(getattr(obj, field_name, None), holder, depth + 1)
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                walk(x, holder, depth + 1)

    walk(root, None)
    return sites


def collect_retain_sites_in(obj, summary: dict) -> list:
    """Does:    runs the retain-site walk rooted at an arbitrary node — one STATEMENT, for
             the loan dataflow, which asks per statement rather than per module.
    When:    loan_flow._retained_bindings, per statement; refwalk_shadow's
             _cross_module_retention, with a summary built from dependency contracts.
    Expects: obj: an IR node (usually one statement). summary: a retention summary.
    Returns: a list of RetainSites; empty when `summary` is empty.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Shares `collect_retain_sites`'s body deliberately: the holder-attribution rule
    (LET name for a CREATE, RECEIVER for a call) is the part that is easy to get
    wrong and must not exist twice.
    """
    if not summary:
        return []
    return _collect(obj, summary)


# ── the retain-site report ───────────────────────────────────────────────────
def observe_module_retention(module) -> list:
    """Does:    runs the retain-site walk over a module and prints it under `EV_RETAIN_DUMP`.
    When:    verify/driver.py run_verify, on every build (inert).
    Expects: module: an IrModule (the root).
    Returns: the list of RetainSites; empty when nothing retains.
    Mutates: stdout, only under `EV_RETAIN_DUMP`: each retaining position, each site and a
             summary line.
    Fails:   never.
    Errors:  never; it reports no diagnostic.

    Returns even when the dump is off so the walk itself is exercised on every
    real build — the property escape_flow's inert classification establishes,
    and one the pass-unit tests cannot: that the classifier survives the whole
    corpus (kernel + every module).
    """
    summary = module_retaining_summary(module)
    sites = collect_retain_sites(module, summary)
    if os.environ.get("EV_RETAIN_DUMP"):
        for (cname, mname), idx in sorted(summary.items()):
            print(f"RETAIN_POSITION {cname}.{mname} params={sorted(idx)}", flush=True)
        for s in sites:
            print(str(s), flush=True)
        print(f"RETAIN_SUMMARY positions={len(summary)} named_sites={len(sites)}", flush=True)
    return sites
