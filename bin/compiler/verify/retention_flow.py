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

from compiler.common.dataclass_fields import fields_of, is_dataclass
from compiler.evir.ir_walker import child_field_names

from compiler.common import retention as _retention
from ..evir import nodes as ir
from .loan_flow import _loan_source_key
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
    for st in _iter_stmts(getattr(member, "body", None)):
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


def _iter_stmts(body):
    """Does:    yields every statement in `body`, recursing into whatever nested bodies a
             statement carries.
    When:    _refbind_source_names.
    Expects: body: a sequence of IR statements, or None.
    Returns: a generator, each statement before its nested ones; a nested body is any
             dataclass field holding a non-empty list/tuple whose first element is an
             IrStmt.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Deliberately structural rather than CFG-based: a retaining store is a property of
    the BODY, not of any path through it — a `.f =@ p` inside an `IF` retains just as
    surely as one at the top level.
    """
    for s in body or ():
        yield s
        if is_dataclass(s):
            for f in fields_of(s):
                v = getattr(s, f.name, None)
                if isinstance(v, (list, tuple)) and v and isinstance(v[0], ir.IrStmt):
                    yield from _iter_stmts(v)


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
