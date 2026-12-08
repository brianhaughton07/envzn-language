# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/site_marks.py — the TOTAL hazard-site stamp, + its invariant.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# WHY A STAMP AND NOT ANOTHER isinstance CHAIN. Every hazard walk today finds its
# sites by testing shapes it thought of, and across three hazards EIGHT shapes were
# missed and added after the fact — each recorded in the code's own comments, none
# caught by a gate. Three surfaced as crashes; the rest were silent, and hazards 1
# and 3 fail silently by nature (viewMutationLock's measured symptom was NOTHING).
#
# So the walk should READ a classification rather than re-derive one, and the
# classification has to be TOTAL: `SiteMark.UNSET` is the "nobody looked" value, and
# `verify_site_marks` makes a module carrying one fail the build. That is what turns
# a NEW statement type into a build failure rather than a silent omission — the same
# mechanism `verify_call_kind.py` applies to `CallKind`, for the same reason, after
# the same class of defect reached a benchmark's clang invocation with golden,
# smokes, negatives and the battery all green.
#
# TOTALITY IS STRUCTURAL, NOT DILIGENT. The walk reflects over `dataclasses.fields`
# and stamps every IrStmt it reaches, wherever it lives, so a statement type added
# tomorrow is visited with nobody editing this file. Only the CLASSIFIER below names
# shapes, and everything it does not name is stamped NONE — "classified, not a
# hazard site" — which is a decision, unlike UNSET, which is its absence.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses

from typing import TYPE_CHECKING

from .. import nodes as ir
from compiler.common.dataclass_fields import fields_of
from ..ir_walker import child_field_names, is_ir_node

if TYPE_CHECKING:  # IrModule lives in module.py, not nodes.py
    from ..module import IrModule
from compiler.common.resolved_type import TypeKind
from .errors import IrBuildError


def _classify(stmt, *, in_ref_returning_method: bool) -> "tuple[ir.SiteMark, ...]":
    """Does:    classifies one statement as a hazard site: one of the three escape shapes found
             over the staged corpus, or NONE.
    When:    _stamp_any, on every IrStmt it reaches, after the statement's children are stamped.
    Expects: stmt: an IR statement. in_ref_returning_method: True when the nearest enclosing
             declaration returns a REFERENCE.
    Returns: a one-mark tuple: ESCAPE_FIELD_STORE for `.field =@ src` (a self-rooted REFBIND
             IrAssign); ESCAPE_INDEX_REFBIND for `.items[i] =@ src` (a REFBIND IrIndexAssign);
             ESCAPE_REF_RETURN for an IrReturn or IrMultiReturn inside a RETURNS REFERENCE
             method; otherwise NONE, "classified, not a hazard site". Never UNSET.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Counts measured across 13 modules: 25 field-store · 59
    reference-RETURNING methods · 0 IrIndexAssign REFBIND · 0 IrLambda. The
    index-refbind arm therefore stamps nothing today — it is here because
    `IrIndexAssign` is NOT a subclass of `IrAssign` (both derive from IrStmt) yet
    carries the same `AssignKind.REFBIND`, so `.items[i] =@ src` is structurally
    invisible to `escape_flow._is_field_store`. Zero instances is why that hole is
    latent rather than live, and stamping it now is what stops the first
    instance from being silent.
    """
    # `.field =@ src` — the shape escape_flow finds today.
    if (
        isinstance(stmt, ir.IrAssign)
        and getattr(stmt, "self_root", False)
        and stmt.kind == ir.AssignKind.REFBIND
    ):
        return (ir.SiteMark.ESCAPE_FIELD_STORE,)

    # `.items[i] =@ src` — same kind, different node, invisible to the predicate.
    if isinstance(stmt, ir.IrIndexAssign) and getattr(stmt, "kind", None) == ir.AssignKind.REFBIND:
        return (ir.SiteMark.ESCAPE_INDEX_REFBIND,)

    # RETURN of a reference out of a RETURNS REFERENCE method — 59 such methods
    # exist and the field-store predicate cannot see any of them.
    if in_ref_returning_method and isinstance(stmt, (ir.IrReturn, ir.IrMultiReturn)):
        return (ir.SiteMark.ESCAPE_REF_RETURN,)

    return (ir.SiteMark.NONE,)


def _declares_a_return(v) -> bool:
    """Does:    tests whether `v` introduces a new return context: only a node that DECLARES a
             return type does.
    When:    _stamp_any, on every node it enters, to decide whether the return context changes
             there.
    Expects: v: any value found in an IR field.
    Returns: True for an IR node that is not a statement and has a `return_type` attribute; False
             for everything else, including a clause, an INIT and a CLEANUP body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    This predicate supplies context and nothing else — `_stamp_any` stamps every
    statement it reaches regardless. Getting that separation right took three
    tries, and each wrong version failed differently:

    1. "has a body AND a return_type" — excluded every INIT, whose body then went
       unstamped. (Fixed by separating stamping from context, not by widening
       this.)
    2. "has a body, and is not a statement" — matched `IrClause`, the IF/ELSE
       branch node, which owns a `body` and is not an `IrStmt`. Entering a
       clause therefore RESET the context to False, so a `RETURN .owned` inside
       an `IF` in a RETURNS REFERENCE method was marked NONE. A wrong mark, not
       a missing one: totality stayed green and the escape went silent.
    3. this one — a node introduces a return context iff it declares a return
       type. INIT and CLEANUP declare none and correctly INHERIT False from the
       module root, since neither can return a reference; a clause declares none
       either, so it inherits whatever its enclosing method established.

    The through-line: only *narrow* on evidence. A node that says nothing about
    returns must not be read as saying "no reference is returned here".
    """
    return is_ir_node(v) and not isinstance(v, ir.IrStmt) and hasattr(v, "return_type")


def _returns_reference(method) -> bool:
    """Does:    tests whether a declaration's return type is a REFERENCE.
    When:    _stamp_any, on a node _declares_a_return accepted, to set the return context for its
             subtree.
    Expects: method: a node with a `return_type`, which may be None.
    Returns: True when the return type's kind is REFERENCE; False when it is anything else or
             None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    rt = getattr(method, "return_type", None)
    return rt is not None and getattr(rt, "kind", None) == TypeKind.REFERENCE


def _stamp_any(node, ref_ret: bool = False):
    """Does:    stamps every IrStmt in `node`'s subtree with its site marks, bottom-up, carrying the
             return context down.
    When:    _stamp_field, for each value it reaches, starting from stamp_site_marks.
    Expects: node: any value found in an IR field. ref_ret: whether the enclosing declaration
             returns a REFERENCE; False at the module root, which is right for an INIT or a
             CLEANUP.
    Returns: the node with its stamped children and, when it is a statement, its marks; the same
             object when nothing changed. A value that is not an IR node is returned as given.
    Mutates: nothing; changed nodes are replaced with dataclasses.replace.
    Fails:   never.
    Errors:  never.

    NO STATEMENT NEEDS A METHOD TO BE STAMPED. An earlier cut stamped only what
    it found under a method-like node, and the kernel promptly produced 25
    statements it never reached: `IrClass.cleanup` is `tuple[IrStmt, ...]` — a
    bare statement tuple, no wrapper — so every CLEANUP block in the Atomic
    family went unstamped. The verifier caught it on the first kernel build.

    That is the second assumption this file has had to give up (the first was
    "a body implies a return type", which excluded INIT), and both were the same
    mistake: reasoning about where statements are ALLOWED to live instead of
    walking to wherever they DO live. So the rule now is simply — recurse
    everywhere, stamp every statement, and let the context be whatever the
    nearest enclosing declaration says. `ref_ret` defaults to False, which is
    correct for a CLEANUP: it returns nothing, so no RETURN in it can escape a
    reference.
    """
    if _declares_a_return(node):
        ref_ret = _returns_reference(node)

    if not is_ir_node(node):
        return node

    changes = {}
    # Only the fields that can hold a node; a statement is never in the type layer.
    for field_name in child_field_names(type(node)):
        v = getattr(node, field_name)
        nv = _stamp_field(v, ref_ret)
        if nv is not v:
            changes[field_name] = nv
    if changes:
        node = dataclasses.replace(node, **changes)

    if isinstance(node, ir.IrStmt):
        want = _classify(node, in_ref_returning_method=ref_ret)
        if node.marks != want:
            node = dataclasses.replace(node, marks=want)
    return node


def _stamp_field(v, ref_ret: bool):
    """Does:    stamps one field value, which is a node or a tuple of values.
    When:    stamp_site_marks, on each module field, and _stamp_any, on each child field; itself,
             for a nested tuple.
    Expects: v: a field value. ref_ret: the return context, as in _stamp_any.
    Returns: the stamped value. A tuple comes back as the same object when no element changed, so
             a no-op stamp keeps the tree `is`-equal.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(v, tuple):
        parts = tuple(_stamp_field(x, ref_ret) for x in v)
        return parts if any(a is not b for a, b in zip(parts, v)) else v
    return _stamp_any(v, ref_ret)


def stamp_site_marks(root: "IrModule") -> "IrModule":
    """Does:    stamps every statement in `root` with its site marks.
    When:    build_ir, on the final tree of the root module and of each dependency, after
             verify_call_kinds and before verify_site_marks.
    Expects: root: an IrModule.
    Returns: a new module, or `root` unchanged when no mark changed. Identity-preserving where
             nothing changed, so a no-op stamp leaves the tree `is`-equal and golden
             byte-identical.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    changes: dict = {}
    for f in fields_of(root):
        v = getattr(root, f.name)
        nv = _stamp_field(v, False)
        if nv is not v:
            changes[f.name] = nv
    return dataclasses.replace(root, **changes) if changes else root


def verify_site_marks(root: "IrModule") -> None:
    """Does:    checks that a well-formed module contains no UNSET statement, and fails the build if
             it does.
    When:    build_ir, right after stamp_site_marks, on the root module and on each dependency.
    Expects: root: an IrModule, already stamped.
    Returns: nothing.
    Mutates: nothing; one read-only walk.
    Fails:   never.
    Errors:  IrBuildError naming the count and up to five offending statements with their spans;
             the stage guard reports it as E9039, so the build fails.

    Reflective for the same reason `_stamp_any` is: a checker that enumerates the
    fields it knows about can only ever confirm the stamper covered the fields the
    checker also knows about.
    """
    bad = []
    for node in _iter_stmts(root):
        if ir.SiteMark.UNSET in (node.marks or ()):
            bad.append((type(node).__name__, getattr(node, "span", None)))
    if bad:
        head = bad[:5]
        detail = "; ".join(
            f"{tn}{(' at ' + str(sp.file) + ':' + str(sp.line)) if sp is not None else ''}"
            for tn, sp in head
        )
        raise IrBuildError(
            f"{len(bad)} statement(s) reached verify with SiteMark.UNSET — the "
            f"site stamper is not total. First: {detail}"
            + (f" (+{len(bad) - len(head)} more)" if len(bad) > len(head) else "")
            + ". A new IrStmt type arrives UNSET by design: classify it in "
            "build_ir/site_marks.py::_classify rather than widening a consumer's "
            "isinstance chain."
        )


def _iter_stmts(node):
    """Does:    yields every IrStmt in `node`'s subtree, `node` itself first when it is one.
    When:    verify_site_marks, over a module; build_site_index, over one member or CLEANUP body;
             itself, for each child.
    Expects: node: an IR node, an IrModule or a _CleanupBody (a dataclass the field reflection
             understands).
    Returns: a generator of statements, in walk order.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(node, ir.IrStmt):
        yield node
    for field_name in child_field_names(type(node)):
        v = getattr(node, field_name, None)
        for x in v if isinstance(v, tuple) else (v,):
            if is_ir_node(x):
                yield from _iter_stmts(x)


# ── the module-level site index (and the retention summary) ───────────────────
#
# LAYERING NOTE, labelled rather than left to be discovered: `shape_peel` lives
# under `verify/` and this is `build_ir/`, so the import runs against the phase
# order. It is taken deliberately and narrowly — `shape_peel` imports nothing but
# `evir.nodes` (a pure node-reading leaf, no verify state, no cycle), and the
# alternative is a THIRD copy of "see through the reference-source
# transitions", which is the duplication this file has already been bitten by
# twice. The right long-term home is the shared root beside `compiler/common/retention.py`
# — the same argument that put the retention RULE there — and relocating it is a
# separate change, not a silent side effect of this one.
from compiler.evir.shape_peel import peel as _peel  # noqa: E402
from compiler.common import retention as _retention


def _field_path(stmt) -> str:
    """Does:    spells the path of a field store, `self.x.y`; mirrors `escape_flow._field_path`.
    When:    build_site_index, for an ESCAPE_FIELD_STORE entry.
    Expects: stmt: a field-store IrAssign with `name` and `chain`.
    Returns: "self." followed by the dotted name and chain; "self." alone when both are missing.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A SPELLING, not a decision — the two may not drift on what a path looks like,
    but nothing here judges whether the store is safe. Contrast `param_index`
    below, which is a decision and is therefore delegated.
    """
    chain = getattr(stmt, "chain", ()) or ()
    return "self." + ".".join([getattr(stmt, "name", ""), *chain])


def _source_name(stmt) -> str:
    """Does:    names the local a site statement takes its value from, seen through the
             reference-source transitions.
    When:    build_site_index, for each marked statement.
    Expects: stmt: a statement; its `value`, if any, is peeled with shape_peel.peel.
    Returns: the IrVarRef's name when the peeled value is one; "" otherwise, including for a
             statement with no value.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    src = _peel(getattr(stmt, "value", None))
    return src.name if isinstance(src, ir.IrVarRef) else ""


def _members_of(host):
    """Does:    yields (name, node-or-body) for everything in `host` that owns statements: the INIT,
             each extra INIT, each method and the CLEANUP.
    When:    build_site_index, for each host.
    Expects: host: a class, namespace, interface, struct or conversion IR node.
    Returns: a generator of pairs. An INIT with no name is named "INIT", a method with none "?",
             and the CLEANUP comes as "CLEANUP" wrapped in a _CleanupBody. Operators and helpers
             are not yielded.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    CLEANUP is included as a synthetic member, because `IrClass.cleanup` is a bare
    `tuple[IrStmt, ...]` with no declaration node — the same shape that made the
    first stamper miss 25 statements. A site index that skipped it would carry the
    same hole one level up.
    """
    init = getattr(host, "init", None)
    if init is not None:
        yield getattr(init, "name", "INIT") or "INIT", init
    for extra in getattr(host, "extra_inits", None) or ():
        yield getattr(extra, "name", "INIT") or "INIT", extra
    for m in getattr(host, "methods", None) or ():
        yield getattr(m, "name", "?"), m
    cleanup = getattr(host, "cleanup", None) or ()
    if cleanup:
        yield "CLEANUP", _CleanupBody(body=tuple(cleanup))


@dataclasses.dataclass(frozen=True)
class _CleanupBody:
    """A CLEANUP block wearing a member's shape, so one walk handles both.

    A DATACLASS deliberately: `_iter_stmts` reflects over `dataclasses.fields`, so
    a plain object with `__slots__` walked fine as a child and blew up as a root.
    Giving it the shape the walk already understands is cheaper than teaching the
    walk about a second kind of node — and a special case here would be the third
    time this file paid for one.

    It declares no parameters, which is correct: a CLEANUP takes none, so it can
    retain none, and `retaining_indices` over an empty name list returns empty.
    """

    body: tuple = ()
    params: tuple = ()


def build_site_index(root: "IrModule") -> "tuple[ir.SiteEntry, ...]":
    """Does:    gathers every marked statement in `root` into the flat module-level site
             index.
    When:    build_ir, after verify_site_marks, on the root module and on each dependency; the
             index feeds build_contracts.
    Expects: root: an IrModule already stamped by stamp_site_marks.
    Returns: a tuple of SiteEntry, one per mark on each statement marked neither NONE nor UNSET:
             its host id, member name, field path (for a field store only, else ""), the retained
             parameter's position or None, and span. Empty when the module has no site.
    Mutates: nothing.
    Fails:   never; a site whose source is not a retained parameter gets param_index None.
    Errors:  never.

    Runs AFTER `stamp_site_marks`, over the stamped tree, so the index and the
    statements can never disagree about what a site is — the index reports marks,
    it does not re-derive them.

    `param_index` routes through `compiler.common.retention.retaining_indices`, THE rule
    both `analyze/` and `verify/` already call. This is the third caller and it
    must not become a third opinion: a site's source name is matched against the
    member's parameters, and the position is recorded only if the shared rule
    agrees it is retained. Re-implementing "a parameter that is the source of a
    self-field REFBIND is retained" here is exactly the mistake of a second
    blittability walk, which re-derives the rule and disagrees on 26 of 98 types.
    """
    out: list = []
    for hf in ("classes", "namespaces", "interfaces", "structs", "conversions"):
        for host in getattr(root, hf, None) or ():
            hid = getattr(host, "id", None)
            for mname, member in _members_of(host):
                names = [getattr(p, "name", "") for p in (getattr(member, "params", None) or ())]
                sites = [
                    (s, _source_name(s))
                    for s in _iter_stmts(member)
                    if ir.SiteMark.NONE not in (s.marks or ())
                    and ir.SiteMark.UNSET not in (s.marks or ())
                ]
                if not sites:
                    continue
                retained = _retention.retaining_indices(names, [src for _s, src in sites if src])
                for stmt, src in sites:
                    idx = names.index(src) if src in names else None
                    if idx is not None and idx not in retained:
                        idx = None  # the shared rule declined it
                    for mk in stmt.marks or ():
                        out.append(
                            ir.SiteEntry(
                                mark=mk,
                                host=hid,
                                member=mname,
                                field_path=(
                                    _field_path(stmt)
                                    if mk is ir.SiteMark.ESCAPE_FIELD_STORE
                                    else ""
                                ),
                                param_index=idx,
                                span=getattr(stmt, "span", None),
                            )
                        )
    return tuple(out)
