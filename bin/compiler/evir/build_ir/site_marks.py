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
    """The three escape shapes P0.9 enumerated over the staged corpus, plus NONE.

    Counts measured 2026-09-02 across 13 modules: 25 field-store · 59
    reference-RETURNING methods · 0 IrIndexAssign REFBIND · 0 IrLambda. The
    index-refbind arm therefore stamps nothing today — it is here because
    `IrIndexAssign` is NOT a subclass of `IrAssign` (both derive from IrStmt) yet
    carries the same `AssignKind.REFBIND`, so `.items[i] =@ src` is structurally
    invisible to `escape_flow._is_field_store`. Zero instances is why that hole is
    latent rather than live, and stamping it now is what stops the first instance
    from being silent.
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
    """Does `v` introduce a new return context? Only a node that DECLARES a return.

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
    rt = getattr(method, "return_type", None)
    return rt is not None and getattr(rt, "kind", None) == TypeKind.REFERENCE


def _stamp_any(node, ref_ret: bool = False):
    """Stamp every IrStmt in `node`'s subtree, bottom-up, carrying return context.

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
    if isinstance(v, tuple):
        parts = tuple(_stamp_field(x, ref_ret) for x in v)
        return parts if any(a is not b for a, b in zip(parts, v)) else v
    return _stamp_any(v, ref_ret)


def stamp_site_marks(root: "IrModule") -> "IrModule":
    """Stamp every statement in `root`. Returns a new module (or `root` unchanged).

    Identity-preserving where nothing changed, so a no-op stamp leaves the tree
    `is`-equal and golden byte-identical.
    """
    changes: dict = {}
    for f in fields_of(root):
        v = getattr(root, f.name)
        nv = _stamp_field(v, False)
        if nv is not v:
            changes[f.name] = nv
    return dataclasses.replace(root, **changes) if changes else root


def verify_site_marks(root: "IrModule") -> None:
    """A well-formed module contains no UNSET statement. FAILS THE BUILD if it does.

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
    if isinstance(node, ir.IrStmt):
        yield node
    for field_name in child_field_names(type(node)):
        v = getattr(node, field_name, None)
        for x in v if isinstance(v, tuple) else (v,):
            if is_ir_node(x):
                yield from _iter_stmts(x)


# ── the module-level site index (S0 D11 + §G.1's retention summary) ──────────
#
# LAYERING NOTE, labelled rather than left to be discovered: `shape_peel` lives
# under `verify/` and this is `build_ir/`, so the import runs against the phase
# order. It is taken deliberately and narrowly — `shape_peel` imports nothing but
# `evir.nodes` (a pure node-reading leaf, no verify state, no cycle), and the
# alternative is a THIRD copy of "see through the #48 reference-source
# transitions", which is the duplication this file has already been bitten by
# twice. The right long-term home is the shared root beside `compiler/common/retention.py`
# — the same argument that put the retention RULE there — and relocating it is a
# separate change, not a silent side effect of this one.
from compiler.evir.shape_peel import peel as _peel  # noqa: E402
from compiler.common import retention as _retention


def _field_path(stmt) -> str:
    """ "self.x.y" for a field store. Mirrors `escape_flow._field_path`.

    A SPELLING, not a decision — the two may not drift on what a path looks like,
    but nothing here judges whether the store is safe. Contrast `param_index`
    below, which is a decision and is therefore delegated.
    """
    chain = getattr(stmt, "chain", ()) or ()
    return "self." + ".".join([getattr(stmt, "name", ""), *chain])


def _source_name(stmt) -> str:
    src = _peel(getattr(stmt, "value", None))
    return src.name if isinstance(src, ir.IrVarRef) else ""


def _members_of(host):
    """(name, node-or-body) for everything in `host` that owns statements.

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
    """Gather every marked statement in `root` into the flat module-level index.

    Runs AFTER `stamp_site_marks`, over the stamped tree, so the index and the
    statements can never disagree about what a site is — the index reports marks,
    it does not re-derive them.

    `param_index` routes through `compiler.common.retention.retaining_indices`, THE rule
    both `analyze/` and `verify/` already call. This is the third caller and it
    must not become a third opinion: a site's source name is matched against the
    member's parameters, and the position is recorded only if the shared rule
    agrees it is retained. Re-implementing "a parameter that is the source of a
    self-field REFBIND is retained" here is exactly the mistake the Part-D.3 spike
    made when it re-derived blittability and disagreed on 26 of 98 types.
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
