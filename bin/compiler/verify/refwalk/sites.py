# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/refwalk/sites.py — step 1: the suspicious list.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.refwalk.sites
#
# THE ONLY DEFINITION OF "A REFERENCE SITE", and that is the point of putting it in
# one file. `index_methods` once had five copies and two had DRIFTED — build_ir
# indexed interfaces and dep modules, verify did not, so the same call resolved to
# params in one phase and to None in the other. The site index has its own version of
# the same problem today: it stamps 107 ESCAPE_REF_RETURN where only 45 of those
# returns are reference-typed, because it selected on the method SIGNATURE rather
# than on the returned expression.
#
# So there is one collector, and its independent check is
# `tests/data/build_inventory.py` — a separate traversal, written before this
# module existed, run live beside it by `tests/test_refwalk_sites.py`.
# ─────────────────────────────────────────────────────────────────────────────
"""Collect every REFERENCE site in a module — the default-deny suspicious list."""

from __future__ import annotations

from dataclasses import dataclass

from compiler.evir.ir_walker import iter_nodes
from compiler.common.resolved_type import TypeKind
from ...evir import nodes as ir


@dataclass(frozen=True)
class RefSite:
    """One place a borrow exists. `kind` is where it lives, not what it borrows.

    SIX KINDS, because each is rooted differently in step 3:

      FIELD         a class holds a borrow structurally — the holder's lifetime bounds it
      FIELD-REBIND  `.field =@ src` — the statement that PUTS a borrow in a field
      PARAM         handed in; the origin is in the CALLER, so this yields an OBLIGATION
      RETURN        handed out; the `leak()` shape
      LOCAL         `REFERENCE T x =@ ...` bound at its declaration
      LOCAL-REBIND  `=@` onto an existing local
    """

    module: str
    owner: str  # declaring class
    member: str  # method / INIT name; '' for a field declaration
    kind: str
    name: str
    span: object = None
    # WHICH declaration, when a name has several. `DataFrame.select` ships twice, and
    # `(owner, member)` names both — so the walk resolved a site's body to the FIRST
    # overload and the second's `=@` was invisible in it. The position in the class's
    # member list is stable and is built identically by the body map, so the two
    # agree without either needing `id()` (which `test_nid_grep_zero` forbids).
    ordinal: int = 0


def _is_ref(t) -> bool:
    """Does:    tests whether a type is a REFERENCE.
    When:    collect_sites, on each field, parameter, return and local type it meets.
    Expects: t: a ResolvedType, or None.
    Returns: True when its kind is TypeKind.REFERENCE; False otherwise, None included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return getattr(t, "kind", None) is TypeKind.REFERENCE


def collect_sites(module, module_name: str) -> tuple:
    """Does:    collects every REFERENCE site in a module: the default-deny suspicious list.
    When:    refwalk.walk, step 1, before the sites are ordered; also the refwalk site tests.
    Expects: module: the IrModule whose classes are read. module_name: the name stamped on
             each site.
    Returns: a tuple of RefSites, class by class: REFERENCE fields (member ""), then for each
             INIT, extra INIT and method, numbered by `ordinal` in that order, its REFERENCE
             parameters, REFERENCE returns (`<ret>` when unnamed, `<extra>` for an unnamed
             extra return), and each `=@` or REFERENCE-typed local (LOCAL), field rebind
             (FIELD-REBIND) or local rebind (LOCAL-REBIND) in its body.
    Mutates: nothing.
    Fails:   never; a class or member missing a name is recorded as "?".
    Errors:  never.

    WIDE BY CONSTRUCTION. A site is included because it IS a reference, never because
    it looks dangerous — the dangerous/safe judgement is step 4's, and making it here
    would bury the population the walk is supposed to account for.
    """
    out: list = []
    for cl in getattr(module, "classes", ()) or ():
        cn = getattr(getattr(cl, "id", None), "name", "?")

        for f in getattr(cl, "fields", ()) or ():
            if _is_ref(getattr(f, "type", None)):
                out.append(
                    RefSite(
                        module_name,
                        cn,
                        "",
                        "FIELD",
                        getattr(f, "name", "?"),
                        getattr(f, "span", None),
                    )
                )

        members = (
            [("INIT", getattr(cl, "init", None))]
            + [("INIT", x) for x in (getattr(cl, "extra_inits", ()) or [])]
            + [(getattr(x, "name", "?"), x) for x in (getattr(cl, "methods", ()) or [])]
        )
        for ordinal, (mn, d) in enumerate(members):
            if d is None:
                continue
            for p in getattr(d, "params", ()) or ():
                if _is_ref(getattr(p, "type", None)):
                    out.append(
                        RefSite(
                            module_name,
                            cn,
                            mn,
                            "PARAM",
                            getattr(p, "name", "?"),
                            getattr(d, "span", None),
                            ordinal,
                        )
                    )
            if _is_ref(getattr(d, "return_type", None)):
                out.append(
                    RefSite(
                        module_name,
                        cn,
                        mn,
                        "RETURN",
                        getattr(d, "return_name", None) or "<ret>",
                        getattr(d, "span", None),
                        ordinal,
                    )
                )
            for er in getattr(d, "extra_returns", ()) or []:
                if _is_ref(getattr(er, "type", er)):
                    out.append(
                        RefSite(
                            module_name,
                            cn,
                            mn,
                            "RETURN",
                            getattr(er, "name", "<extra>"),
                            getattr(d, "span", None),
                            ordinal,
                        )
                    )
            for s in getattr(d, "body", ()) or ():
                for nd in iter_nodes(s):
                    if isinstance(nd, ir.IrLet) and (
                        nd.kind == ir.AssignKind.REFBIND or _is_ref(nd.type)
                    ):
                        out.append(
                            RefSite(
                                module_name,
                                cn,
                                mn,
                                "LOCAL",
                                nd.name,
                                getattr(nd, "span", None),
                                ordinal,
                            )
                        )
                    elif isinstance(nd, ir.IrAssign) and nd.kind == ir.AssignKind.REFBIND:
                        kind = "FIELD-REBIND" if getattr(nd, "self_root", False) else "LOCAL-REBIND"
                        out.append(
                            RefSite(
                                module_name,
                                cn,
                                mn,
                                kind,
                                nd.name,
                                getattr(nd, "span", None),
                                ordinal,
                            )
                        )
    return tuple(out)
