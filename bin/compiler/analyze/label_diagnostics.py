# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/label_diagnostics.py — #69 LABEL: the rules that keep it structured.
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# Module:   compiler.analyze.label_diagnostics
# ── Purpose ──────────────────────────────────────────────────────────────────
#   `LABEL <name> <loop-or-block>` plus `BREAK <name>` / `CONTINUE <name>` is a
#   constrained, verifiable subset of what `goto` does, and this pass is what
#   makes that claim true rather than aspirational. Envzn omits `goto` on
#   purpose; a labelled jump earns its place ONLY because every one of these
#   holds, so each is a hard error and none is advisory:
#
#     rule 7  the label must LEXICALLY ENCLOSE the jump          -> E4023
#     rule 6  CONTINUE's label must name a LOOP, not a block     -> E4035
#     rule 5  no crossing PARALLEL / CONCURRENT / LAMBDA         -> E4036
#     rule 4  no labelled jump inside a FINALLY                  -> E4037
#     rule 8  a label name is UNIQUE WITHIN THE CLASS, and may not
#             collide with an in-scope variable or parameter          -> E4038
#
#   Rule 8 is deliberately STRICTER than the block scoping rule 1 gives the
#   label itself (Brian, 2026-08-18). A label's EXTENT is still just the block it
#   prefixes, and a jump still reaches only a lexically enclosing label — a
#   BREAK can never land in another method. But the NAME is claimed for the whole
#   class file, so `scan` may not appear on two loops even in different methods.
#   The reason is *readable*: searching a class for `scan` finds exactly one
#   declaration, and no reader ever has to work out WHICH `scan` a jump means.
#
#   Rule 3 (unwinding runs every destructor and every CLEANUP) is NOT enforced
#   here: it is discharged by the lowering. `CLEANUP` compiles to a real C++
#   destructor, and a `goto` out of a scope runs destructors in reverse
#   declaration order — measured in Phase 0 rather than assumed.
#
#   Rule 5 exists BECAUSE Envzn's concurrency is block-structured. In Go, Java,
#   Rust and Swift the concurrent body is a function literal, so an outer label
#   is simply not in lexical scope and the hazard cannot be written. Envzn's
#   `PARALLEL { … }` is a block nested in the enclosing method, so the label IS
#   in scope and the prohibition has to be explicit.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.label_diagnostics — enforce the #69 LABEL rules."""

from __future__ import annotations

import dataclasses

from compiler.common import ces
from compiler.common import ast_nodes as _ast_nodes
from compiler.common.ast_node_index import group_by_node
from compiler.analyze.control_flow_scope import body_owner, index_for, owner_class

# Statement types that OPEN a boundary a labelled jump may not cross (rule 5).
_BOUNDARY = {"ConcurrentStmt": "concurrent", "ParallelStmt": "parallel"}
# Nodes carrying a label, by construction of parse_label_stmt.
_LOOPY = {
    "ForStmt",
    "ForInStmt",
    "CStyleForStmt",
    "WhileStmt",
    "UntilStmt",
    "DoWhileStmt",
    "RepeatStmt",
}


def _loc(node, src):
    """The location triple every report here shares. Deliberately does NOT take
    the code: run_diagnostic_protocol CHECK E counts `report_*` calls whose code
    is a VARIABLE, because CHECK B can only validate literals against the
    catalog. A helper that forwarded the code would hide all five of this pass's
    diagnostics from that check at once."""
    return (
        (getattr(node, "source_file", "") or src),
        getattr(node, "line", 0),
        getattr(node, "col", 0),
    )


_JUMPS = ("BreakStmt", "ContStmt")
# Every statement kind that can DECLARE a label: each AST node with a `label`
# field except the two jumps, whose `label` NAMES a target. Derived from the AST
# rather than listed, so a new labelled statement kind is checked the day it is
# added (a hand-kept list is how the old walker's field names went stale).
_LABEL_DECLARERS = tuple(
    sorted(
        name
        for name, cls in vars(_ast_nodes).items()
        if isinstance(cls, type)
        and dataclasses.is_dataclass(cls)
        and "label" in {f.name for f in dataclasses.fields(cls)}
        and name not in _JUMPS
    )
)


def _path_to_member(index, entry, member):
    """(entry, parent_entry) links from `entry` up to (not past) `member`,
    innermost first."""
    links = []
    cur = entry
    while cur is not None and cur.node is not member:
        parent = index.entry_of(cur.parent) if cur.parent is not None else None
        links.append((cur, parent))
        cur = parent
    return links


def _lexical_state(index, entry, member):
    """What the old recursive walk carried down to `entry`: the live labels
    (name -> names-a-LOOP, innermost wins), whether a FINALLY body encloses it,
    the innermost crossing-forbidden boundary, and the in-scope ordinary names
    (parameters + VarDecls that precede the path in each enclosing block)."""
    links = _path_to_member(index, entry, member)
    live: dict = {}
    in_finally = False
    boundary = None
    names = {getattr(p, "name", None) for p in (getattr(member, "params", None) or ())}
    names.discard(None)
    for cur, parent in reversed(links):  # outermost first
        if cur is not entry:
            kind = cur.kind
            own = None if kind in _JUMPS else getattr(cur.node, "label", None)
            if own is not None:
                live = dict(live)
                live[own] = kind in _LOOPY
            if kind in _BOUNDARY:
                boundary = _BOUNDARY[kind]
        if cur.field_name == "finally_body":
            in_finally = True
        block = getattr(cur.parent, cur.field_name or "", None)
        if isinstance(block, list):
            for st in block:
                if st is cur.node:
                    break
                if type(st).__name__ == "VarDecl" and getattr(st, "name", None):
                    names.add(st.name)
    return live, in_finally, boundary, names


_LOOP_KINDS = frozenset(
    {
        "WhileStmt",
        "UntilStmt",
        "DoWhileStmt",
        "RepeatStmt",
        "ForStmt",
        "ForInStmt",
        "ForEachStmt",
        "LoopIterStmt",
        "CStyleForStmt",
    }
)


def _in_a_loop(index, entry, member) -> bool:
    """Is there a loop between `entry` and its body's owner (no LAMBDA between)?"""
    for anc in index.ancestors(entry):
        if anc.node is member or type(anc.node).__name__ == "LambdaExpr":
            return False
        if type(anc.node).__name__ in _LOOP_KINDS:
            return True
    return False


def _vouch(program, node, claim_name: str) -> None:
    """The positive branch (Phase 9 of 11, step 4), where the claim is owed."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(node) or not ledger.entry_of(node).owes(claim_name):
        return
    from compiler.analyze.acceptance import obligations
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, node, getattr(obligations, claim_name), "labels")


def diagnose_labels(program, src: str = "", index=None) -> None:
    """Entry point. Two passes per class, because the two halves of rule 8 have
    different extents: name uniqueness is CLASS-WIDE, jump resolution is LEXICAL.

    Phase 7 of 11, step 3: the label declarations and the jumps come from the
    node index — every executable body (METHODs, INITs, CONVERSIONS operators,
    CLEANUP), every block within it. The lexical state each rule needs is read
    off the parent chain instead of being threaded down a walk. The old walker
    named six block fields that no AST node has and missed the four that hold
    IF/ELSE-IF/MATCH/RECOVER bodies, so a label or a jump inside any of them was
    never checked."""
    index = index_for(program, index, src)
    events = index.nodes_of_kind((*_JUMPS, *_LABEL_DECLARERS))
    class_events_all = []
    for e in events:
        member = body_owner(index, e)
        if member is None:
            continue
        class_events_all.append((e, member, owner_class(index, member)))
    by_class = group_by_node(class_events_all, key=lambda t: t[2])

    for _cls, class_triples in by_class:
        class_events = [(e, member) for e, member, _c in class_triples]
        # (1) class-wide uniqueness. Report every occurrence after the first, so
        # a name used three times reports twice and the developer sees each site.
        seen: set = set()
        for e, _member in class_events:
            if e.kind in _JUMPS:
                continue
            name = getattr(e.node, "label", None)
            if name is None:
                continue
            if name in seen:
                if ces._ces:
                    _f, _l, _c = _loc(e.node, src)
                    ces._ces.report_error(
                        4038,
                        _f,
                        _l,
                        _c,
                        at=e.node,
                        detail=f"`{name}` is already used as a label in this class",
                    )
            seen.add(name)
        # (2) the lexical rules — enclosure, CONTINUE-names-a-loop, boundaries,
        # FINALLY — since a jump reaches only what encloses it.
        for e, member in class_events:
            st = e.node
            kind = e.kind
            if kind in _JUMPS:
                lbl = getattr(st, "label", None)
                if lbl is None and kind == "ContStmt" and _in_a_loop(index, e, member):
                    _vouch(program, st, "LABEL_NAMES_LOOP")  # the nearest loop
                if lbl is None or not ces._ces:
                    continue
                live, in_finally, boundary, _names = _lexical_state(index, e, member)
                if in_finally:
                    _f, _l, _c = _loc(st, src)
                    ces._ces.report_error(4037, _f, _l, _c, at=st)
                elif lbl not in live:
                    # Not lexically enclosing. A label that exists elsewhere in
                    # the method is the same error as one that does not exist at
                    # all — enclosure is the property, not existence.
                    _f, _l, _c = _loc(st, src)
                    ces._ces.report_error(4023, _f, _l, _c, at=st)
                elif boundary is not None:
                    _f, _l, _c = _loc(st, src)
                    ces._ces.report_error(4036, _f, _l, _c, at=st, situation=boundary)
                elif kind == "ContStmt" and not live[lbl]:
                    _f, _l, _c = _loc(st, src)
                    ces._ces.report_error(4035, _f, _l, _c, at=st)
                elif kind == "ContStmt":
                    _vouch(program, st, "LABEL_NAMES_LOOP")  # a live loop's label
                continue
            own = getattr(st, "label", None)
            if own is None:
                _vouch(program, st, "LABEL_WELLFORMED")  # no label to clash
                continue
            # label-vs-VARIABLE/PARAMETER only. Label-vs-label duplicates are
            # class-wide and reported in pass (1).
            _live, _in_finally, _boundary, names = _lexical_state(index, e, member)
            if (
                own not in names
                and sum(
                    1
                    for x, _m in class_events
                    if x.kind not in _JUMPS and getattr(x.node, "label", None) == own
                )
                == 1
            ):
                _vouch(program, st, "LABEL_WELLFORMED")
            if own in names and ces._ces:
                _f, _l, _c = _loc(st, src)
                ces._ces.report_error(
                    4038, _f, _l, _c, at=st, detail=f"`{own}` is already an in-scope name"
                )


# ── DEAD-CANDIDATE 2026-10-06 — the hand-rolled walker this pass used before
# the node index (compiler stage restructure, Phase 7 of 11, step 3). Replaced,
# not merely unused: the pass now reads its statements from `ctx.node_index`
# (common/ast_node_index) scoped by `analyze/control_flow_scope`. Kept, commented
# out, until a clean full-suite run — then removed on Brian's call
# (comment-out-before-delete).
#
#     def _child_blocks(st):
#         """Every statement list this node owns, whatever kind it is."""
#         for attr in ("body", "else_body", "then_body", "finally_body",
#                      "recover_body", "catch_body"):
#             v = getattr(st, attr, None)
#             if isinstance(v, list):
#                 yield attr, v
#         for attr in ("arms", "cases", "recovers", "catches", "branches"):
#             for arm in (getattr(st, attr, None) or ()):
#                 b = getattr(arm, "body", None)
#                 if isinstance(b, list):
#                     yield attr, b
#
#     def _walk(stmts, live, src, in_finally=False, boundary=None, names=None):
#         """`live` maps an enclosing label name -> True when it names a LOOP.
#         `boundary` is the innermost crossing-forbidden construct, or None.
#         `names` is the set of ordinary in-scope names, for the collision rule."""
#         names = names if names is not None else set()
#         for st in stmts or ():
#             if st is None:
#                 continue
#             kind = type(st).__name__
#
#             if kind == "VarDecl" and getattr(st, "name", None):
#                 names.add(st.name)
#
#             if kind in ("BreakStmt", "ContStmt"):
#                 lbl = getattr(st, "label", None)
#                 if lbl is not None and ces._ces:
#                     if in_finally:
#                         _f, _l, _c = _loc(st, src)
#                         ces._ces.report_error(4037, _f, _l, _c, at=st)
#                     elif lbl not in live:
#                         # Not lexically enclosing. A label that exists elsewhere in
#                         # the method is the same error as one that does not exist at
#                         # all — enclosure is the property, not existence.
#                         _f, _l, _c = _loc(st, src)
#                         ces._ces.report_error(4023, _f, _l, _c, at=st)
#                     elif boundary is not None:
#                         _f, _l, _c = _loc(st, src)
#                         ces._ces.report_error(4036, _f, _l, _c, at=st,
#                                               situation=boundary)
#                     elif kind == "ContStmt" and not live[lbl]:
#                         _f, _l, _c = _loc(st, src)
#                         ces._ces.report_error(4035, _f, _l, _c, at=st)
#
#             # A node's `label` means two different things depending on the node:
#             # on a loop or block it DECLARES the label; on BREAK/CONTINUE it NAMES a
#             # target. Only the first opens a scope — reading a jump as a declaration
#             # made every `BREAK scan` collide with the `LABEL scan` enclosing it.
#             own = None if kind in ("BreakStmt", "ContStmt") else getattr(st, "label", None)
#             inner_live = live
#             if own is not None:
#                 # label-vs-VARIABLE/PARAMETER only. Label-vs-label duplicates are
#                 # class-wide and reported in pass (1), so checking `live` here too
#                 # would double-report every nested reuse.
#                 if own in names and ces._ces:
#                     _f, _l, _c = _loc(st, src)
#                     ces._ces.report_error(4038, _f, _l, _c, at=st,
#                                           detail=f"`{own}` is already an in-scope name")
#                 inner_live = dict(live)
#                 inner_live[own] = kind in _LOOPY
#
#             inner_boundary = _BOUNDARY.get(kind, boundary)
#             for attr, block in _child_blocks(st):
#                 _walk(block, inner_live, src,
#                       in_finally=(in_finally or attr == "finally_body"),
#                       boundary=inner_boundary, names=set(names))
#
#     def _bodies(cls):
#         init = getattr(cls, "init", None)
#         if init is not None:
#             yield init, getattr(init, "body", None)
#         for m in (getattr(cls, "methods", None) or ()):
#             yield m, getattr(m, "body", None)
#         for extra in (getattr(cls, "extra_inits", None) or ()):
#             yield extra, getattr(extra, "body", None)
#
#     def _collect_labels(stmts, out):
#         """Every label DECLARED in this subtree, in source order. A BREAK/CONTINUE
#         `label` names a target and is not a declaration, so it is skipped."""
#         for st in stmts or ():
#             if st is None:
#                 continue
#             kind = type(st).__name__
#             if kind not in ("BreakStmt", "ContStmt"):
#                 own = getattr(st, "label", None)
#                 if own is not None:
#                     out.append((own, st))
#             for _attr, block in _child_blocks(st):
#                 _collect_labels(block, out)
