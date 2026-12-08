# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/label_diagnostics.py — LABEL: the rules that keep it structured.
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
#   label itself. A label's EXTENT is still just the block it
#   prefixes, and a jump still reaches only a lexically enclosing label — a
#   BREAK can never land in another method. But the NAME is claimed for the whole
#   class file, so `scan` may not appear on two loops even in different methods.
#   The reason is *readable*: searching a class for `scan` finds exactly one
#   declaration, and no reader ever has to work out WHICH `scan` a jump means.
#
#   Rule 3 (unwinding runs every destructor and every CLEANUP) is NOT enforced
#   here: it is discharged by the lowering. `CLEANUP` compiles to a real C++
#   destructor, and a `goto` out of a scope runs destructors in reverse
#   declaration order — measured rather than assumed.
#
#   Rule 5 exists BECAUSE Envzn's concurrency is block-structured. In Go, Java,
#   Rust and Swift the concurrent body is a function literal, so an outer label
#   is simply not in lexical scope and the hazard cannot be written. Envzn's
#   `PARALLEL { … }` is a block nested in the enclosing method, so the label IS
#   in scope and the prohibition has to be explicit.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.label_diagnostics — enforce the LABEL rules."""

from __future__ import annotations

import dataclasses

from compiler.common import ces
from compiler.common import ast_nodes as _ast_nodes
from compiler.common.ast_node_index import group_by_node
from compiler.analyze.control_flow_scope import body_owner, index_for, owner_class

# Statement types that OPEN a boundary a labelled jump may not cross (rule 5).
_BOUNDARY = {"ConcurrentStmt": "concurrent", "ParallelStmt": "parallel", "LambdaExpr": "lambda"}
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
    """Does:    builds the location triple every report in this pass shares.
    When:    diagnose_labels, before each report.
    Expects: node: the AST node reported. src: the fallback source file.
    Returns: `(file, line, col)`: the node's own source file, else `src`; its line and column, 0
             when it has none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Deliberately does NOT take the code: run_diagnostic_protocol CHECK E counts
    `report_*` calls whose code is a VARIABLE, because CHECK B can only validate
    literals against the catalog. A helper that forwarded the code would hide all
    five of this pass's diagnostics from that check at once.
    """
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
    """Does:    lists the (entry, parent entry) links from a node up to, not past, the body that
             owns it.
    When:    _lexical_state.
    Expects: index: the node index. entry: the starting node's entry. member: the owning body node.
    Returns: the links, innermost first; a link's parent entry is None at the index root.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    links = []
    cur = entry
    while cur is not None and cur.node is not member:
        parent = index.entry_of(cur.parent) if cur.parent is not None else None
        links.append((cur, parent))
        cur = parent
    return links


def _lexical_state(index, entry, member):
    """Does:    reads off the parent chain what the old recursive walk carried down to a node: the
             live labels, whether a FINALLY body encloses it, the innermost crossing-forbidden
             boundary, and the in-scope ordinary names.
    When:    diagnose_labels, judging a labelled jump and a label declaration.
    Expects: index: the node index. entry: the jump's or declarer's entry. member: the owning body
             node.
    Returns: `(live, in_finally, boundary, names)`. live: label name -> True when it names a LOOP,
             the innermost winning, the entry's own label left out. in_finally: True inside a
             FINALLY body. boundary: "concurrent", "parallel" or "lambda" for the innermost
             CONCURRENT/PARALLEL block or LAMBDA, else None. names: the member's parameters plus the VarDecls
             that precede the path in each enclosing block.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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


def _labels_nd_for(index, entry, label: str) -> bool:
    """Does:    tests whether the nearest enclosing statement carrying `label` is an N-D FOR
             (`FOR (i, j) IN grid`).
    When:    diagnose_labels, before refusing a `CONTINUE <label>` whose label is no loop.
    Expects: index: the node index. entry: the CONTINUE's entry. label: its label.
    Returns: True when that statement is an NdForEachStmt; False otherwise, or when no
             enclosing statement carries the label.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for anc in index.ancestors(entry):
        if getattr(anc.node, "label", None) == label:
            return type(anc.node).__name__ == "NdForEachStmt"
    return False


def _in_a_loop(index, entry, member) -> bool:
    """Does:    tests whether a loop encloses a node within its own body, with no LAMBDA between.
    When:    diagnose_labels, for an unlabelled CONTINUE.
    Expects: index: the node index. entry: the node's entry. member: the owning body node.
    Returns: True when a loop is reached first; False when the owner or a LAMBDA is reached first,
             or there is no such ancestor.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for anc in index.ancestors(entry):
        if anc.node is member or type(anc.node).__name__ == "LambdaExpr":
            return False
        if type(anc.node).__name__ in _LOOP_KINDS:
            return True
    return False


def _vouch(program, node, claim_name: str) -> None:
    """Does:    records a label proof (the positive branch), only where the
             verdict ledger owes it.
    When:    diagnose_labels, for LABEL_NAMES_LOOP and LABEL_WELLFORMED.
    Expects: program: the analyzed Program. node: the jump or declarer. claim_name: an obligation's
             name in acceptance.obligations.
    Returns: nothing.
    Mutates: the program's proofs (acceptance.proof.vouch).
    Fails:   does nothing when the program has no ledger or the ledger does not owe that claim for
             that node.
    Errors:  never.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(node) or not ledger.entry_of(node).owes(claim_name):
        return
    from compiler.analyze.acceptance import obligations
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, node, getattr(obligations, claim_name), "labels")


def diagnose_labels(program, src: str = "", index=None) -> None:
    """Does:    enforces the LABEL rules: a label name is unique in its class and clashes with
             no in-scope variable or parameter (E4038); a labelled BREAK/CONTINUE names an enclosing
             label (E4023), crosses no CONCURRENT/PARALLEL boundary (E4036) and leaves no FINALLY
             body (E4037); a labelled CONTINUE names a loop (E4035).
    When:    the analyzer pipeline's labels pass (pipeline_definition).
    Expects: program: the analyzed Program. src: the source file, or "". index: the shared node
             index, or None to build one.
    Returns: nothing.
    Mutates: records LABEL_NAMES_LOOP and LABEL_WELLFORMED proofs the verdict ledger owes.
    Fails:   reports nothing when no CES engine is active; a label or jump outside any executable
             body is not checked.
    Errors:  E4038, E4023, E4036, E4037, E4035, each an error that fails the build. report_error
             stops the pass, so the first finding ends it (RecoverableError below the --max-errors
             cap, SystemExit at it).

    Two passes per class, because the two halves of rule 8 have different extents: name
    uniqueness is CLASS-WIDE, jump resolution is LEXICAL.

    The label declarations and the jumps come from the node index — every executable body
    (METHODs, INITs, CONVERSIONS operators, CLEANUP), every block within it, IF/ELSE-IF/MATCH/
    RECOVER bodies included. The lexical state each rule needs is read off the parent chain
    instead of being threaded down a walk.
    """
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
                elif kind == "ContStmt" and not live[lbl] and _labels_nd_for(index, e, lbl):
                    # The label does name a loop; continuing one is not built yet.
                    _f, _l, _c = _loc(st, src)
                    ces._ces.report_error(
                        4035,
                        _f,
                        _l,
                        _c,
                        at=st,
                        situation="nd_for",
                        detail=f"`{lbl}` is an N-D FOR; `BREAK {lbl}` works, CONTINUE does not yet",
                    )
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
