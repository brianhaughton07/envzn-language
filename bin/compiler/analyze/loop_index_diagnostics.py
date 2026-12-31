# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/loop_index_diagnostics.py — E4032: the LOOP index is read-only.
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# Module:   compiler.analyze.loop_index_diagnostics
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The rule: "The index is read-only. Assigning to it is a compile
#   error: it is the loop's own state, and a writable copy reintroduces the
#   off-by-one this form exists to remove."
#
#   The whole point of `LOOP e IN c WITH INDEX i` is to take the hand-rolled
#   counter — the classic off-by-one site — away from the developer. A body that
#   can write `i` has the counter back, with the added hazard that the emitted
#   C++ drives the real iteration from a DIFFERENT variable in one of the two
#   lowerings (the raw-array branch aliases `_ev_i`), so an assignment would
#   desynchronise the name from the position it claims to report rather than
#   changing the traversal. Rejecting it is the only coherent answer.
#
#   Scope note: this is a HARD ERROR pass, not lint — it must run on every
#   build, so it is registered in the always-on group, never under `if lint:`.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.loop_index_diagnostics — fire E4032 when a `LOOP … WITH
INDEX i` body assigns to `i`."""

from __future__ import annotations

from compiler.common import ces
from compiler.common.ast_nodes import ForInStmt
from compiler.analyze.control_flow_scope import body_owner, index_for

# NOT a named constant at the call site: run_diagnostic_protocol CHECK E counts
# `report_*` calls whose code is a variable rather than a literal, because CHECK B
# can only validate literals against the catalog. Kept here for documentation and
# spelled as the literal 4032 where it is reported.
_E_INDEX_READONLY = 4032  # documentation only — see the note above

# Node types that write a name. `AssignStmt` covers `i = …` and the compound
# forms; a `UnaryExpr` `++` / `--` covers `i++`, `++i`, `i--`, `--i` (#705: a step
# is the same write as `i = i + 1`). Matched by TYPE NAME so this pass carries no
# import coupling to nodes it does not otherwise need. (The second name was
# `IncDecStmt`, a node the parser never built, so a `++` on the index went unseen.)
_WRITERS = ("AssignStmt", "UnaryExpr")
_STEPS = ("++post", "++pre", "--post", "--pre")


def _written_name(node):
    """Does:    names the variable a writer node writes.
    When:    diagnose_loop_index, for each node of a `_WRITERS` kind.
    Expects: node: an AssignStmt or a UnaryExpr.
    Returns: the AssignStmt's name; the bare variable a `++` / `--` steps; None for any other
             UnaryExpr (`-x`, `!b`) or a step of something that is not a bare name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if type(node).__name__ == "UnaryExpr":
        x = getattr(node, "expr", None)
        if getattr(node, "op", None) in _STEPS and type(x).__name__ == "VarRef":
            return x.name
        return None
    return getattr(node, "name", None)


def _report(st, name: str, src: str) -> None:
    """Does:    reports a write to a LOOP index at the writing node.
    When:    diagnose_loop_index, for each write it finds.
    Expects: st: the AssignStmt, or the `++` / `--` UnaryExpr, that writes the index. name: the
             index's name. src: the program's source path, used when the node carries none.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine.
    Errors:  E4032; the error stops the pass, so the build fails.
    """
    if ces._ces:
        # Prefer the statement's OWN source_file: `src` is the program's
        # and comes back empty on a multi-file module, which would emit
        # `at :7:13` — a location with no file, which the CES protocol
        # gate (run_diagnostic_protocol.sh) treats as unstructured.
        where = getattr(st, "source_file", "") or src
        # at=st: the assignment statement itself is the offending text,
        # and it is a REAL spanned node — the protocol forbids synthetic
        # nodes here.
        ces._ces.report_error(
            4032,
            where,
            getattr(st, "line", 0),
            getattr(st, "col", 0),
            at=st,
            detail=f"`{name}` is the LOOP index — it is the loop's own state",
        )


def diagnose_loop_index(program, src: str = "", index=None) -> None:
    """Does:    rejects every write to a `LOOP … WITH INDEX i` index inside an executable body
             (METHODs, INITs, CONVERSIONS operators, CLEANUP), at any depth, then vouches
             LOOP_INDEX_READONLY for every loop whose index nothing wrote.
    When:    the analyzer pipeline's always-on group (pipeline_definition, with ctx.node_index);
             tests/test_control_flow_reach.py.
    Expects: program: the analyzed Program, with `verdict_ledger` when the ledger is open. src: the
             source path. index: the node index, or None to build one through index_for.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch: LOOP_INDEX_READONLY is discharged for each
             loop that still owes it and was not written.
    Fails:   with no CES engine a write is found but reported nowhere. The vouching half does
             nothing when no verdict ledger is open.
    Errors:  E4032 at the first write, through _report; it stops the pass, so the build fails.

    The writes come from the node index, and the banned set is the `index_var` of every enclosing
    `LOOP … WITH INDEX` between the write and its body — nested loops make BOTH indices read-only
    for the inner body. Every block of the loop body is searched, an IF's THEN arm
    (`if_clause.body`) included, so `IF (…) { i = i + 1 }` inside the loop is refused, and a step
    (`i++`, `--i`) is the same write as `i = i + 1` (#705).
    """
    index = index_for(program, index, src)
    written: list = []
    for entry in index.nodes_of_kind(_WRITERS):
        owner = body_owner(index, entry)
        if owner is None:
            continue
        name = _written_name(entry.node)
        if name is None:
            continue
        banned: dict = {}
        for ancestor in index.ancestors(entry):
            if ancestor.node is owner:
                break
            if isinstance(ancestor.node, ForInStmt) and ancestor.node.index_var is not None:
                banned.setdefault(ancestor.node.index_var, ancestor.node)
        if name in banned:
            written.append(banned[name])
            _report(entry.node, name, src)
    # The positive branch: a loop whose index nothing above
    # wrote — or that has none — keeps it read-only.
    from compiler.analyze.acceptance.obligations import LOOP_INDEX_READONLY
    from compiler.analyze.acceptance.proof import vouch

    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    for loop_entry in index.nodes_of_kind("ForInStmt"):
        loop = loop_entry.node
        if any(loop is w for w in written):
            continue
        if ledger.has_entry(loop) and LOOP_INDEX_READONLY.name in ledger.entry_of(loop).outstanding:
            vouch(program, loop, LOOP_INDEX_READONLY, "loop_index")
