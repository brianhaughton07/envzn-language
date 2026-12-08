# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/loop_index_diagnostics.py — E4032: the LOOP index is read-only.
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# Module:   compiler.analyze.loop_index_diagnostics
# ── Purpose ──────────────────────────────────────────────────────────────────
#   #67 locked rule 4: "The index is read-only. Assigning to it is a compile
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

# Statement types that write a name. `AssignStmt` covers `i = …` and the
# compound forms; `IncDecStmt` covers `i++` / `i--` where the parser models them
# separately. Both are matched by TYPE NAME so this pass carries no import
# coupling to nodes it does not otherwise need.
_WRITERS = ("AssignStmt", "IncDecStmt")


def _report(st, src: str) -> None:
    if ces._ces:
        # Prefer the statement's OWN source_file: `src` is the program's
        # and comes back empty on a multi-file module, which would emit
        # `at :7:13` — a location with no file, which the CES protocol
        # gate (run_diagnostic_protocol.sh) treats as unstructured.
        where = getattr(st, "source_file", "") or src
        # at=st: the assignment statement itself is the offending text,
        # and it is a REAL spanned node — the protocol forbids synthetic
        # nodes here (docs/adding-a-diagnostic.md Step 5).
        ces._ces.report_error(
            4032,
            where,
            getattr(st, "line", 0),
            getattr(st, "col", 0),
            at=st,
            detail=f"`{st.name}` is the LOOP index — it is the loop's own state",
        )


def diagnose_loop_index(program, src: str = "", index=None) -> None:
    """Entry point — every write to a LOOP index inside an executable body
    (METHODs, INITs, CONVERSIONS operators, CLEANUP), at any depth.

    Phase 7 of 11, step 3: the writes come from the node index, and the banned
    set is the `index_var` of every enclosing `LOOP … WITH INDEX` between the
    write and its body — nested loops make BOTH indices read-only for the inner
    body. The old walker named its own block fields and missed an IF's THEN arm
    (`if_clause.body`), so `IF (…) { i = i + 1 }` inside the loop was accepted."""
    index = index_for(program, index, src)
    written: list = []
    for entry in index.nodes_of_kind(_WRITERS):
        owner = body_owner(index, entry)
        if owner is None:
            continue
        name = getattr(entry.node, "name", None)
        banned: dict = {}
        for ancestor in index.ancestors(entry):
            if ancestor.node is owner:
                break
            if isinstance(ancestor.node, ForInStmt) and ancestor.node.index_var is not None:
                banned.setdefault(ancestor.node.index_var, ancestor.node)
        if name in banned:
            written.append(banned[name])
            _report(entry.node, src)
    # The positive branch (Phase 9 of 11, step 4): a loop whose index nothing above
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


# ── DEAD-CANDIDATE 2026-10-06 — the hand-rolled walker this pass used before
# the node index (compiler stage restructure, Phase 7 of 11, step 3). Replaced,
# not merely unused: the pass now reads its statements from `ctx.node_index`
# (common/ast_node_index) scoped by `analyze/control_flow_scope`. Kept, commented
# out, until a clean full-suite run — then removed on Brian's call
# (comment-out-before-delete).
#
#     def _walk(stmts, banned: set[str], src: str) -> None:
#         """Walk a block, reporting any write to a name in `banned`. Nested loops
#         extend the banned set — an inner `LOOP … WITH INDEX j` inside an outer one
#         makes BOTH indices read-only for the inner body."""
#         for st in stmts or ():
#             if st is None:
#                 continue
#             kind = type(st).__name__
#             if kind in _WRITERS and getattr(st, "name", None) in banned:
#                 if ces._ces:
#                     # Prefer the statement's OWN source_file: `src` is the program's
#                     # and comes back empty on a multi-file module, which would emit
#                     # `at :7:13` — a location with no file, which the CES protocol
#                     # gate (run_diagnostic_protocol.sh) treats as unstructured.
#                     where = getattr(st, "source_file", "") or src
#                     # at=st: the assignment statement itself is the offending text,
#                     # and it is a REAL spanned node — the protocol forbids synthetic
#                     # nodes here (docs/adding-a-diagnostic.md Step 5).
#                     ces._ces.report_error(
#                         4032, where, getattr(st, "line", 0),
#                         getattr(st, "col", 0), at=st,
#                         detail=f"`{st.name}` is the LOOP index — it is the loop's own state")
#             inner = banned
#             # Same narrowing dance as expr_typing: bind the name to a local so mypy
#             # can see it is a `str` by the time it reaches the set literal.
#             _idx = getattr(st, "index_var", None) if isinstance(st, ForInStmt) else None
#             if _idx is not None:
#                 inner = banned | {_idx}
#             # Recurse into every child block this statement owns, whatever it is —
#             # IF/ELSE arms, MATCH arms, TRY/RECOVER/FINALLY, nested loops.
#             for attr in ("body", "else_body", "then_body", "finally_body", "arms", "cases"):
#                 child = getattr(st, attr, None)
#                 if isinstance(child, list):
#                     if child and not isinstance(child[0], (str, int)):
#                         _walk(child, inner, src)
#             for attr in ("arms", "cases"):
#                 for arm in (getattr(st, attr, None) or ()):
#                     _walk(getattr(arm, "body", None), inner, src)
#
#     def _bodies(cls):
#         init = getattr(cls, "init", None)
#         if init is not None:
#             yield getattr(init, "body", None)
#         for m in (getattr(cls, "methods", None) or ()):
#             yield getattr(m, "body", None)
#         for extra in (getattr(cls, "extra_inits", None) or ()):
#             yield getattr(extra, "body", None)
