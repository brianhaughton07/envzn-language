# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/unreachable_diagnostics.py — unreachable-code detector
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.unreachable_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Fire E4001 on a statement that can never execute because the statement
#   directly before it in the same block unconditionally diverges — a RETURN,
#   THROW/PANIC, UNREACHABLE!, BREAK, or CONTINUE. A genuine logic bug, so it is
#   a build-blocking ERROR (not advisory) — like Rust/Swift.
#
#   CORE pass (runs in every build), superseding the old parser-fired W10003
#   warning that covered only dead code after RETURN. Conservative by design:
#   it fires ONLY on a direct terminator statement followed by more code in the
#   same block — no compound branch analysis (an IF whose every arm returns is
#   NOT treated as a terminator here), because a false positive on an error
#   wrongly breaks a build. `definite_return_diagnostics` owns the dual concern
#   (a non-void method that can fall through, E1119).
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.unreachable_diagnostics — fire E4001 on code that follows
an unconditional terminator (RETURN/THROW/UNREACHABLE!/BREAK/CONTINUE)."""

from __future__ import annotations

from compiler.common import ces
from compiler.analyze.control_flow_scope import body_owner, index_for

# Statement nodes that unconditionally leave the current block: control never
# reaches the statement after one of these. (Compound forms like an IF whose
# arms all return are intentionally excluded — see the conservative-scope note.)
_TERMINATORS = frozenset(
    {
        "ReturnStmt",
        "PanicStmt",
        "RaiseStmt",
        "MultiReturnStmt",
        "UnreachableStmt",
        "BreakStmt",
        "ContStmt",
    }
)


def _first_terminator(block) -> int:
    """Does:    finds the first unconditional terminator (RETURN, THROW, UNREACHABLE!, BREAK,
             CONTINUE and their kin) in a statement list.
    When:    _is_live and diagnose_unreachable.
    Expects: block: a statement list.
    Returns: its position; -1 when the list holds none. A BREAK or CONTINUE the parser refused
             (`refused`, E4004 / E4005: it has no loop to leave) is not a terminator, so its
             follower is not E4001 for the same mistake.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for i, s in enumerate(block):
        if type(s).__name__ in _TERMINATORS and not getattr(s, "refused", False):
            return i
    return -1


def _is_live(index, entry, owner) -> bool:
    """Does:    tests whether a statement can run: nothing on the path from it up to its body
             follows a terminator in its own list.
    When:    diagnose_unreachable, so dead code nested inside dead code is reported once, at the
             outermost dead statement.
    Expects: index: the node index. entry: the statement's index entry. owner: the executable body
             it belongs to (body_owner).
    Returns: True when no list on the path has a terminator before the path's statement and the walk
             reaches `owner`; False otherwise.
    Mutates: nothing.
    Fails:   returns False when the walk runs out of parents before reaching `owner`.
    Errors:  never.
    """
    current = entry
    while current is not None and current.node is not owner:
        if current.container is not None and current.position is not None:
            first = _first_terminator(current.container)
            if 0 <= first < current.position:
                return False
        current = index.entry_of(current.parent) if current.parent is not None else None
    return current is not None


def diagnose_unreachable(program: "object", src: str = "", index=None) -> None:
    """Does:    reports E4001 on every statement that directly follows an unconditional terminator
             in its block, in every executable body (METHODs, INITs, CONVERSIONS operators, CLEANUP)
             and every block within it, at any depth.
    When:    the analyzer pipeline's `unreachable` pass (pipeline_definition).
    Expects: program: the parsed Program. src: the source file, or "" for the program's own. index:
             the shared node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no statement follows a terminator. A terminator outside any
             executable body, or one that is not the first in its list, is skipped; a statement
             already dead is not reported again.
    Errors:  E4001 per dead statement, an error that fails the build; each RecoverableError is
             caught so every offender in the program is reported. With no CES engine (the pass-unit
             harness), a ValueError naming the codes it found.

    Phase 7 of 11, step 3: the terminators come from the node index, so a block
    the old walker's field list did not name (an IF's THEN arm, a MATCH arm, a
    CONVERSIONS operator body, a CLEANUP block) is checked like any other.
    """
    source = src or getattr(program, "source_file", "") or ""
    findings: list = []
    index = index_for(program, index, source)
    for entry in index.nodes_of_kind(_TERMINATORS):
        owner = body_owner(index, entry)
        if owner is None or entry.container is None or entry.position is None:
            continue
        if not _is_live(index, entry, owner):
            continue
        block = entry.container
        if _first_terminator(block) != entry.position or entry.position + 1 >= len(block):
            continue
        dead = block[entry.position + 1]
        f = getattr(dead, "source_file", "") or entry.source_file or source
        findings.append((f, getattr(dead, "line", getattr(entry.node, "line", 0))))

    if not findings:
        return
    if ces._ces is None:
        codes = " ".join("E4001" for _ in findings)
        raise ValueError(f"unreachable [{codes}]")
    from compiler.common.ces import RecoverableError

    for f, line in findings:
        try:
            ces._ces.report_error(4001, f, line, 0)
        except RecoverableError:
            continue
