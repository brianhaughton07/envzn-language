# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/pipe_return_diagnostics.py — pipe-shaped RETURNS validation
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.pipe_return_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Part of the reference checker. Enforces the
#   three pipe-shaped-return rules from CONSTITUTION §Result-style Returns:
#   STATUS must be the final slot, every RETURN in a pipe-shaped method
#   populates exactly one side of the pipe-XOR, and every named slot must
#   be a declared return slot. The C++ lowering for pipe and comma multi-
#   returns is identical — the pipe form differs only at the Envzn source
#   level, so caller-side machinery relies on this mutual
#   exclusion holding.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Per-method walk over `program.classes` + `program.interfaces`.
#   `_check_signature` enforces E6050 by inspecting the slot-type-name
#   list and rejecting STATUS at any non-final slot. For each method whose
#   `return_is_pipe == True`, `_walk_method_returns` recurses through the
#   body and routes every `ReturnStmt` / `MultiReturnStmt` through
#   `_validate_pipe_return`.
#
#   The validator allows exactly two RETURN shapes per pipe-shaped method:
#     - success path: every declared success slot, named once each (E6051
#       fires on partial / duplicated / mixed sets).
#     - failure path: the single STATUS slot named alone.
#   Any other slot name fires E6052. Non-bare-VarRef expressions in the
#   RETURN tuple also fire E6051.
#
#   Multi-value pipe-XOR (`RETURNS (A a, B b | STATUS s)`):
#   the success side may carry more than one slot — the parser guarantees
#   the final slot is STATUS and every earlier slot is a success slot.
#
#   Runs on every module; no `language_version` gate applies.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_pipe_returns(program, index)                — public entry
#   _check_return(entry, success_slots, status_slot, …)  — one RETURN off the index
#   _check_signature(method_or_sig, source_file)         — E6050 sig check
#   _ordered_slot_names(method)                          — slot names in order
#   _vouch_pipe_return(stmt)                             — positive verdict
#   _validate_pipe_return(stmt, returned, ...)           — E6051 / E6052 core
# ─────────────────────────────────────────────────────────────────────────────
"""Pipe-return signature + RETURN-clause validation (E6050-E6052).

Part of the reference checker. Enforces the
three pipe-shaped-return rules from CONSTITUTION §Result-style Returns:

  E6050 — STATUS must be the final slot in a pipe-shaped RETURNS.
  E6051 — a `RETURN (…)` in a pipe-shaped method must populate exactly
          one side of the pipe-XOR: either the *full* success tuple
          (every success slot, named by identifier) or the STATUS slot
          alone. Mixed, partial, or duplicated slot sets are rejected.
  E6052 — every named slot must be a declared return slot.

Multi-value pipe-XOR (`RETURNS (A a, B b | STATUS s)`):
the success side may carry more than one slot. The parser guarantees
the final slot of a pipe-shaped RETURNS is STATUS and every earlier
slot is a success slot, so the success path is `RETURN (a, b)` (all
success slots) and the failure path is `RETURN (s)`. Single-value
pipe-XOR is the one-success-slot special case.

The C++ lowering for pipe and comma multi-returns is identical (the
existing tuple/struct shape). The pipe form differs only at the
Envzn source level — side mutual-exclusion is enforced here so the
caller's IF/WHILE machinery can rely on it.

Runs on every module; no `language_version` gate applies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.analyze.control_flow_scope import index_for, owned
from compiler.common import ces
from compiler.common.ast_node_index import group_by_node
from compiler.common.ast_nodes import VarRef

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_pipe_returns(program: "Program", index=None) -> None:
    """Does:    checks every pipe-shaped signature (E6050) and every RETURN in a pipe-shaped
             body (E6051 / E6052), and vouches the proofs each one that passes owes.
    When:    the analyzer pipeline's `pipe_returns` pass (pipeline_definition);
             tests/test_reference_parsing.py, tests/test_return_proofs.py,
             tests/test_obligation_applicability.py.
    Expects: program: the analyzed Program. index: the pipeline's node index, or None to
             build one.
    Returns: nothing.
    Mutates: the module's `_program`, which _vouch_pipe_return reads; the verdict ledger
             (RETURN_SLOTS_ORDERED for each METHOD, and each passing RETURN's proofs).
    Fails:   does nothing for a signature or body that is not pipe-shaped.
    Errors:  none of its own; the first E6050, E6051 or E6052 propagates, fatal, so the build
             fails.

    Signatures are every METHOD, CONVERSIONS operator and interface signature, read off the
    node index. The walk this replaced started from
    `program.classes` METHODs, so a fallible `OPERATOR AS` — a pipe-XOR producer — was never
    checked, and its statement walk descended through `then_body`, `stmts` and `block` (no
    node has them), missing a MATCH's NONE body, VALUE MATCH and WHEN arms, RECOVER arms and
    every loop but WHILE and FOR-IN. A RETURN inside a LAMBDA answers to the lambda and is not
    checked against the enclosing body's slots.
    """
    global _program
    _program = program
    source_file = getattr(program, "source_file", "")
    index = index_for(program, index, source_file)
    for entry in index.nodes_of_kind(("MethodDecl", "ConversionOp", "MethodSig")):
        _check_signature(entry.node, entry.source_file or source_file)
        if entry.kind == "MethodDecl":  # the positive branch
            node = entry.node
            _ledger = getattr(program, "verdict_ledger", None)
            if _ledger is not None and _ledger.has_entry(node):
                from compiler.analyze.acceptance.obligations import RETURN_SLOTS_ORDERED
                from compiler.analyze.acceptance.proof import vouch

                vouch(program, node, RETURN_SLOTS_ORDERED, "pipe_return")

    rows = [
        row
        for row in owned(index, ("ReturnStmt", "MultiReturnStmt"), lambdas=False)
        if getattr(row[1], "return_is_pipe", False)
    ]
    for owner, owner_rows in group_by_node(rows, key=lambda row: row[1]):
        ordered = _ordered_slot_names(owner)
        # The parser guarantees the final slot of a pipe-shaped RETURNS is
        # the STATUS failure slot; every earlier slot is a success slot.
        success_slots, status_slot = set(ordered[:-1]), (ordered[-1] if ordered else "")
        for entry, _owner, _cls in owner_rows:
            _check_return(entry, success_slots, status_slot, source_file)


def _check_return(entry, success_slots: set, status_slot: str, source_file: str) -> None:
    """Does:    checks one RETURN of a pipe-shaped body against its slots.
    When:    diagnose_pipe_returns, for each RETURN it collected.
    Expects: entry: the RETURN's indexed node (a ReturnStmt or MultiReturnStmt).
             success_slots: the success slot names. status_slot: the STATUS slot's name.
             source_file: the fallback file.
    Returns: nothing.
    Mutates: the verdict ledger, through _validate_pipe_return.
    Fails:   does nothing for a bare `RETURN`: E7025 already rejects it for a named-return
             method.
    Errors:  none of its own; E6051 / E6052 propagate from _validate_pipe_return.
    """
    stmt = entry.node
    if entry.kind == "MultiReturnStmt":
        returned = list(getattr(stmt, "exprs", None) or [])
    else:
        expr = getattr(stmt, "expr", None)
        if expr is None:
            # `RETURN` with no parens — already rejected by E7025 for
            # named-return methods; nothing more to add.
            return
        returned = [expr]
    _validate_pipe_return(
        stmt, returned, success_slots, status_slot, entry.source_file or source_file
    )


def _check_signature(method_or_sig, source_file: str) -> None:
    """Does:    reports E6050 when a pipe-shaped signature has STATUS in any slot but the last.
    When:    diagnose_pipe_returns, for each METHOD, CONVERSIONS operator and interface
             signature.
    Expects: method_or_sig: a MethodDecl, ConversionOp or MethodSig. source_file: the file to
             report in.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a signature that is not pipe-shaped; the last slot may be
             STATUS (typical) or any other type.
    Errors:  E6050, fatal, so the build fails; with no CES engine, a ValueError naming E6050.

    A comma return carrying a STATUS is LEGAL (I.M.i (b)); the check that fired on one under
    E6079 is retired.
    """
    return_type = getattr(method_or_sig, "return_type", None)
    if not getattr(method_or_sig, "return_is_pipe", False):
        return
    extras = getattr(method_or_sig, "extra_returns", None) or []
    # Build the per-slot type-name list in declaration order. First slot
    # type comes from return_type / return_name; subsequent come from
    # extras' Param.type.
    type_names: list[str] = []
    if return_type is not None:
        type_names.append(getattr(return_type, "name", ""))
    for er in extras:
        ert = getattr(er, "type", None)
        type_names.append(getattr(ert, "name", "") if ert is not None else "")
    # Walk every slot except the LAST one; any STATUS there is a fail.
    for idx, name in enumerate(type_names[:-1]):
        if name == "STATUS":
            line = getattr(method_or_sig, "line", 0) or 0
            if ces._ces:
                ces._ces.report_fatal(6050, source_file, line, 0)
            raise ValueError(
                f"line {line}: pipe-shaped return on method "
                f"'{getattr(method_or_sig, 'name', '<unknown>')}' places "
                f"STATUS at slot {idx} — STATUS must be the final slot. "
                f"See E6050."
            )


def _ordered_slot_names(method) -> list[str]:
    """Does:    lists a method's return-slot names in declaration order.
    When:    diagnose_pipe_returns, for each pipe-shaped body.
    Expects: method: a method-like declaration.
    Returns: `return_name`, then each named `extra_returns` slot; an unnamed slot is left out,
             and the list is empty when none is named. For a pipe-shaped method the final name
             is the STATUS failure slot and every earlier one a success slot.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    names: list[str] = []
    rn = getattr(method, "return_name", "")
    if rn:
        names.append(rn)
    for er in getattr(method, "extra_returns", None) or []:
        nm = getattr(er, "name", "")
        if nm:
            names.append(nm)
    return names


# The program under analysis, for the proofs a RETURN vouches.
_program = None


def _vouch_pipe_return(stmt) -> None:
    """Does:    vouches the proofs a well-formed pipe RETURN owes: PIPE_RETURN_WELLFORMED,
             RETURN_SHAPE_MATCHES and RETURN_VALUE_CONVERTS.
    When:    _validate_pipe_return, when the RETURN names exactly one side of the pipe.
    Expects: stmt: the RETURN statement.
    Returns: nothing.
    Mutates: the ledger of the program diagnose_pipe_returns set in `_program`.
    Fails:   does nothing when no ledger is open; a claim the statement does not owe is
             skipped (a MultiReturnStmt owes only the count).
    Errors:  never.
    """
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None:
        return
    entry = ledger.entry_of(stmt)
    for claim in (
        owed.PIPE_RETURN_WELLFORMED,
        owed.RETURN_SHAPE_MATCHES,
        owed.RETURN_VALUE_CONVERTS,
    ):
        if entry.owes(claim.name):
            vouch(_program, stmt, claim, "pipe_return")


def _validate_pipe_return(
    stmt, returned: list, success_slots: set[str], status_slot: str, source_file: str
) -> None:
    """Does:    checks that one RETURN in a pipe-shaped method populates exactly one side of
             the pipe-XOR: the full success tuple, or the STATUS slot alone.
    When:    _check_return.
    Expects: stmt: the RETURN statement. returned: its expressions (one for a ReturnStmt,
             more for a MultiReturnStmt). success_slots: the success slot names. status_slot:
             the STATUS slot's name. source_file: the fallback file.
    Returns: nothing.
    Mutates: the verdict ledger, through _vouch_pipe_return, when the RETURN is valid.
    Fails:   never.
    Errors:  E6051 for an expression that is not a bare slot name, or a mixed, partial or
             repeated slot set; E6052 for a name that is not a declared slot. Each is fatal,
             so the build fails; with no CES engine, a ValueError naming the code.

    The report's file is read off the node: the program-level `source_file` is
    empty on a multi-file module build, so these reports once rendered as `at :144:0`, with no
    path, column or caret.
    """
    line = getattr(stmt, "line", 0) or 0
    # SPANS + THE FILE NAME. These three reports passed the
    # PROGRAM-level `source_file`, which is empty on a multi-file module build —
    # every CLASS carries its own file — so the diagnostic rendered as
    # `at :144:0`: no path, no column, no caret, for an error whose entire remedy
    # is "rewrite this RETURN". `ces.file_of(stmt)` reads the file off the NODE,
    # which is the only place that answer exists once several files are merged
    # into one program.
    _src = ces.file_of(stmt) or source_file
    _col = getattr(stmt, "col", 0) or 0
    # Every returned expression must be a bare slot identifier.
    for e in returned:
        if not isinstance(e, VarRef):
            if ces._ces:
                ces._ces.report_fatal(
                    6051,
                    _src,
                    line,
                    _col,
                    detail=(
                        f"a pipe RETURN names its slots by identifier; this "
                        f"returns a {type(e).__name__} expression"
                    ),
                    at=stmt,
                )
            raise ValueError(
                f"line {line}: a pipe-shaped RETURN must name return "
                f"slots by identifier — got an expression of kind "
                f"'{type(e).__name__}'. See E6051."
            )
    names = [e.name for e in returned]
    all_slots = success_slots | {status_slot}
    # Every named slot must be declared (E6052).
    for nm in names:
        if nm not in all_slots:
            if ces._ces:
                ces._ces.report_fatal(
                    6052,
                    _src,
                    line,
                    _col,
                    detail=(
                        f"`{nm}` is not a declared return slot "
                        f"(slots: {', '.join(sorted(all_slots))})"
                    ),
                    at=stmt,
                )
            raise ValueError(
                f"line {line}: `RETURN` names '{nm}', which is not a "
                f"declared return slot (slots: {sorted(all_slots)!r}). "
                f"See E6052."
            )
    nameset = set(names)
    # Failure path — the STATUS slot alone.
    if len(names) == 1 and names[0] == status_slot:
        _vouch_pipe_return(stmt)
        return
    # Success path — every success slot, each exactly once.
    if len(names) == len(success_slots) and nameset == success_slots:
        _vouch_pipe_return(stmt)
        return
    # Anything else mixes the two sides, populates the success tuple
    # only partially, or repeats a slot.
    if ces._ces:
        ces._ces.report_fatal(
            6051,
            _src,
            line,
            _col,
            detail=(
                f"this RETURN names {', '.join(names) or '(nothing)'} — a pipe "
                f"RETURN takes either the full success tuple "
                f"({', '.join(sorted(success_slots))}) or `{status_slot}` alone"
            ),
            at=stmt,
        )
    raise ValueError(
        f"line {line}: a pipe-shaped RETURN must populate exactly one "
        f"side of the pipe-XOR — either the full success tuple "
        f"({sorted(success_slots)!r}, every slot) or the STATUS slot "
        f"('{status_slot}') alone. Got {names!r}. See E6051."
    )
