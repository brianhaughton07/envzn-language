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
#   Phase 4b of the language_version 2.0 reference-checker. Enforces the
#   three pipe-shaped-return rules from CONSTITUTION §Result-style Returns:
#   STATUS must be the final slot, every RETURN in a pipe-shaped method
#   populates exactly one side of the pipe-XOR, and every named slot must
#   be a declared return slot. The C++ lowering for pipe and comma multi-
#   returns is identical — the pipe form differs only at the Envzn source
#   level, so caller-side machinery (Phase 4c/4d) relies on this mutual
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
#   Multi-value pipe-XOR (`RETURNS (A a, B b | STATUS s)`, 2026-05-18):
#   the success side may carry more than one slot — the parser guarantees
#   the final slot is STATUS and every earlier slot is a success slot.
#
#   Gated to `program.language_version == "2.0"`.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_pipe_returns(program)                       — public entry
#   _check_signature(method_or_sig, source_file)         — E6050 sig check
#   _ordered_slot_names(method)                          — slot names in order
#   _walk_method_returns(stmts, ...)                     — body walker
#   _step_return_check(stmt, ...)                        — per-stmt dispatch
#   _validate_pipe_return(stmt, returned, ...)           — E6051 / E6052 core
# ─────────────────────────────────────────────────────────────────────────────
"""Pipe-return signature + RETURN-clause validation (E6050-E6052).

Phase 4b of the reference-checker REFERENCE redesign. Enforces the
three pipe-shaped-return rules from CONSTITUTION §Result-style Returns
(2026-05-13):

  E6050 — STATUS must be the final slot in a pipe-shaped RETURNS.
  E6051 — a `RETURN (…)` in a pipe-shaped method must populate exactly
          one side of the pipe-XOR: either the *full* success tuple
          (every success slot, named by identifier) or the STATUS slot
          alone. Mixed, partial, or duplicated slot sets are rejected.
  E6052 — every named slot must be a declared return slot.

Multi-value pipe-XOR (`RETURNS (A a, B b | STATUS s)`, 2026-05-18):
the success side may carry more than one slot. The parser guarantees
the final slot of a pipe-shaped RETURNS is STATUS and every earlier
slot is a success slot, so the success path is `RETURN (a, b)` (all
success slots) and the failure path is `RETURN (s)`. Single-value
pipe-XOR is the one-success-slot special case.

The C++ lowering for pipe and comma multi-returns is identical (the
existing tuple/struct shape). The pipe form differs only at the
Envzn source level — side mutual-exclusion is enforced here so the
caller's IF/WHILE machinery (Phase 4c/4d) can rely on it.

Gated to `program.language_version == "2.0"` so 1.x is unaffected.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.analyze.control_flow_scope import index_for, owned
from compiler.common import ces
from compiler.common.ast_node_index import group_by_node
from compiler.common.ast_nodes import VarRef
# DEAD-CANDIDATE 2026-10-08 — used only by the retired walk(s) below: ReturnStmt, MultiReturnStmt, IfStmt, MatchStmt, WhileStmt, ForInStmt

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_pipe_returns(program: "Program", index=None) -> None:
    """Every pipe-shaped signature — METHOD, CONVERSIONS operator, interface
    signature — and every RETURN in a pipe-shaped body. Fire E6050 on
    STATUS-not-final signatures and E6051/E6052 on bad RETURN clauses.

    Read off the node index (Phase 7 of 11, step 12). The walk this replaces
    started from `program.classes` METHODs, so a fallible `OPERATOR AS` — a
    pipe-XOR producer — was never checked, and its statement walk descended
    through `then_body`, `stmts` and `block` (no node has them), missing a
    MATCH's NONE body, VALUE MATCH and WHEN arms, RECOVER arms and every loop
    but WHILE and FOR-IN. A RETURN inside a LAMBDA answers to the lambda and is
    not checked against the enclosing body's slots."""
    global _program
    _program = program
    source_file = getattr(program, "source_file", "")
    index = index_for(program, index, source_file)
    for entry in index.nodes_of_kind(("MethodDecl", "ConversionOp", "MethodSig")):
        _check_signature(entry.node, entry.source_file or source_file)
        if entry.kind == "MethodDecl":  # the positive branch (Phase 9, step 4)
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
    """E6051 / E6052 on one RETURN of a pipe-shaped body."""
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


# DEAD-CANDIDATE 2026-10-08 — the class-by-class walk replaced above (Phase 7 of 11,
# step 12). Remove after a clean full-suite run.
#     """Walk every pipe-shaped method / INIT / interface-sig in the
#     program. Fire E6050 on STATUS-not-final signatures and E6051/E6052
#     on bad RETURN clauses inside pipe-shaped method bodies."""
#     source_file = getattr(program, "source_file", "")
#     for c in program.classes:
#         for m in c.methods:
#             _check_signature(m, source_file)
#             if getattr(m, "return_is_pipe", False):
#                 ordered = _ordered_slot_names(m)
#                 # The parser guarantees the final slot of a pipe-shaped
#                 # RETURNS is the STATUS failure slot; every earlier slot
#                 # is a success slot.
#                 status_slot = ordered[-1] if ordered else ""
#                 success_slots = set(ordered[:-1])
#                 _walk_method_returns(m.body, success_slots, status_slot,
#                                      source_file)
#     for iface in program.interfaces:
#         for sig in iface.methods:
#             _check_signature(sig, source_file)


def _check_signature(method_or_sig, source_file: str) -> None:
    """Fire E6050 if the pipe-shaped signature has STATUS in any
    non-final slot position. The final slot may be STATUS (typical) or
    any other type (less common; still allowed)."""
    return_type = getattr(method_or_sig, "return_type", None)
    if not getattr(method_or_sig, "return_is_pipe", False):
        # DEAD-CANDIDATE 2026-11-30 — a comma return carrying a STATUS is LEGAL
        # (Brian's ruling: the Constitution is right, I.M.i (b)); the parser's E1140
        # twin is commented out beside it in decl_toplevel._parse_returns. This fired
        # under E6079, whose catalog entry is the CREATE-shortcut rule, so its
        # headline never matched it. Remove after a clean full run.
        # _extras = getattr(method_or_sig, "extra_returns", None) or []
        # _names = ([getattr(return_type, "name", "")] if return_type is not None else [])
        # _names += [getattr(getattr(er, "type", None), "name", "") for er in _extras]
        # if len(_names) > 1 and "STATUS" in _names:
        #     line = getattr(method_or_sig, "line", 0) or 0
        #     nm = getattr(method_or_sig, "name", "<unknown>")
        #     if ces._ces:
        #         ces._ces.report_fatal(
        #             6079, source_file, line, 0,
        #             detail=(f"method `{nm}` declares a COMMA multi-return with a "
        #                     f"STATUS member; a value+status return must be "
        #                     f"pipe-XOR (`|`), not comma"))
        #     raise ValueError(
        #         f"line {line}: method '{nm}' has STATUS as a comma member. "
        #         f"See E6079.")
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
    """Return the method's return-slot names in declaration order: slot
    0 from `return_name`, then each `extra_returns` Param. For a
    pipe-shaped method the final name is the STATUS failure slot and
    every earlier name is a success slot."""
    names: list[str] = []
    rn = getattr(method, "return_name", "")
    if rn:
        names.append(rn)
    for er in getattr(method, "extra_returns", None) or []:
        nm = getattr(er, "name", "")
        if nm:
            names.append(nm)
    return names


# DEAD-CANDIDATE 2026-10-08 — the hand-listed RETURN walk the index replaced (Phase 7
# of 11, step 12). Remove after a clean full-suite run.
# def _walk_method_returns(stmts, success_slots: set[str], status_slot: str,
#                          source_file: str) -> None:
#     """Recurse through `stmts` validating every RETURN site against the
#     method's declared pipe slots."""
#     if not stmts:
#         return
#     for s in stmts:
#         _step_return_check(s, success_slots, status_slot, source_file)
#
#
# def _step_return_check(stmt, success_slots: set[str], status_slot: str,
#                        source_file: str) -> None:
#     """Per-statement dispatch: route RETURN / MULTI-RETURN through
#     `_validate_pipe_return`; recurse into nested statement blocks."""
#     # A RETURN — single-slot `ReturnStmt` or multi-slot `MultiReturnStmt`.
#     # Both forms route through one validator.
#     if isinstance(stmt, MultiReturnStmt):
#         _validate_pipe_return(stmt, list(getattr(stmt, "exprs", None) or []),
#                               success_slots, status_slot, source_file)
#         return
#     if isinstance(stmt, ReturnStmt):
#         expr = getattr(stmt, "expr", None)
#         if expr is None:
#             # `RETURN` with no parens — already rejected by E7025 for
#             # named-return methods; nothing more to add.
#             return
#         _validate_pipe_return(stmt, [expr], success_slots, status_slot,
#                               source_file)
#         return
#     # Recurse into nested blocks.
#     if isinstance(stmt, IfStmt):
#         ic = getattr(stmt, "if_clause", None)
#         if ic is not None:
#             _walk_method_returns(ic.body, success_slots, status_slot,
#                                  source_file)
#         for ec in (getattr(stmt, "elif_clauses", None) or []):
#             _walk_method_returns(ec.body, success_slots, status_slot,
#                                  source_file)
#         if getattr(stmt, "else_body", None):
#             _walk_method_returns(stmt.else_body, success_slots, status_slot,
#                                  source_file)
#         return
#     if isinstance(stmt, MatchStmt):
#         for arm in (getattr(stmt, "when_clauses", None) or []):
#             body = getattr(arm, "body", None)
#             if isinstance(body, list):
#                 _walk_method_returns(body, success_slots, status_slot,
#                                      source_file)
#         return
#     if isinstance(stmt, (WhileStmt, ForInStmt)):
#         body = getattr(stmt, "body", None)
#         if isinstance(body, list):
#             _walk_method_returns(body, success_slots, status_slot,
#                                  source_file)
#         return
#     for attr in ("body", "then_body", "else_body", "stmts",
#                  "block", "finally_body"):
#         items = getattr(stmt, attr, None)
#         if isinstance(items, list):
#             _walk_method_returns(items, success_slots, status_slot,
#                                  source_file)


# The program under analysis, for the proofs a RETURN vouches (Phase 9 of 11, step 4).
_program = None


def _vouch_pipe_return(stmt) -> None:
    """The positive branch: the RETURN names exactly one side of the pipe, by its
    slots — well-formed, the right count, and each value its own slot's type. A
    form owes only some of these (a MultiReturnStmt owes the count), so each is
    vouched only where it is owed."""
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
    """Validate one RETURN in a pipe-shaped method. `returned` is the
    list of returned expressions (one for `ReturnStmt`, more for
    `MultiReturnStmt`). A valid pipe RETURN populates exactly one side
    of the pipe-XOR: the full success tuple, or the STATUS slot alone."""
    line = getattr(stmt, "line", 0) or 0
    # SPANS + THE FILE NAME (2026-09-16). These three reports passed the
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
