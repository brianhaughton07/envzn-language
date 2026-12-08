# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/definite_return_diagnostics.py — definite-return analysis
#
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A non-`void` method must RETURN (or THROW) on every control-flow path. If a
#   reachable path falls off the end, the emitter generates a value-returning
#   C++ function that runs off its end — clang only warns (`-Wreturn-type`), so
#   the build succeeds and the binary TRAPS at runtime. This pass
#   makes that a compile-time error:
#
#       E1119  analyze:definite-return
#
#   Model (path-coverage, NOT "require a trailing RETURN"). A block definitely
#   returns iff its LAST statement definitely returns — control reaches the end
#   of a block only by getting past its last statement without returning.
#   `_stmt_returns`:
#     • ReturnStmt / PanicStmt / RaiseStmt / MultiReturnStmt → terminates.
#     • IfStmt        → has an ELSE *and* the if-body, every elif-body, and the
#                       else-body all return (a missing ELSE can fall through).
#     • WhenImplementsStmt → both arms return (the ELSE arm is mandatory in V1).
#     • SynchronizedStmt / BlockStmt → its body returns (a monitor body that
#                       returns inside the lock needs no — and must not have a
#                       dead — trailing RETURN).
#     • MatchStmt     → has a NONE arm *and* every WHEN arm and the NONE arm
#                       return (no NONE arm ⇒ the empty case can fall through).
#     • anything else (loops, plain statements) → does not guarantee a return.
#
#   This accepts the idiomatic all-paths-return forms (IF/ELSE, WHEN IMPLEMENTS,
#   SYNCHRONIZED-with-inner-return) that pepper the kernel, and flags only a
#   genuine fall-through.
#
#   Exempt methods: `void` / no-return; plain `RETURNS STATUS` (a fall-through
#   implicitly succeeds); `AUTO` methods (compiler-generated body); abstract /
#   bodiless methods. Pipe-XOR `(T | STATUS)` and comma `(T, STATUS)` are NOT
#   exempt — the value slot needs an explicit RETURN.
# ─────────────────────────────────────────────────────────────────────────────
"""Definite-return analysis — fall-through detection for non-void methods (E1119)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.analyze.support import is_injected_codec
from compiler.analyze.control_flow_scope import index_for, is_owner

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

_VOID_NAMES = frozenset({None, "", "void", "Void", "VOID"})

# Statement node type-names that unconditionally terminate a path.
# `UnreachableStmt` (`UNREACHABLE!`) diverges — it aborts unconditionally, so a
# branch ending in it satisfies definite-return / exhaustiveness.
_TERMINATORS = frozenset(
    {"ReturnStmt", "PanicStmt", "RaiseStmt", "MultiReturnStmt", "UnreachableStmt"}
)


def _block_returns(stmts) -> bool:
    """Does:    tests whether a block definitely returns: true iff its LAST statement does.
    When:    _stmt_returns, for every nested body; diagnose_definite_return;
             field_validity_diagnostics and cfg_crosscheck, with _needs_definite_return.
    Expects: stmts: a list of statements, possibly empty or None.
    Returns: _stmt_returns of the last statement; False for an empty block.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not stmts:
        return False
    return _stmt_returns(stmts[-1])


def _stmt_returns(s) -> bool:
    """Does:    tests whether control definitely leaves the method (RETURN or THROW) through
             statement `s`.
    When:    _block_returns, on a block's last statement.
    Expects: s: a statement node; its class name selects the rule.
    Returns: True for a terminator (RETURN, PANIC, RAISE, a multi-RETURN, UNREACHABLE!); for
             an IF with an ELSE whose every branch returns; for a WHEN IMPLEMENTS whose both
             arms return; for a SYNCHRONIZED, block or UNSAFE body that returns; for a MATCH
             with a NONE arm whose every arm returns; for a TRY whose body and every RECOVER
             arm return. False for loops and every other statement.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A TRY's FINALLY runs on the way out and changes neither answer; an error no arm recovers
    propagates out of the method, which is leaving it too. Read as a plain statement, a TRY
    would draw a false E1119 on a method whose TRY and RECOVER arms all return.
    """
    kind = type(s).__name__
    if kind in _TERMINATORS:
        return True
    if kind == "IfStmt":
        else_body = getattr(s, "else_body", None)
        if else_body is None:
            return False  # a missing ELSE can fall through
        if not _block_returns(getattr(s.if_clause, "body", None) or []):
            return False
        for clause in getattr(s, "elif_clauses", None) or []:
            if not _block_returns(getattr(clause, "body", None) or []):
                return False
        return _block_returns(else_body)
    if kind == "WhenImplementsStmt":
        # if_body / else_body — the ELSE arm is mandatory in V1.
        return _block_returns(getattr(s, "if_body", None) or []) and _block_returns(
            getattr(s, "else_body", None) or []
        )
    if kind in ("SynchronizedStmt", "BlockStmt", "UnsafeStmt"):
        return _block_returns(getattr(s, "body", None) or [])
    if kind == "MatchStmt":
        none_body = getattr(s, "none_body", None)
        if none_body is None:
            return False  # the empty/NONE case can fall through
        for clause in getattr(s, "when_clauses", None) or []:
            if not _block_returns(getattr(clause, "body", None) or []):
                return False
        return _block_returns(none_body)
    if kind == "TryStmt":
        # Control leaves through a TRY when its body does and every RECOVER arm
        # does: an error no arm recovers propagates out of the method, which is
        # leaving it too. FINALLY runs on the way out and changes neither.
        # (Read as a plain statement, a TRY would draw a false E1119 on a
        # method whose TRY and RECOVER arms all return.)
        if not _block_returns(getattr(s, "body", None) or []):
            return False
        for clause in getattr(s, "catch_clauses", None) or []:
            if not _block_returns(getattr(clause, "body", None) or []):
                return False
        return True
    # Loops and plain statements never guarantee a return.
    return False


def _fall_reason(stmts) -> str:
    """Does:    names why a non-returning block falls through, as the teaching `situation` key,
             read off its LAST statement (the immediate cause).
    When:    diagnose_definite_return, for each offender; test_diagnostic_catalog checks every
             key it can return exists on E1119.
    Expects: stmts: a block for which _block_returns is False.
    Returns: "if_no_else" or "if_branch_fallthrough" for an IF; "match_no_none" or
             "match_branch_fallthrough" for a MATCH; "when_branch_fallthrough" for a WHEN
             IMPLEMENTS; the inner body's reason for a SYNCHRONIZED, block or UNSAFE; otherwise
             "no_return", the empty block, a loop and a TRY included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Mirrors the `_stmt_returns` shapes. The keys match the `situations` family on E1119 in
    `diagnostic_messages.py`.
    """
    if not stmts:
        return "no_return"
    s = stmts[-1]
    kind = type(s).__name__
    if kind == "IfStmt":
        return "if_no_else" if getattr(s, "else_body", None) is None else "if_branch_fallthrough"
    if kind == "MatchStmt":
        return (
            "match_no_none" if getattr(s, "none_body", None) is None else "match_branch_fallthrough"
        )
    if kind == "WhenImplementsStmt":
        return "when_branch_fallthrough"
    if kind in ("SynchronizedStmt", "BlockStmt", "UnsafeStmt"):
        return _fall_reason(getattr(s, "body", None) or [])
    return "no_return"


def _needs_definite_return(m) -> bool:
    """Does:    tests whether a method's body must return on every path.
    When:    diagnose_definite_return; also field_validity_diagnostics and cfg_crosscheck.
    Expects: m: a MethodDecl.
    Returns: False for an AUTO or abstract method, and for one with no pipe or comma return
             slots whose return type is void (None, "", void, Void, VOID) or plain STATUS
             (a fall-through implicitly succeeds); True otherwise, pipe-XOR `(T | STATUS)`
             and comma `(T, STATUS)` returns included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(m, "is_auto", False) or getattr(m, "is_abstract", False):
        return False
    rt = getattr(m, "return_type", None)
    name = getattr(rt, "name", None) if rt is not None else None
    is_pipe = getattr(m, "return_is_pipe", False)
    has_comma = bool(getattr(m, "extra_returns", None))
    if not is_pipe and not has_comma:
        if name in _VOID_NAMES:
            return False
        if name == "STATUS":
            return False  # plain STATUS: a fall-through implicitly succeeds
    return True


def _vouch_returns(program, method) -> None:
    """Does:    vouches RETURNS_ON_EVERY_PATH on a method.
    When:    diagnose_definite_return, for a method with no pipe or comma return slots that is
             exempt or whose body returns on every path.
    Expects: program: the Program, carrying its verdict ledger. method: the MethodDecl.
    Returns: nothing.
    Mutates: the verdict ledger, recording the claim with source "definite_return".
    Fails:   never.
    Errors:  none of its own; an error from vouch propagates.
    """
    from compiler.analyze.acceptance.obligations import RETURNS_ON_EVERY_PATH
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, method, RETURNS_ON_EVERY_PATH, "definite_return")


def diagnose_definite_return(program: "Program", src: str = "", index=None) -> None:
    """Does:    reports every non-void method whose body can fall off its end without a
             RETURN or THROW on some path, and vouches RETURNS_ON_EVERY_PATH where proven.
    When:    the analyzer pipeline's definite-return pass (pipeline_definition); also
             test_definite_return, test_walker_gaps_reach, test_diagnostic_catalog and
             test_structural_proofs.
    Expects: program: the analyzed Program. src: the source file, or "" for the program's.
             index: the node index, or None to build one.
    Returns: nothing.
    Mutates: the verdict ledger, through _vouch_returns, for each slotless method that is
             exempt (also an injected codec) or that returns on every path.
    Fails:   does nothing more when no method falls through.
    Errors:  E1119 for each offender, with its _fall_reason situation, at the METHOD's own file
             (a module build's program.source_file is empty, and an instance's methods live in
             the template's file). Each report recovers so every offender surfaces in one
             compile; at the --max-errors cap the build exits. With no CES engine (the
             pass-unit harness), a ValueError naming the E1119 codes and the offenders.

    METHODs only, deliberately: a CONVERSIONS operator with a pipe-XOR return ends by
    assigning its named return (I.D.viii), so it is not this rule's. RETURNS_ON_EVERY_PATH
    also covers named slots populated on every success path (E2081/E2082), so only a method
    with no pipe or comma slots is proven here.
    """
    source = src or getattr(program, "source_file", "") or ""
    offenders = []
    # The METHODs of every class, from the node index.
    # METHODs only, deliberately: a CONVERSIONS operator with a pipe-XOR return
    # ends by assigning its named return (I.D.viii), so it is not this rule's.
    index = index_for(program, index, source)
    for entry in index.nodes_of_kind("MethodDecl", via="methods"):
        if not is_owner(entry):
            continue
        m = entry.node
        c = entry.nearest_declaration
        # The positive branches. RETURNS_ON_EVERY_PATH also
        # covers named slots populated on every success path (E2081/E2082), which a
        # method with no pipe or comma slots does not have; only such a method is
        # proven here.
        slotless = not getattr(m, "return_is_pipe", False) and not getattr(m, "extra_returns", None)
        if not _needs_definite_return(m) or is_injected_codec(m):
            if slotless:
                _vouch_returns(program, m)
            continue
        body = getattr(m, "body", None) or []
        if _block_returns(body):
            if slotless:
                _vouch_returns(program, m)
            continue
        offenders.append(
            (
                getattr(c, "name", "?"),
                m.name,
                getattr(m, "line", getattr(c, "line", 0)),
                _fall_reason(body),
                m,
            )
        )
    if not offenders:
        return
    if ces._ces is None:
        # Pass-unit harness: signal the fired codes (and situations) through the message.
        codes = " ".join("E1119" for _ in offenders)
        names = ", ".join(f"{cn}.{mn}:{reason}" for cn, mn, _, reason, _m in offenders)
        raise ValueError(f"definite-return fall-through [{codes}]: {names}")
    # Real compile: report every offender. `report_error` raises
    # `RecoverableError` below the error cap; catch it per-offender so the
    # whole program's fall-throughs surface in one compile (the established
    # multi-error pattern — cf. the high-volume diagnostic passes).
    from compiler.common.ces import RecoverableError

    for cn, mn, line, reason, m in offenders:
        try:
            # `at=m` supplies the column and span, and the METHOD's own file wins
            # over the program's: a module build's `program.source_file` is empty,
            # and an instantiated class's methods live in the template's file
            # (`Array.ev`), not the instantiating module's. Without both, every
            # E1119 in a module build printed `at :455:0`.
            ces._ces.report_error(
                1119,
                getattr(m, "source_file", "") or source,
                line,
                0,
                situation=reason,
                at=m,
                detail=f"method '{cn}.{mn}' can reach the end of its body "
                f"without a RETURN/THROW on every path",
            )
        except RecoverableError:
            continue
