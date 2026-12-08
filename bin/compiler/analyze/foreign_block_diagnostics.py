# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/foreign_block_diagnostics.py — inline FOREIGN { } removal gate
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.foreign_block_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   An inline `FOREIGN { <raw C++> }` block is the one native passthrough that
#   bypasses the `allows_foreign` opt-in — any `.ev` in any module could inject
#   arbitrary C++ (or machine code) with no manifest flag and no diagnostic.
#   It is removed: native code is reached through `FOREIGN BIND` against a
#   separately-compiled shim (SQLite / the kernel Process migration are the
#   worked examples). This pass makes an inline block a hard error — E3041 —
#   in EVERY module, kernel included (the kernel's last block, Process.ev,
#   migrated to FOREIGN BIND first). No `allows_foreign` / module exemption.
#
#   Lives in analyze/ (not the emitter) so it fires under both backends — the
#   accidental clang syntax-gate vanishes at the LLVM cutover, making this the
#   sole gate. Phase-separated; rejects before EvIR/emit run.
#
#   Both AST forms are caught: the statement form (`ForeignBlockStmt`, a bare
#   statement in a body) and the expression form (`ForeignBlockExpr`, nested in
#   any expression position). The block body is never inspected — its mere
#   presence is the error.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Public entry (called from `analyze/pipeline_definition.build_pipeline()`)
#       diagnose_foreign_blocks(program, src="")
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.foreign_block_diagnostics — inline FOREIGN { } is removed.

Fires E3041 on any inline `FOREIGN { }` block (statement or expression form),
in any module. Native code is reached through `FOREIGN BIND` + a shim, never a
raw-C++ block.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.analyze.control_flow_scope import index_for
from compiler.common import ces

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

_CODE = 3041


def diagnose_foreign_blocks(program: "Program", src: str = "", index=None) -> None:
    """Does:    rejects every inline `FOREIGN { }` block, statement or expression form, anywhere
             in the program. Universal: no module or `allows_foreign` exemption.
    When:    the analyzer pipeline's foreign-block pass (pipeline_definition); also
             test_foreign_family_reach.
    Expects: program: the parsed Program. src: the fallback source file. index: the node index,
             or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when the program holds no ForeignBlockStmt or ForeignBlockExpr.
    Errors:  E3041 for the first block, through _fire; fatal, so the build fails. Every finding
             names its own file.

    Order-free, so it reads the node index: every
    `ForeignBlockStmt` / `ForeignBlockExpr` the program holds. The walk this replaced
    started from METHODs, INITs and CLEANUP — never a CONVERSIONS operator — and
    descended through fields no node has (`MatchStmt.subject`,
    `WhenImplementsStmt.then_body`, `TryStmt.try_body` / `.catches`), skipping every loop
    but WHILE and FOR-IN, VALUE MATCH arms and a lambda's body.
    """
    index = index_for(program, index, src)
    for entry in index.nodes_of_kind(("ForeignBlockStmt", "ForeignBlockExpr")):
        _fire(getattr(entry.node, "line", 0), entry.source_file or src, at=entry.node)


def _fire(line: int, src: str, at=None) -> None:
    """Does:    reports E3041, an inline FOREIGN block.
    When:    diagnose_foreign_blocks, for the first block found.
    Expects: line: the block's line. src: its source file. at: the block node, or None.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E3041 through the CES engine, fatal, so the build fails. With no engine, a
             ValueError naming FOREIGN BIND as the way to reach native code.
    """
    if ces._ces:
        ces._ces.report_fatal(_CODE, src, line, at=at)
    else:
        raise ValueError(
            f"line {line}: inline FOREIGN {{ }} block is not permitted — reach "
            f"native code through FOREIGN BIND against a shim. See E3041."
        )
