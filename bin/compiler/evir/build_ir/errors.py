# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/errors.py — the EvIR construction error: a leaf module, raised
# by the lowering mixins and caught by the E9039 catch-all in driver/stage_guard.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations


class IrBuildError(Exception):
    """Raised when a node cannot be given a ResolvedType (or a fact is missing).
    The stage guard (driver/stage_guard) converts this into a located CES
    diagnostic (E9039), the one sanctioned catch-all, so it never escapes as a raw
    traceback. Its mere possibility is the contract: no `?` reaches emit.
    Carries the offending AST `node` (when known) so the catch-all can report a
    real source location."""

    def __init__(self, message, node=None):
        """Does:    builds the error with its message and, when known, the AST node at fault.
        When:    every `raise IrBuildError` in build_ir: lower_expr, builder, coerce_pass,
                 verify_call_kinds.
        Expects: message: the text the E9039 catch-all reports. node: the offending AST node,
                 or None when no single node is to blame.
        Returns: nothing.
        Mutates: self.node, read by driver/stage_guard to locate the E9039 report.
        Fails:   never.
        Errors:  never.
        """
        super().__init__(message)
        self.node = node
