# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/errors.py — EvIR construction error — leaf module (raised by the lowering mixins, caught by the emitter's E9039 catch-all).
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations


class IrBuildError(Exception):
    """Raised when a node cannot be given a ResolvedType (or a fact is missing).
    The `build_ir` entry point converts this into a located CES diagnostic
    (E9039) — the second-gen emitter's catch-all — so it never escapes as a raw
    traceback. Its mere possibility is the contract: no `?` reaches emit.
    Carries the offending AST `node` (when known) so the catch-all can report a
    real source location."""

    def __init__(self, message, node=None):
        super().__init__(message)
        self.node = node
