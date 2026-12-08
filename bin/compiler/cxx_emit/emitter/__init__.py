# ────────────────────────────────────────────────────────────────────────────
# compiler.cxx_emit.emitter — the second-gen IrEmitter (split into a package
# 2026-06-18; was a single 3841-line module). Public surface unchanged:
# `from compiler.cxx_emit.emitter import IrEmitter`.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from .shell import IrEmitter

__all__ = ["IrEmitter"]
