# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/ — the C++ emitter backend (second-gen).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Consumes the backend-INDEPENDENT EvIR (compiler/evir/: nodes, build_ir,
# resolved_type, type_universe, facts, module) and lowers it to C++. Split out
# of compiler/evir/ on 2026-06-17 so the IR and the C++ backend live in separate
# folders — the seam a future c_emit/ or llvm_emit/ plugs into. Dependency
# direction is one-way: cxx_emit/ -> evir/ (never the reverse).
# ─────────────────────────────────────────────────────────────────────────────
