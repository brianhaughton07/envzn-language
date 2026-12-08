# compiler/backend.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

# DEAD-CANDIDATE 2026-10-03 — retired by Phase 3 of 11 of the compiler stage
# restructure. The emit-target switch is driver/emit_target.py (`--emit=cxx|llvm`);
# `--emit-backend evir` named the IR, not a target, and nothing in the compiler read
# it. emit_bodies/set_emit_bodies moved to driver/emit_target.py unchanged, and the
# mode now reaches the emitter as BuildTarget.emit_bodies. evir_not_ready was
# already vestigial (no caller). Delete this file and tests/test_emit_backend.py
# after a clean full-suite run, on Brian's call.
#     """Emit-backend selector — the production backend switch.
#
#     The EvIR + IrEmitter path is the sole **production backend** — every
#     module/kernel build lowers once (driver/lowering_sequence.lower_and_verify)
#     and renders through cxx_emit/driver -> IrEmitter.
#     `evir` is the only registered backend; the selector is kept as a
#     single-valued extension point.
#
#     Selected by the `EV_EMIT_BACKEND` env var (the `--emit-backend` CLI flag sets
#     it), DEFAULT and only value `evir`: the production path build_ir -> EvIR ->
#     IrEmitter.
#     """
#     import os
#
#     EMIT_BACKENDS = ("evir",)
#     _DEFAULT_BACKEND = "evir"
#     _ENV = "EV_EMIT_BACKEND"
#
#
#     def emit_backend() -> str:
#         """Return the selected emit backend (default `evir`, the production path).
#         Raises on an unknown value so a typo fails loudly instead of silently
#         selecting a backend the caller didn't intend."""
#         b = os.environ.get(_ENV, _DEFAULT_BACKEND)
#         if b not in EMIT_BACKENDS:
#             raise ValueError(
#                 f"unknown {_ENV}={b!r}; valid backends: {', '.join(EMIT_BACKENDS)}")
#         return b
#
#
#     def set_emit_backend(name: str) -> None:
#         """Install the backend (the `--emit-backend` CLI flag calls this). Validates
#         the name up front."""
#         if name not in EMIT_BACKENDS:
#             raise ValueError(
#                 f"unknown emit backend {name!r}; valid: {', '.join(EMIT_BACKENDS)}")
#         os.environ[_ENV] = name
#
#
#     # ── Method-body placement (out-of-line-bodies cutover) ───────────────────────
#     # The C++ backend can emit each non-template class's method/ctor/dtor BODIES
#     # either INLINE in the class body (the historical form) or OUT-OF-LINE as
#     # `inline Ret Class::method(){...}` after every class is defined. Out-of-line
#     # collapses the class-definition ordering problem to the two STRUCTURAL edges
#     # (EXTENDS + by-value field) and lets a by-value cycle be a real diagnostic
#     # (E4028). Flag-gated so the cutover is deliberate: DEFAULT `inline` keeps emit
#     # byte-identical until the flip. Selected by `EV_EMIT_BODIES` (the
#     # `--emit-bodies` CLI flag sets it).
#     EMIT_BODIES_MODES = ("inline", "outofline")
#     # Cutover flipped 2026-07-16: modules now emit method bodies OUT-OF-LINE by
#     # default (the kernel emit path forces inline until its EV_method_defs.hpp
#     # aggregate lands — see kernel_emit.py). `inline` stays selectable as the
#     # reversible fallback (`--emit-bodies inline` / `EV_EMIT_BODIES=inline`).
#     _DEFAULT_BODIES = "outofline"
#     _ENV_BODIES = "EV_EMIT_BODIES"
#
#
#     def emit_bodies() -> str:
#         """Return the method-body placement mode (default `inline`, byte-identical).
#         Raises on an unknown value so a typo fails loudly."""
#         m = os.environ.get(_ENV_BODIES, _DEFAULT_BODIES)
#         if m not in EMIT_BODIES_MODES:
#             raise ValueError(
#                 f"unknown {_ENV_BODIES}={m!r}; valid: {', '.join(EMIT_BODIES_MODES)}")
#         return m
#
#
#     def set_emit_bodies(name: str) -> None:
#         """Install the body-placement mode (the `--emit-bodies` CLI flag calls this)."""
#         if name not in EMIT_BODIES_MODES:
#             raise ValueError(
#                 f"unknown emit-bodies mode {name!r}; valid: {', '.join(EMIT_BODIES_MODES)}")
#         os.environ[_ENV_BODIES] = name
#
#
#     def evir_not_ready(artifact: str):
#         """VESTIGIAL — the evir backend is the production path and is fully wired, so
#         this guard is no longer reached on any live code path. Retained only as a
#         defensive marker; if it ever fires, an emit entry point is missing its
#         build_ir -> IrEmitter dispatch."""
#         raise NotImplementedError(
#             f"emit backend 'evir' reached an unwired entry point (artifact: {artifact}). "
#             f"This should not happen — every emit entry routes through build_ir -> "
#             f"IrEmitter. File a bug; do not fall back to the retired first-gen emitter.")
