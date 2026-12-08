# compiler/driver/emit_target.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Which emitter renders the EvIR, and the emit options the driver resolves for it.

`cxx` is the only emit target that exists (named for compiler/cxx_emit/; it was
`cpp` until 2026-11-12, epm publish design §23.7 E2, and `cpp` is now refused, not
aliased). `llvm` is reserved: selecting it stops
the build with E9054 until compiler/llvm_emit/ exists, because the LLVM policy is
strict — a target the compiler cannot honour is an error, never a silent fallback
to C++ (compiler stage restructure, decision D11). The target is selected by
`--emit=cxx|llvm`, or by `EV_EMIT` when the flag is absent.

Method-body placement (`--emit-bodies` / `EV_EMIT_BODIES`) is resolved here too,
and reaches the emitter as `BuildTarget.emit_bodies` rather than as an environment
read inside the emitter.

Replaces compiler/backend.py (Phase 3 of 11 of the compiler stage restructure),
whose `--emit-backend evir` switch named the IR rather than a target, and was read
by nothing."""

import os

EMIT_TARGETS = ("cxx",)
RESERVED_EMIT_TARGETS = ("llvm",)
_DEFAULT_EMIT_TARGET = "cxx"
_ENV_EMIT_TARGET = "EV_EMIT"


def emit_target() -> str:
    """The selected emit target (default `cxx`). A build calls
    `require_available_emit_target` first, so by the time anything reads this,
    the value is one of EMIT_TARGETS."""
    return os.environ.get(_ENV_EMIT_TARGET, _DEFAULT_EMIT_TARGET)


def set_emit_target(name: str) -> None:
    """Install the emit target (the `--emit` CLI flag calls this). Whether the
    target exists is checked by `require_available_emit_target`, after the CES
    engine is up, so the refusal is a diagnostic rather than a traceback."""
    os.environ[_ENV_EMIT_TARGET] = name


def require_available_emit_target() -> None:
    """Stop the build with E9054 unless the selected emit target exists.

    The CLI flag can only name `cxx` or `llvm`, but `EV_EMIT` can name anything,
    so an unknown value is refused the same way as the reserved one."""
    selected_target = emit_target()
    # The one target that exists: nothing to say.
    if selected_target in EMIT_TARGETS:
        return
    if selected_target in RESERVED_EMIT_TARGETS:
        detail = (
            f"emit target `{selected_target}` is reserved: its emitter does not "
            f"exist yet. Available: {', '.join(EMIT_TARGETS)}."
        )
    else:
        detail = (
            f"emit target `{selected_target}` (from --emit or {_ENV_EMIT_TARGET}) "
            f"is not one this compiler knows. Available: {', '.join(EMIT_TARGETS)}."
        )
    from compiler.common import ces

    # A build has a CES engine; the refusal is a location-less fatal, like E9024's,
    # because the fault is in how the compiler was invoked, not in any `.ev` file.
    if ces._ces:
        ces._ces.report_fatal(9054, "", 0, 0, detail=detail)
    # No CES engine (a test, a tool): surface the reason as an exception.
    raise RuntimeError(detail)


# ── Method-body placement (out-of-line-bodies cutover) ───────────────────────
# The C++ backend can emit each non-template class's method/ctor/dtor BODIES
# either INLINE in the class body (the historical form) or OUT-OF-LINE as
# `inline Ret Class::method(){...}` after every class is defined. Out-of-line
# collapses the class-definition ordering problem to the two STRUCTURAL edges
# (EXTENDS + by-value field) and lets a by-value cycle be a real diagnostic
# (E4028). Selected by `EV_EMIT_BODIES` (the `--emit-bodies` CLI flag sets it).
EMIT_BODIES_MODES = ("inline", "outofline")
# Cutover flipped 2026-07-16: method bodies are emitted OUT-OF-LINE by default.
# `inline` stays selectable as the reversible fallback (`--emit-bodies inline` /
# `EV_EMIT_BODIES=inline`).
_DEFAULT_BODIES = "outofline"
_ENV_BODIES = "EV_EMIT_BODIES"


def emit_bodies() -> str:
    """Return the method-body placement mode (default `outofline`).
    Raises on an unknown value so a typo fails loudly."""
    m = os.environ.get(_ENV_BODIES, _DEFAULT_BODIES)
    if m not in EMIT_BODIES_MODES:
        raise ValueError(f"unknown {_ENV_BODIES}={m!r}; valid: {', '.join(EMIT_BODIES_MODES)}")
    return m


def set_emit_bodies(name: str) -> None:
    """Install the body-placement mode (the `--emit-bodies` CLI flag calls this)."""
    if name not in EMIT_BODIES_MODES:
        raise ValueError(
            f"unknown emit-bodies mode {name!r}; valid: {', '.join(EMIT_BODIES_MODES)}"
        )
    os.environ[_ENV_BODIES] = name
