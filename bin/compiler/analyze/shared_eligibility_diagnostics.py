# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/shared_eligibility_diagnostics.py — ARC shared-eligibility analysis
# (V1 ARC)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Decide which class TYPES are *shared-eligible* — owned via the
#   atomically reference-counted `_ev_shared<T>` handle rather than the
#   zero-cost unique owner `_ev_unique<T>` (ENVZN_CONSTITUTION.md I.I.i).
#
#   A type is shared-eligible iff it is a `SHARED CLASS`. Its owner holds the
#   first strong count and every `SHARED MUTABLE REFERENCE` holder shares it,
#   so the referent lives until the last of them drops. That is a runtime
#   BACKSTOP, never a licence: the analyzer still proves the owner outlives
#   each holder (E3048), and nothing is ever promoted — no plain class becomes
#   shared, and no unprovable reference is accepted because a count exists.
#   Eligibility does not narrow to a SHARED CLASS that some SMR field points
#   at.
#
#   This pass is a PRODUCER: it attaches `program.shared_eligible_types`
#   (a frozenset of base class names) for the emitter's lowering.
#   It emits no diagnostics of its own.
#
#   Cross-module: a type's owning shape is fixed at the module that DEFINES it.
#   The `SHARED` class marker rides in `.headers` (driver/headers_writer.py), so a consumer
#   recognises an imported SHARED CLASS through `TypeUniverse.is_shared_eligible`.
# ─────────────────────────────────────────────────────────────────────────────
"""ARC shared-eligibility analysis — produces `program.shared_eligible_types`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional
from compiler.common import template_names

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _base_name(name: str) -> str:
    """Does:    strips a type name's generic tail: `Channel[T]` / `Channel<T>` -> `Channel`.
    When:    tests/test_templates_m1.py; no caller in the compiler (other analyzer modules
             keep their own copies).
    Expects: name: a type name as written, possibly "".
    Returns: the bare name; "" for ""; a template instance's generated name unchanged, since
             an instance keeps its whole name (see declaration_key).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if template_names.is_instance_name(name):
        return name  # an instance keeps its whole name — see declaration_key
    if not name:
        return ""
    for sep in ("[", "<"):
        if sep in name:
            name = name.split(sep, 1)[0]
    return name.strip()


def compute_shared_eligible_types(
    program: "Program",
    dep_programs: Optional[dict] = None,
) -> frozenset:
    """Does:    names every SHARED CLASS defined in `program`.
    When:    populate_shared_eligible_types; tests/test_shared_eligibility.py.
    Expects: program: the analyzed Program. dep_programs: ignored, kept for the pipeline
             signature.
    Returns: a frozenset of those classes' names; empty when there are none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    EVERY SHARED CLASS is co-owned: its owner is
    the first strong count and each SHARED MUTABLE REFERENCE holder shares it. The old
    narrowing — only a SHARED CLASS some SMR field points at — is dropped: it made a class's
    owning shape depend on whether a reference to it happened to exist, and the dependency
    fallback already ignored it. A type's owning shape is fixed where it is defined, so
    dependencies are not scanned.
    """
    del dep_programs
    return frozenset(c.name for c in program.classes if getattr(c, "is_shared", False))


def populate_shared_eligible_types(
    program: "Program",
    dep_programs: Optional[dict] = None,
) -> None:
    """Does:    attaches `program.shared_eligible_types` for the emitter's lowering.
    When:    the analyzer pipeline's `shared_eligibility` pass (pipeline_definition); tests.
    Expects: program: the analyzed Program. dep_programs: passed through, unused.
    Returns: nothing.
    Mutates: program.shared_eligible_types.
    Fails:   never.
    Errors:  never.
    """
    program.shared_eligible_types = compute_shared_eligible_types(program, dep_programs)
