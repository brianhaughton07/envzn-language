# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/shared_eligibility_diagnostics.py — ARC shared-eligibility analysis
# (V1 ARC, 2026-05-29)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Decide which class TYPES are *shared-eligible* — owned via the
#   atomically reference-counted `_ev_shared<T>` handle rather than the
#   zero-cost unique owner `_ev_unique<T>` (ENVZN_CONSTITUTION.md §9.1 / §17).
#
#   A type is shared-eligible iff it is a `SHARED CLASS` (shared-arc-design.md,
#   Brian 2026-09-28). Its owner holds the first strong count and every
#   `SHARED MUTABLE REFERENCE` holder shares it, so the referent lives until
#   the last of them drops. That is a runtime BACKSTOP, never a licence: the
#   analyzer still proves the owner outlives each holder (E3048), and nothing is
#   ever promoted — no plain class becomes shared, and no unprovable reference
#   is accepted because a count exists. (Until 2026-09-28 only a SHARED CLASS
#   that some SMR field pointed at was eligible; that narrowing is dropped.)
#
#   This pass is a PRODUCER: it attaches `program.shared_eligible_types`
#   (a frozenset of base class names) for the emitter's lowering (Phase 5).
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
    """Strip a generic tail: `Channel[T]` / `Channel<T>` → `Channel`."""
    if template_names.is_instance_name(name):
        return name  # M1 (§6.3.1): an instance keeps its whole name — declaration_key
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
    """Return the base names of every SHARED CLASS defined in `program`.

    EVERY SHARED CLASS is co-owned (shared-arc-design.md R4, Brian 2026-09-28):
    its owner is the first strong count and each SHARED MUTABLE REFERENCE holder
    shares it. The old narrowing — only a SHARED CLASS some SMR field points at —
    is dropped: it made a class's owning shape depend on whether a reference to
    it happened to exist, and the dependency fallback already ignored it. A
    type's owning shape is fixed where it is defined, so dependencies are not
    scanned (`dep_programs` is kept for the pipeline signature)."""
    del dep_programs
    return frozenset(c.name for c in program.classes if getattr(c, "is_shared", False))


def populate_shared_eligible_types(
    program: "Program",
    dep_programs: Optional[dict] = None,
) -> None:
    """Pipeline entry — attach `program.shared_eligible_types` for the emitter."""
    program.shared_eligible_types = compute_shared_eligible_types(program, dep_programs)
