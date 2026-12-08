# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/shared_class_diagnostics.py — SHARED CLASS monitor contract +
# SHARED MUTABLE REFERENCE referent gate (V1 Part H, 2026-05-28)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A `SHARED CLASS` is an interior-mutable monitor: it is meant to be held
#   across holders via `SHARED MUTABLE REFERENCE`, which waives the
#   exclusive-write guarantee. That waiver is sound only if the referent
#   actually serialises its own access. This pass enforces the contract
#   that makes it so:
#
#     E2115  a SHARED CLASS must `IMPLEMENTS Shareable`.
#     E2116  every data field of a SHARED CLASS must be PRIVATE (no
#            PUBLIC / SHARED / PROTECTED / INTERNAL exposure).
#     E2117  `SHARED MUTABLE REFERENCE T` requires T to be a SHARED CLASS
#            (checked for in-program referents; cross-module referents are
#            trusted until `.headers` carry the SHARED marker).
#
#   The internal *synchronization* of a SHARED CLASS is the author's
#   responsibility for now — the auto-gating `AUTO SYNCHRONIZED CLASS`
#   form (wrap every method in `SYNCHRONIZED(.mutex)`) is a deferred V1
#   to-do. The all-PRIVATE-fields rule is the enforced guard rail: it
#   guarantees the only access path is the (author-synchronized) methods.
# ─────────────────────────────────────────────────────────────────────────────
"""SHARED CLASS / SHARED MUTABLE REFERENCE enforcement (E2115–E2117)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from compiler.common import template_names

from compiler.common import ces
from compiler.common.supertype_edges import class_interface_refs, qualified_edge_name

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


# Field access modifiers that expose state beyond the declaring class.
_EXPOSING_FIELD_MODIFIERS = {"PUBLIC", "SHARED", "PROTECTED"}


def _base_name(name: str) -> str:
    """Strip a generic tail: `Foo[T]` / `Foo<T>` → `Foo`."""
    if template_names.is_instance_name(name):
        return name  # M1 (§6.3.1): an instance keeps its whole name — declaration_key
    if not name:
        return ""
    for sep in ("[", "<"):
        if sep in name:
            name = name.split(sep, 1)[0]
    return name.strip()


def _fire(code: int, src: str, line: int, msg: str, at=None) -> None:
    if ces._ces:
        ces._ces.report_fatal(code, src, line, at=at)
    raise ValueError(f"line {line}: {msg} (E{code})")


def diagnose_shared_classes(program: "Program") -> None:
    """Walk `program.classes` enforcing the SHARED CLASS monitor contract
    (E2115/E2116) and the SHARED MUTABLE REFERENCE referent rule (E2117)."""
    src = getattr(program, "source_file", "")
    in_program = {c.name for c in program.classes}

    for c in program.classes:
        cline = getattr(c, "line", 0)

        if getattr(c, "is_shared", False):
            _shape_held = True
            # E2115 — must IMPLEMENTS Shareable.
            impl = {_base_name(qualified_edge_name(i)) for i in class_interface_refs(c)}
            if "Shareable" not in impl:
                _fire(2115, src, cline, f"SHARED CLASS '{c.name}' must IMPLEMENTS Shareable")

            # E2116 — every data field PRIVATE (no external exposure).
            for f in getattr(c, "fields", None) or []:
                if getattr(f, "is_constant", False):
                    continue  # CONSTANT is immutable — no mutation hazard.
                mods = set(getattr(f, "modifiers", None) or [])
                # A BARE field is public by default and exposed too (I.K.ii (e)); until
                # 2026-11-30 only the named modifiers counted, so `int32 count` passed.
                exposed = (
                    bool(mods & _EXPOSING_FIELD_MODIFIERS)
                    or getattr(f, "is_internal", False)
                    or not (getattr(f, "is_private", False) or "PRIVATE" in mods)
                )
                if exposed:
                    _fire(
                        2116,
                        src,
                        getattr(f, "line", cline),
                        f"SHARED CLASS '{c.name}' field '{f.name}' must be "
                        f"PRIVATE — a monitor exposes no mutable field",
                        at=f,
                    )
            # The positive branch (Phase 9 of 11, step 4): Shareable, every data field
            # PRIVATE (both checked above, fatally), and no field needing 16-byte
            # alignment (E3049's own test, read here rather than repeated).
            from compiler.analyze.shared_layout_diagnostics import _decl_index, _overaligned_field

            if _shape_held and _overaligned_field(c, _decl_index(program), subst={}) is None:
                _vouch(program, c, "SHARED_SHAPE")

        # E2117 — SHARED MUTABLE REFERENCE referent must be a SHARED CLASS.
        for f in getattr(c, "fields", None) or []:
            if not getattr(f, "is_mutable_reference", False):
                continue
            ftype = getattr(f, "type", None)
            tname = _base_name(getattr(ftype, "name", "") if ftype is not None else "")
            # Only enforce for referents defined in this program; a cross-
            # module referent's SHARED marker isn't carried in .headers yet,
            # so trust it rather than false-positive.
            if tname in in_program:
                referent = next((x for x in program.classes if x.name == tname), None)
                if referent is not None and not getattr(referent, "is_shared", False):
                    _fire(
                        2117,
                        src,
                        getattr(f, "line", cline),
                        f"SHARED MUTABLE REFERENCE field '{f.name}' references "
                        f"'{tname}', which is not a SHARED CLASS",
                        at=f,
                    )
            else:
                # A dependency's class, read from its `.headers`, which now carry the
                # SHARED marker (`SHARED CLASS Channel[T] IMPLEMENTS Shareable`).
                tables = getattr(program, "symbols", None)
                referent = tables.lookup_class(tname) if tables is not None else None
            if referent is not None and getattr(referent, "is_shared", False):
                _vouch(program, f, "SHARED_REFERENCE_TARGET")


def _vouch(program, node, claim_name: str) -> None:
    """Vouch `claim_name` on `node` from a rule's positive branch, where it is owed."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(node) or not ledger.entry_of(node).owes(claim_name):
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, node, getattr(owed, claim_name), "shared_class")
