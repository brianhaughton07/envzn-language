# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/shared_class_diagnostics.py — SHARED CLASS monitor contract +
# SHARED MUTABLE REFERENCE referent gate (V1 Part H)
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
    """Does:    strips a type name's generic tail: `Foo[T]` / `Foo<T>` -> `Foo`.
    When:    diagnose_shared_classes, matching IMPLEMENTS edges and field types against class
             names.
    Expects: name: a type name as written, possibly "".
    Returns: the bare name; "" for ""; a template instance's generated name unchanged, since
             an instance keeps its whole name (declaration_key). A `ns::` prefix
             is kept.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if template_names.is_instance_name(name):
        return name  # an instance keeps its whole name — declaration_key
    if not name:
        return ""
    for sep in ("[", "<"):
        if sep in name:
            name = name.split(sep, 1)[0]
    return name.strip()


def _fire(code: int, src: str, line: int, msg: str, at=None) -> None:
    """Does:    reports a fatal diagnostic and ends the pass.
    When:    diagnose_shared_classes, on the first broken SHARED CLASS rule.
    Expects: code: the diagnostic number. src, line: its location. msg: the message used when
             no CES engine is active. at: the node to span, or None.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E<code> through the CES engine, which never returns: RecoverableError below the
             --max-errors cap, so later errors are still collected, and SystemExit at it.
             With no engine, a ValueError carrying msg and the code.
    """
    if ces._ces:
        ces._ces.report_fatal(code, src, line, at=at)
    raise ValueError(f"line {line}: {msg} (E{code})")


def diagnose_shared_classes(program: "Program") -> None:
    """Does:    enforces the SHARED CLASS monitor contract and the SHARED MUTABLE REFERENCE
             referent rule, and vouches the proofs each positive branch earns.
    When:    the analyzer pipeline's `shared_class_diagnostics` pass (pipeline_definition);
             also the obligation-applicability test.
    Expects: program: the analyzed Program; its `symbols` tables, when present, resolve a
             dependency's class.
    Returns: nothing.
    Mutates: the program's verdict ledger, through _vouch: SHARED_SHAPE on a SHARED CLASS that
             implements Shareable, keeps every data field PRIVATE and has no field needing
             16-byte alignment (E3049's own test); SHARED_REFERENCE_TARGET on a SHARED MUTABLE
             REFERENCE field whose referent is a SHARED CLASS.
    Fails:   does nothing for a program with no SHARED CLASS and no SHARED MUTABLE REFERENCE.
             A referent from a dependency is never rejected, only vouched when its `.headers`
             entry carries the SHARED marker.
    Errors:  E2115 for a SHARED CLASS without IMPLEMENTS Shareable; E2116 for a non-CONSTANT
             field that is not PRIVATE (a bare field is public by default, so it counts);
             E2117 for a SHARED MUTABLE REFERENCE
             field whose in-program referent is not a SHARED CLASS. Each is fatal, so the build
             fails.
    """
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
                # A BARE field is public by default and exposed too (I.K.ii (e)), so
                # `int32 count` counts as much as a field with a named modifier.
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
            # The positive branch: Shareable, every data field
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
    """Does:    vouches `claim_name` on `node` from a rule's positive branch, where it is owed.
    When:    diagnose_shared_classes, for SHARED_SHAPE and SHARED_REFERENCE_TARGET.
    Expects: program: the Program, possibly carrying a verdict_ledger. node: the ClassDecl or
             field. claim_name: an attribute name in acceptance.obligations.
    Returns: nothing.
    Mutates: the verdict ledger, recording the claim against `node` with source
             "shared_class".
    Fails:   does nothing when there is no ledger, `node` has no entry, or the entry does not
             owe the claim.
    Errors:  none of its own; an error from vouch propagates.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(node) or not ledger.entry_of(node).owes(claim_name):
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, node, getattr(owed, claim_name), "shared_class")
