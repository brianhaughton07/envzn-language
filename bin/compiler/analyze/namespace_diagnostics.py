# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/namespace_diagnostics.py — NAMESPACE structural diagnostics
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.namespace_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Enforce the post-parse structural rules for `NAMESPACE` declarations. A
#   NAMESPACE is a stateless host of free functions — the mirror of a STRUCT
#   (data only, no functions). It may hold CONSTANT data fields and constant
#   arrays, but no variable (mutable) state, and its methods may not be MODIFY.
#   Methods may be public (default), PRIVATE (sibling-only), or INTERNAL
#   (module-visible). INIT / CLEANUP are rejected at parse time (a namespace
#   has no instance lifecycle); the `->`-vs-`.` access rule is E1106
#   (analyze/cross_module_diagnostics._validate_namespaces). What remains for this pass:
#
#     E1107 — a variable (non-CONSTANT) data field in a NAMESPACE
#     E1108 — a MODIFY method in a NAMESPACE
#
#   Pure structural pass over `program.classes` (a NAMESPACE is a ClassDecl with
#   class_kind=NAMESPACE) — no expression typing required. Mirrors
#   singleton_diagnostics, wired right after it in the pipeline.
# ─────────────────────────────────────────────────────────────────────────────
"""NAMESPACE structural diagnostics (E1107 variable field, E1108 MODIFY)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_namespace(program: "Program", src: str = "") -> None:
    """Does:    enforces the two structural rules of a NAMESPACE: it declares only CONSTANT
             data, and no MODIFY method.
    When:    the analyzer pipeline's `namespace` pass (pipeline_definition); also the
             obligation-applicability test.
    Expects: program: the parsed Program; a NAMESPACE is a ClassDecl with is_namespace set.
             src: the fallback source file when a class carries none.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when the program declares no NAMESPACE.
    Errors:  E1107 for the first non-CONSTANT data field, and E1108 for the first MODIFY
             method; each is fatal, so the build fails. With no CES engine, a ValueError
             carrying the code.
    """
    for cls in getattr(program, "classes", []) or []:
        if not cls.is_namespace:
            continue
        _src = getattr(cls, "source_file", "") or src
        _line = getattr(cls, "line", 0) or 0

        # E1107: only CONSTANT data fields (constants + constant arrays).
        for f in cls.fields or []:
            if not f.is_constant:
                if ces._ces:
                    ces._ces.report_fatal(1107, _src, getattr(f, "line", 0) or _line, 0)
                raise ValueError(
                    f"E1107: NAMESPACE `{cls.name}` declares variable field "
                    f"`{f.name}` — a NAMESPACE is stateless and may hold only "
                    f"CONSTANT data fields (and constant arrays). Mark it CONSTANT, "
                    f"or move the mutable state into a class. "
                    f"See ENVZN_CONSTITUTION.md §Namespace."
                )

        # E1108: no MODIFY method (no instance state to modify).
        for m in cls.methods or []:
            if getattr(m, "is_modify", False):
                if ces._ces:
                    ces._ces.report_fatal(1108, _src, getattr(m, "line", 0) or _line, 0)
                raise ValueError(
                    f"E1108: NAMESPACE `{cls.name}` declares MODIFY method "
                    f"`{m.name}` — a NAMESPACE has no instance state, so MODIFY "
                    f"is meaningless. Remove MODIFY. "
                    f"See ENVZN_CONSTITUTION.md §Namespace."
                )
