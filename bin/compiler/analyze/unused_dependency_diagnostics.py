# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/unused_dependency_diagnostics.py — unused declared dep lint
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.unused_dependency_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Fire W10071 for a module DEPENDENCY that is declared in the manifest but
#   never referenced anywhere in the module's sources — dead weight that slows
#   builds and misleads the reader about what the module actually uses. The one
#   genuine gap left by the existing usage warnings (unused locals = W10002,
#   unused fields = W10025/W10039 already cover the in-class cases). Lint-only
#   advisory.
#
#   Conservative: a dependency counts as USED if its module name appears as a
#   TypeRef namespace (`Dep::Thing`) OR any type name it exports is referenced
#   by bare name anywhere. Only a dependency mentioned in NEITHER form is
#   flagged, so a dep referenced through any type reference is never nagged.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.unused_dependency_diagnostics — fire W10071 on a declared
module dependency that is never referenced. Lint-only advisory."""

from __future__ import annotations

from compiler.common import ces
from compiler.analyze.support import _iter_type_refs

_W_UNUSED_DEPENDENCY = 10071
# Never flag the implicit kernel dependency.
_KERNEL_MODULE = "ENVZN"


def _exported_bare_names(dep_program) -> set:
    """Bare (non-`ns::`-qualified) type names a dep module exports."""
    names: set = set()
    for kind in ("classes", "interfaces", "structs", "enums", "groups"):
        for n in getattr(dep_program, kind, None) or []:
            nm = getattr(n, "name", None)
            if isinstance(nm, str) and "::" not in nm:
                names.add(nm)
    return names


def diagnose_unused_dependency(
    program: "object", module_name: str, dep_programs: dict, src: str = ""
) -> None:
    """Fire W10071 for every declared dependency that is never referenced.

    Two run contexts: a real compile routes findings through
    `ces._ces.report_warning`; the pass-unit harness (`ces._ces is None`)
    RAISES a `ValueError` naming the fired codes."""
    if not dep_programs:
        return
    # Module-level finding: the dependency lives in the manifest (no line), so
    # anchor at a representative source — the merged program.source_file is
    # empty in module mode, so fall back to the first declared class's file.
    source = src or getattr(program, "source_file", "") or ""
    if not source:
        for c in getattr(program, "classes", None) or []:
            cs = getattr(c, "source_file", "") or ""
            if cs:
                source = cs
                break

    # Every type name + namespace referenced anywhere in the module.
    used_names: set = set()
    used_namespaces: set = set()
    for tr in _iter_type_refs(program):
        nm = getattr(tr, "name", None)
        if isinstance(nm, str):
            used_names.add(nm)
        ns = getattr(tr, "namespace", None)
        if isinstance(ns, str):
            used_namespaces.add(ns)

    findings: list = []
    for dep_name, dep_program in dep_programs.items():
        if dep_name in (_KERNEL_MODULE, module_name):
            continue
        if dep_name in used_namespaces or dep_name in used_names:
            continue
        if _exported_bare_names(dep_program) & used_names:
            continue
        findings.append(dep_name)

    if not findings:
        return
    if ces._ces is None:
        codes = " ".join(f"W{_W_UNUSED_DEPENDENCY}" for _ in findings)
        raise ValueError(f"unused-dependency [{codes}] {findings}")
    for _dep in findings:
        # Module-level finding — anchor at the module's representative source
        # (the dependency lives in the manifest, which has no line).
        ces._ces.report_warning(_W_UNUSED_DEPENDENCY, source, 0, 0)
