# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/foreign_type_diagnostics.py — FOREIGN_TYPE burn-the-ships rule
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.foreign_type_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Burn-the-ships rule (2026-05-05): the `FOREIGN_TYPE` keyword stays
#   reserved in the parser but every use of it in source is a fatal
#   error. The replacement is per-occurrence: a `_cxx<type>`
#   reserved-namespace type (kernel) or a properly-modelled Envzn
#   class (consumer modules). Fires as `ValueError` — no E/W code.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   `_validate_no_foreign_type(program, module_name)` walks every class
#   field and raises if `field.foreign_cpp_type` is set. The error
#   message names the offending `<module>.<class>.<field>` site and
#   the original `FOREIGN_TYPE (cpp_type)` annotation so the dev can
#   pick a replacement.
#
#   Wired into the pipeline by `analyze/pipeline_definition.build_pipeline()`;
#   extracted from `module_driver.py` during the analyzer-pass /
#   diagnostic-module split.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Public entry
#       _validate_no_foreign_type(program, module_name)
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.foreign_type_diagnostics — `FOREIGN_TYPE` deprecation.

Burn-the-ships rule (2026-05-05): the `FOREIGN_TYPE` keyword stays
reserved (the parser keeps recognising it) but every use in source is
a fatal error. Replacement is per-occurrence — a `_cxx<type>`
reserved-namespace type (kernel) or a properly modelled Envzn class
(consumer modules).

Extracted from `module_driver.py` (analyzer-pass / diagnostic-module
split). Wired into the pipeline by `analyze/pipeline_definition.build_pipeline()`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _validate_no_foreign_type(program: "Program", module_name: str, src: str = "") -> None:
    """Walk every class field; fire when `foreign_cpp_type` is set. The
    error names the offending site so the replacement can be chosen
    per-occurrence, in its own class's file (the merged program's is empty
    for a multi-file module; Phase 7 of 11, step 14)."""
    for c in program.classes:
        for f in c.fields or []:
            if getattr(f, "foreign_cpp_type", None) is not None:
                if ces._ces:
                    ces._ces.report_fatal(6063, getattr(c, "source_file", "") or src, 0, 0, at=f)
                raise ValueError(
                    f"Module '{module_name}' class '{c.name}' field "
                    f"'{f.name}': `FOREIGN_TYPE ({f.foreign_cpp_type})` is "
                    f"deprecated. Replace with the appropriate `_cxx<type>` "
                    f"reserved-namespace type (kernel-only) or model the "
                    f"underlying C++ type as a proper Envzn class. The "
                    f"`FOREIGN_TYPE` keyword stays reserved but cannot be "
                    f"used in source."
                )
