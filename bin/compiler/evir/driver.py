# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/driver.py — the lowering stage's driver: one analyzed program in, one EvIR out.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""The lowering stage's driver: one analyzed program in, one EvIR out.

This is the target-agnostic seat of `build_ir`. A module is lowered ONCE, here,
and every later stage (verify, the `.evir` sidecar, each emitter) reads the
EvIR this returns instead of lowering again for itself.
"""


def lower_program(program, dependency_programs, target, template_instantiations=None):
    """Does:    lowers an analyzed `program` to EvIR for `target`.
    When:    driver/lowering_sequence.py, once per module build, right after analysis and before
             verify and any emitter.
    Expects: program: the analyzed Program. dependency_programs: a dependency module's name mapped
             to its analyzed Program, or None when the module has none. target: the BuildTarget.
             template_instantiations: the analyzer's template collection (see
             `analyze/templates/collect.collect_for_lowering`), handed to the facts as data; None
             when no collector ran.
    Returns: the EvIR build_ir returns.
    Mutates: nothing of its own; build_ir's effects are its own.
    Fails:   never.
    Errors:  none of its own; whatever build_ir raises or reports propagates.
    """
    from compiler.evir.build_ir import build_ir

    return build_ir(
        program,
        dependency_programs or {},
        target=target,
        template_instantiations=template_instantiations,
    )
