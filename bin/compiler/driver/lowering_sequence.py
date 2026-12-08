# compiler/driver/lowering_sequence.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Lower once, verify, certify — the target-agnostic middle of every build.

Every entry path (a module, the kernel, a single file) runs this exact
sequence once, before any emitter sees the program. It used to live inside the
C++ emitter, which lowered a module twice (once for the `.cpp`, again for the
`.hpp`) and left the kernel to re-assemble the same three steps by hand.
"""

from compiler.driver.stage_guard import lowering_guard
from compiler.driver.sidecar_writer import write_evir_sidecar


def lower_and_verify(program, dependency_programs, target):
    """Lower `program` to EvIR, run the memory-safety walk over it, and write the
    `.evir` sidecar — all under the E9039 guard. Returns the EvIR. Between the walk
    and the sidecar, every type is checked for a module (E9061).

    The order is load-bearing. `run_verify` reads the IrDrop scope-exit markers,
    which the emitter later strips, so it must see the EvIR before any emitter
    does. The sidecar is written only after a clean verify, which is what makes
    a `.evir` file a certificate. A diagnostic from either step raises, so
    nothing is emitted for a program that failed."""
    from compiler.analyze.templates.collect import collect_for_lowering
    from compiler.evir.driver import lower_program
    from compiler.verify import type_id_modules
    from compiler.verify.driver import run_verify
    from compiler.verify.value_slots import check_value_slot_defaults

    with lowering_guard(program, target):
        # The analyzer's template collection, run where build_ir used to run it
        # itself and handed to lowering as data (Phase 6 of 11).
        template_instantiations = collect_for_lowering(program)
        evir = lower_program(
            program, dependency_programs, target, template_instantiations=template_instantiations
        )
        evir = run_verify(evir)
        # E1159: an array slot of a value class is default-constructed, so the
        # class needs a default (2026-11-10).
        check_value_slot_defaults(evir)
        # E9061: no type leaves the verifier without a module. After verify, so it
        # judges exactly what was certified; before the sidecar, so a `.evir` is
        # never written holding an id that could collide with another module's.
        type_id_modules.check_type_id_modules(evir)
        write_evir_sidecar(evir, target)
    return evir
