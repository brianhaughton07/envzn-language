# compiler/driver/sidecar_writer.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Writes the `.evir` sidecar — after a clean verify, so the file is a
certificate. Moved out of `cxx_emit/emit_entry.py` (compiler stage restructure,
Phase 2 of 11): writing the EvIR is not a C++ concern."""


def write_evir_sidecar(evir, target) -> None:
    """Does:    writes `<Module>.evir`, the serialized EvIR of a program that passed
             verification, and, under EV_EVIR_ROUNDTRIP, reads it back to prove it rebuilds
             the same tree.
    When:    driver/lowering_sequence.lower_and_verify, the one caller for every entry path,
             immediately after run_verify() and the E9061 type-id check.
    Expects: evir: the verified EvIR (its `root` and `facts`). target: the BuildTarget; its
             `evir_out` names the sidecar path and its `module_name` is stamped into it.
    Returns: nothing.
    Mutates: writes the sidecar file at target.evir_out; under EV_EVIR_ROUNDTRIP, prints an
             `EV_EVIR_ROUNDTRIP_MISMATCH` line to stderr when the read-back diverges.
    Fails:   does nothing when the target names no `evir_out`: a header target and a single
             file do not, a module's source target and the kernel's target do, which is what
             makes the write happen once per module. A round-trip mismatch is printed, not
             raised.
    Errors:  none of its own; a serializer exception propagates, and the E9039 catch-all
             turns it into a located diagnostic rather than a raw traceback.

    Writing it only after run_verify() gives the artifact its defining property: **a
    `.evir` is only ever written for a program that PASSED VERIFICATION.** It is a
    certificate, never an unsound body. Writing an artifact is not a legality decision.
    """
    sidecar_path = getattr(target, "evir_out", None)
    # No sidecar path on this target: nothing to write.
    if not sidecar_path:
        return
    import os
    from compiler.evir import serialize

    compiler_fingerprint = serialize.compiler_fingerprint()
    serialize.write_evir(
        evir.root, sidecar_path, target.module_name, compiler_fingerprint, facts=evir.facts
    )

    # EV_EVIR_ROUNDTRIP — the FIDELITY self-check, against REAL IR on a REAL build.
    #
    # The codec's round-trip property was only ever pytest-proven over a two-node
    # hand-built fixture, while this file's own header claimed it was "proven over the
    # whole kernel". It was not. A fixture that small exercises almost none of the node
    # set, and fidelity is the one property whose failure is SILENT: a tree that comes
    # back subtly different does not crash — it quietly hands the memory-safety walk a
    # lie. So the real proof has to run over real modules, and this is it.
    #
    # Read the file we just wrote back off disk and require it to reconstruct the exact
    # tree that produced it. Off by default (it doubles sidecar cost); `run_evir_
    # roundtrip.sh` turns it on over the kernel + every smoke as a binary gate.
    # Measurement only — it never alters emit, so golden stays byte-identical with it on.
    if os.environ.get("EV_EVIR_ROUNDTRIP", "") not in ("", "0", "false", "no"):
        import sys

        first_divergence = serialize.roundtrip_check(
            evir.root, sidecar_path, target.module_name, compiler_fingerprint, facts=evir.facts
        )
        # An empty answer means the file reconstructed the exact tree.
        if first_divergence:
            print(
                f"EV_EVIR_ROUNDTRIP_MISMATCH {target.module_name}: {first_divergence}",
                file=sys.stderr,
            )
