# compiler/driver/sidecar_writer.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Writes the `.evir` sidecar — after a clean verify, so the file is a
certificate. Moved out of `cxx_emit/emit_entry.py` (compiler stage restructure,
Phase 2 of 11): writing the EvIR is not a C++ concern."""


def write_evir_sidecar(evir, target) -> None:
    """Write `<Module>.evir` — called immediately after run_verify(), which is what
    gives the artifact its defining property: **a `.evir` is only ever written for a
    program that PASSED VERIFICATION.** It is a certificate, never an unsound body.

    driver/lowering_sequence.lower_and_verify is the one caller, for every entry
    path. Only a target that names an `evir_out` path gets a file: a module's
    source target and the kernel's target do; a header target and a single file
    do not, which is what makes the write happen once per module.

    Writing an artifact is not a legality decision. A serializer exception is
    turned by the E9039 catch-all into a located diagnostic rather than a raw
    traceback."""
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
