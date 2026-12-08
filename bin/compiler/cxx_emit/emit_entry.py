# compiler/cxx_emit/emit_entry.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Second-gen (evir) emit entry points — the ONE place in `compiler/evir/`
permitted to surface a CES diagnostic.

Everything else under `compiler/evir/` is error-code-free by design: the analyzer
owns every legality decision, and by the time IR exists the program is already
known-legal. This module holds the single sanctioned exception
(Brian-approved): a *truly generic* catch-all. Any exception that escapes IR
construction or emit — an unresolved type, an unhandled node shape, anything we
"didn't expect and don't know how to handle" — is converted into the located
generic diagnostic **E9039** instead of a raw Python traceback. It is deliberately
construct-agnostic: it knows nothing about *what* failed, only *where* (when the
failure carries an AST node). A genuine CES diagnostic (RecoverableError) raised
upstream is re-raised untouched — never masked.
"""
# DEAD-CANDIDATE 2026-10-03 — no production caller since Phase 2 of 11 of the
# compiler stage restructure (docs/specifications-drafted/compiler-stage-restructure-design.md).
# Every entry path now lowers once through driver/lowering_sequence.lower_and_verify
# and renders through cxx_emit/driver.emit_module; `grep -rn emit_entry compiler tests`
# finds no importer. Delete this file after a clean full-suite run, on Brian's call.
#     from compiler.driver.stage_guard import lowering_guard
#     from compiler.driver.sidecar_writer import write_evir_sidecar
#
#
#     def emit_cpp(program, dep_programs, *, target):
#         """build_ir → verify (memory-safety walk) → IrEmitter.emit_cpp(), under the
#         generic catch-all. verify runs once per module here (the `.cpp` path is emitted
#         for every module, before `.hpp`); a reported diagnostic raises and stops the
#         build before any C++ is written."""
#         from compiler.evir.build_ir import build_ir
#         from compiler.cxx_emit.emitter import IrEmitter
#         from compiler.verify.driver import run_verify
#         with lowering_guard(program, target):
#             evir = build_ir(program, dep_programs or {}, target=target)
#             run_verify(evir)   # sees the IrDrop markers; IrEmitter strips them for V2 emit
#             write_evir_sidecar(evir, target)
#             return IrEmitter(evir).emit_cpp()
#
#
#     def emit_hpp(program, dep_programs, *, target):
#         """build_ir → IrEmitter.emit_hpp(), under the generic catch-all."""
#         from compiler.evir.build_ir import build_ir
#         from compiler.cxx_emit.emitter import IrEmitter
#         with lowering_guard(program, target):
#             evir = build_ir(program, dep_programs or {}, target=target)
#             return IrEmitter(evir).emit_hpp()   # IrEmitter strips IrDrop for V2 emit
