# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/conversion_coherence_diagnostics.py — CONVERSIONS coherence
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.conversion_coherence_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Two declaration-site rules for the `AS`/`INTO` conversion surface
#  . The surface is a homegrown typeclass: a use site
#   `x INTO T` resolves against a flat global registry keyed by the
#   `(source-type, target-type)` pair, built over the current module + its
#   dependencies. With no coherence checking that registry silently resolved
#   clashes last-writer-wins, so a downstream module could shadow a kernel
#   conversion with no diagnostic. These rules close that hole:
#
#     E2088  conversion:duplicate-pair — a `(src -> tgt)` pair is declared
#            more than once across the module + its dependencies. (Mirrors
#            instance-coherence in trait/typeclass systems.)
#     E2089  conversion:orphan-rule — a module declares a `(src -> tgt)` pair
#            but owns neither the source nor the target type. Primitives and
#            kernel types are owned by ENVZN, so only the kernel may declare
#            primitive<->primitive / primitive<->kernel-class conversions.
#            (Mirrors the Rust orphan rule.)
#
#   Both are `major` (build-failing). The pass walks only the *current*
#   module's CONVERSIONS operators (dependencies were checked when they built);
#   dependency operators seed the duplicate-detection set so a cross-module
#   clash is caught.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Precedence is duplicate-first: a redefinition reports E2088 (matching the
#   "redefinition" framing) and the orphan check is skipped for that operator;
#   a non-duplicate orphan reports E2089. Two distinct modules can never
#   *legitimately* (non-orphan) define the same pair — each type is owned by
#   exactly one module, and an all-kernel-type pair is an orphan for every
#   module but ENVZN — so the duplicate set is well-defined.
#
#   Structural pass over `program.conversions` (no expression typing). Wired
#   after symbol-table build so `program.symbols.declared_in` is populated.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   run(program, dep_programs, module_name)  — public entry
#   _owner(type_ref, symbols, module_name)    — owning module of a type
# ─────────────────────────────────────────────────────────────────────────────
"""CONVERSIONS coherence (E2088) + orphan-rule (E2089) diagnostics."""

from compiler.common import ces
from compiler.common.primitives import is_primitive
from compiler.common.conversions import ConversionKind, conversion_type_token, conversion_type_label

# Primitives and the bare kernel runtime types are language-level — attributed
# to the kernel module for ownership purposes. (The kernel's module name.)
_KERNEL_MODULE = "ENVZN"


def _owner(type_ref, symbols, module_name: str) -> "str | None":
    """The module that owns/defines `type_ref` (its base type, ignoring
    array-ness). Primitives are owned by the kernel (ENVZN). Class / struct /
    interface / enum types are resolved through `symbols.declared_in`, which
    records each type's defining module (the current module for local decls,
    the dependency namespace for imported ones). Returns None for an unknown
    type."""
    base = getattr(type_ref, "name", None)
    if base is None:
        return None
    if is_primitive(base):
        return _KERNEL_MODULE
    declared_in = getattr(symbols, "declared_in", None) or {}
    return declared_in.get(base)


def _build_use_site_registry(program, dep_programs) -> None:
    """Populate `program.conversion_registry`: (src-token, tgt-token) →
    `ConversionKind` over this module's CONVERSIONS + its dependencies'. The
    use-site E2086/E2087 check (expr_diagnostics) resolves a `value AS/INTO T`
    against it. Mirrors the emitter's `_build_conversion_registry`.

    THE VALUE CARRIES THE RETURN SHAPE, not just the keyword. I.D.viii(d) splits
    the two axes — the keyword is LOSS, the return shape is FALLIBILITY — so the
    keyword alone cannot tell a use site whether the result is a plain value or
    the pipe-XOR pair that (e) requires be consumed as an `IF`/`WHILE`
    condition. `ConversionKind` is a `str` subclass, so every reader that
    compares the value to `"AS"` / `"INTO"` is unaffected.
    """
    registry: dict = {}
    progs = [program] + list((dep_programs or {}).values())
    for prog in progs:
        for conv in getattr(prog, "conversions", None) or []:
            for op in conv.operators:
                src = conversion_type_token(
                    getattr(op.from_param.type, "name", None),
                    getattr(op.from_param.type, "is_array", False),
                )
                tgt = conversion_type_token(
                    getattr(op.return_type, "name", None),
                    getattr(op.return_type, "is_array", False),
                )
                if src and tgt:
                    registry[(src, tgt)] = ConversionKind(
                        getattr(op, "kind", "AS"), getattr(op, "return_is_pipe", False)
                    )
    program.conversion_registry = registry


def run(program, dep_programs=None, module_name: str = "") -> None:
    """Enforce conversion coherence (E2088) and the orphan rule (E2089) over
    `program.conversions`. `dep_programs` is the `dict[modname, Program]` of
    dependencies (their conversions seed the duplicate set); `module_name` is
    the module being compiled (for ownership)."""
    # Build the merged use-site registry first (deps + local), stashed on the
    # program for the use-site E2086/E2087 check in expr_diagnostics (which runs
    # after expr_typing, where ConvertExpr source types are available). Keyed by
    # (src-token, tgt-token) → operator kind ("AS" lossy | "INTO" lossless),
    # mirroring the emitter's _build_conversion_registry. Built unconditionally
    # — a use site may reference a *dependency* conversion even when this module
    # declares none.
    _build_use_site_registry(program, dep_programs)
    from compiler.analyze.acceptance.obligations import CONVERSION_DECLARABLE, CONVERSIONS_COHERENT
    from compiler.analyze.acceptance.proof import vouch

    if not getattr(program, "conversions", None):
        # No conversion declared: no pair can be declared twice.
        vouch(program, program, CONVERSIONS_COHERENT, "conversion_coherence")
        return
    symbols = getattr(program, "symbols", None)

    # seen: pair-key -> origin tuple.
    #   local origin: ("local", host_name, source_file, line)   — exact site
    #   dep   origin: ("dep",   host_name, dep_module)           — coarse (the
    #         .headers round-trip drops the operator's true source line)
    seen: dict = {}
    for depname, dep in (dep_programs or {}).items():
        for conv in getattr(dep, "conversions", None) or []:
            for op in conv.operators:
                key = (
                    conversion_type_token(
                        getattr(op.from_param.type, "name", None),
                        getattr(op.from_param.type, "is_array", False),
                    ),
                    conversion_type_token(
                        getattr(op.return_type, "name", None),
                        getattr(op.return_type, "is_array", False),
                    ),
                )
                if key[0] and key[1]:
                    seen.setdefault(key, ("dep", conv.name, depname))

    judged_every_pair = True
    for conv in program.conversions:
        for op in conv.operators:
            src_ref = op.from_param.type
            tgt_ref = op.return_type
            key = (
                conversion_type_token(
                    getattr(src_ref, "name", None), getattr(src_ref, "is_array", False)
                ),
                conversion_type_token(
                    getattr(tgt_ref, "name", None), getattr(tgt_ref, "is_array", False)
                ),
            )
            if not (key[0] and key[1]):
                judged_every_pair = False
                continue
            pair = f"{conversion_type_label(src_ref)} -> {conversion_type_label(tgt_ref)}"
            loc_file = getattr(op, "source_file", "") or conv.source_file
            loc_line = getattr(op, "line", 0) or 0

            # ── RULE 1 — coherence (E2088) ──────────────────────────────────
            # (Production routes through report_fatal — NoReturn; the trailing
            # `raise ValueError` is reached only in the pass-test harness where
            # `ces._ces is None`, carrying the E-code for assertion.)
            prior = seen.get(key)
            if prior is not None:
                if prior[0] == "local":
                    _, host, pfile, pline = prior
                    where = f"at {pfile}:{pline}"
                else:
                    _, host, dmod = prior
                    where = f"in CONVERSIONS {host} (module {dmod})"
                detail = f"{pair} was previously defined {where}"
                if ces._ces:
                    ces._ces.report_fatal(2088, loc_file, loc_line, 0, detail=detail)
                raise ValueError(f"E2088: duplicate conversion pair — {detail}")

            # ── RULE 2 — orphan rule (E2089) ────────────────────────────────
            src_owner = _owner(src_ref, symbols, module_name)
            tgt_owner = _owner(tgt_ref, symbols, module_name)
            if src_owner != module_name and tgt_owner != module_name:
                detail = (
                    f"{pair}: this module ({module_name}) owns neither type "
                    f"(source owned by {src_owner or 'unknown'}, target owned by "
                    f"{tgt_owner or 'unknown'}) — declare this conversion in a "
                    f"module that defines the source or target"
                )
                if ces._ces:
                    ces._ces.report_fatal(2089, loc_file, loc_line, 0, detail=detail)
                raise ValueError(f"E2089: orphan conversion — {detail}")

            # The positive branch (Phase 9 of 11, step 4): a new pair, declared by a
            # module that owns one of its types.
            vouch(program, op, CONVERSION_DECLARABLE, "conversion_coherence")
            seen[key] = ("local", conv.name, loc_file, loc_line)
    # Every pair was judged and none repeats: the module's conversions are coherent.
    if judged_every_pair:
        vouch(program, program, CONVERSIONS_COHERENT, "conversion_coherence")
