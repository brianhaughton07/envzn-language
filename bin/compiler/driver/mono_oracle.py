# ─────────────────────────────────────────────────────────────────────────────
# compiler/driver/mono_oracle.py — the producer's source, for the §6-vs-§7 oracle
# (#76 §7.3, R13 as amended by R18; plan Phase 5).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.driver.mono_oracle
#
# The oracle (analyze/templates/crossmodule.oracle) instantiates a dependency's
# template twice — from its publication and from the producer's source — and
# diffs the two. Reading the source means PARSING it, which `analyze/` may not
# do (run_stage_layering.sh), so the driver hands the analyzer a reader.
#
# Off unless `EV_MONO_ORACLE` names the producers' source directories:
#     EV_MONO_ORACLE="ENVZN=/repo/kernel/src,Json=/repo/Json/src"
# A consumer only ever has the four shipped artifacts; the oracle is a CI gate
# run where the producer repo is present (§7.3).
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import os


def _roots(spec: str) -> dict:
    out = {}
    for part in spec.split(","):
        module, sep, path = part.partition("=")
        if sep and module.strip() and path.strip():
            out[module.strip()] = path.strip()
    return out


def parse_source(text: str, file: str):
    """`(text, file) -> Program`: the parser, handed to the analyzer as
    `AnalysisCtx.parse_source` for source it synthesizes (the §6.7 archetypes)."""
    from compiler.parse.parser import parse
    from compiler.parse.tokens import tokenize

    return parse(tokenize(text, source_file=file), source_file=file, single_file_mode=True)


def producer_source_reader(spec: str | None = None):
    """`(module, relative_path, name) -> declaration | None | str`, or None when
    the oracle is off. None: that module's source is not configured. A string:
    why the declaration could not be read."""
    spec = os.environ.get("EV_MONO_ORACLE", "") if spec is None else spec
    roots = _roots(spec)
    if not roots:
        return None
    from compiler.parse.parser import parse
    from compiler.parse.tokens import tokenize

    parsed: dict = {}

    def read(module: str, rel: str, name: str):
        root = roots.get(module)
        if root is None:
            return None
        path = os.path.join(root, rel)
        if path not in parsed:
            try:
                with open(path, encoding="utf-8") as f:
                    text = f.read()
                parsed[path] = parse(
                    tokenize(text, source_file=path), source_file=path, single_file_mode=True
                )
            except Exception as error:  # noqa: BLE001 — reported, never raised
                parsed[path] = f"producer source {rel} unreadable ({type(error).__name__}: {error})"
        prog = parsed[path]
        if isinstance(prog, str):
            return prog
        decl = next((d for d in list(prog.classes) + list(prog.interfaces) if d.name == name), None)
        return decl if decl is not None else f"{name} is not declared in {rel}"

    return read
