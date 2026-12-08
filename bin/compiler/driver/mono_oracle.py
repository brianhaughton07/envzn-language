# ─────────────────────────────────────────────────────────────────────────────
# compiler/driver/mono_oracle.py — the producer's source, for the two-path oracle.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.driver.mono_oracle
#
# The two-path oracle instantiates a dependency's
# template twice — from its publication and from the producer's source — and
# diffs the two. Reading the source means PARSING it, which `analyze/` may not
# do (run_stage_layering.sh), so the driver hands the analyzer a reader.
#
# Off unless `EV_MONO_ORACLE` names the producers' source directories:
#     EV_MONO_ORACLE="ENVZN=/repo/kernel/src,Json=/repo/Json/src"
# A consumer only ever has the four shipped artifacts; the oracle is a CI gate
# run where the producer repo is present.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import os


def _roots(spec: str) -> dict:
    """Does:    parses an `EV_MONO_ORACLE` spec, `Module=/path,Module=/path`, into a table.
    When:    producer_source_reader.
    Expects: spec: the spec text, possibly "".
    Returns: module name -> source directory, both stripped; empty for "".
    Mutates: nothing.
    Fails:   skips a part with no `=`, an empty module name or an empty path.
    Errors:  never.
    """
    out = {}
    for part in spec.split(","):
        module, sep, path = part.partition("=")
        if sep and module.strip() and path.strip():
            out[module.strip()] = path.strip()
    return out


def parse_source(text: str, file: str):
    """Does:    parses Envzn source text into a Program in single-file mode.
    When:    driver/module_build.py hands it to the analyzer as `AnalysisCtx.parse_source`;
             the analyzer calls it on source it synthesizes (the archetypes, AUTO
             codecs, the entry-point runner).
    Expects: text: the source. file: the file name to record on its nodes.
    Returns: the parsed Program.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  none of its own; a lexer or parser diagnostic propagates.
    """
    from compiler.parse.parser import parse
    from compiler.parse.tokens import tokenize

    return parse(tokenize(text, source_file=file), source_file=file, single_file_mode=True)


# POSSIBLE DEAD-CANDIDATE — nothing reads the reader this builds: AnalysisCtx.producer_source
# had one reader, the two-path oracle in templates/crossmodule, which is retired.
def producer_source_reader(spec: str | None = None):
    """Does:    builds the reader the two-path oracle uses to fetch a template
             declaration, read from its producer's source.
    When:    driver/module_build.py, handing the analyzer `producer_source`; the analyzer
             calls the reader from analyze/templates/shadow.py and crossmodule.py.
    Expects: spec: an `EV_MONO_ORACLE`-style spec, or None to read the environment variable.
    Returns: a `read(module, relative_path, name)` function; None when the spec names no
             module, which is how the oracle is off.
    Mutates: nothing.
    Fails:   returns None when the oracle is off.
    Errors:  never.
    """
    spec = os.environ.get("EV_MONO_ORACLE", "") if spec is None else spec
    roots = _roots(spec)
    if not roots:
        return None
    from compiler.parse.parser import parse
    from compiler.parse.tokens import tokenize

    parsed: dict = {}

    def read(module: str, rel: str, name: str):
        """Does:    returns the named class or interface declaration from a producer's source file,
                 parsing each file once.
        When:    the analyzer's template oracle (analyze/templates/crossmodule.py), per
                 template instance whose producer is configured.
        Expects: module: the producing module's name. rel: the file's path relative to that
                 module's source root. name: the declaration's name.
        Returns: the declaration; None when `module` has no configured source; a string saying
                 why when the file is unreadable or does not declare `name`.
        Mutates: caches each parsed file, or its failure message, in the enclosing `parsed`.
        Fails:   returns a reason string instead of raising, for any exception while reading or
                 parsing.
        Errors:  never.
        """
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
