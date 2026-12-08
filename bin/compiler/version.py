# compiler/version.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Compiler version + subgroup map.

The compiler is a versioned *component* in the same scheme as the kernel and
the modules: ``MAJOR.MINOR.PATCH+BUILD``, written, not derived. The
value lives in ``bin/compiler.version``, read by
:mod:`compiler.common.compiler_version`; ``ces.Compiler.VERSION`` reads the same
value, so there is one source of truth.
"""

from __future__ import annotations

from compiler.common.compiler_version import COMPILER_VERSION  # noqa: F401  (re-export)


# File-subgroups of the compiler, matched (fnmatch) against the path of each
# changed file *relative to* ``bin/compiler/``. Directory-derived: the compiler
# is already subpackaged.
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
COMPILER_SUBGROUPS = {
    "parse":          ["parse/*"],
    "analyze":        ["analyze/*"],
    "evir":           ["evir/*"],
    "cxx_emit":       ["cxx_emit/*"],
    "root":           ["*.py"],
}
# fmt: on


def compiler_provenance() -> dict:
    """Does:    computes the provenance dict for the compiler component itself (the
             ``compiler/`` folder this file sits in).
    When:    the ``evc`` entry script, for its ``--version`` / ``--buildinfo`` flags.
    Expects: nothing.
    Returns: the dict buildinfo.compute_provenance builds for component "evc", over every
             ``*.py`` file grouped by COMPILER_SUBGROUPS, with COMPILER_VERSION as the
             manifest version and no persisted counter.
    Mutates: nothing here; compute_provenance may read files and version-control state.
    Fails:   never.
    Errors:  none of its own; an error from compute_provenance propagates.

    Lazily imports :mod:`compiler.driver.buildinfo` so a plain ``import version`` stays
    cheap.
    """
    from pathlib import Path
    from compiler.driver import buildinfo

    folder = Path(__file__).resolve().parent  # bin/compiler/
    return buildinfo.compute_provenance(
        component="evc",
        folder=folder,
        groups=COMPILER_SUBGROUPS,
        manifest_version=COMPILER_VERSION,
        out_dir=None,  # compiler keeps no persisted counter
        source_globs=("*.py",),
    )
