# compiler/version.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Compiler version + subgroup map.

The compiler is a versioned *component* in the same scheme as the kernel and
the modules: ``MAJOR.MINOR.PATCH+BUILD``, written, not derived (Brian,
2026-11-13, replacing the git-derived PATCH this file used to describe). The
value lives in ``bin/compiler.version``, read by
:mod:`compiler.common.compiler_version`; ``ces.Compiler.VERSION`` reads the same
value, so there is one source of truth.
"""

from __future__ import annotations

from compiler.common.compiler_version import COMPILER_VERSION  # noqa: F401  (re-export)

# DEAD-CANDIDATE 2026-11-13 — the curated MAJOR.MINOR with a git-derived PATCH;
# the compiler's version is now written whole in bin/compiler.version. Remove
# after a clean full-suite run.
# COMPILER_VERSION = "2.0"

# DEAD-CANDIDATE 2026-11-17 — the "0.8" release label and its build counter.
# 0.8 is Envzn's marketing label for the whole bundle (Brian, 2026-11-17); it
# belongs on the site and in documents, not in code. `evc --version` prints the
# compiler's own component version (COMPILER_VERSION, bin/compiler.version), and
# docs/build_release_manifest.py carries the bundle label itself. No caller is
# left. Remove after a clean full-suite run.
# # ── THE PUBLIC VERSION ───────────────────────────────────────────────────────
# # What a developer sees, and a DIFFERENT NUMBER from anything above, on purpose.
# #
# # `COMPILER_VERSION` and the `language_version: "2.0"` carried by ~1,072
# # manifests are both internal: the first is this compiler's own lineage, the
# # second an EDITION marker saying which language level a module is written
# # against, in the sense Rust means by `edition = "2021"`. Neither is a claim
# # about maturity — but "2.0" read by a developer on a download page is exactly
# # that claim, and it is one Envzn has not earned. 0.8 says what is true: this is
# # a beta, it is worth looking at, and it is not finished.
# #
# # This number names the language PACKAGE AS A WHOLE — compiler, EvIR, kernel and
# # standard library shipped together. Every component inside keeps its own
# # version and they move independently; the release manifest lists them.
# RELEASE_VERSION = "0.8"
#
#
# def release_version() -> str:
#     """The public version string, ``0.8.<build>``.
#
#     BUILD IS DERIVED, NEVER WRITTEN. It counts commits since the ``v<RELEASE>``
#     tag when that tag exists — so a release starts at .0 and climbs, matching
#     how every component's PATCH is already derived — and falls back to the
#     repository's total commit count before the tag is cut, which is monotonic
#     and needs no bookkeeping. A number a human edits is a number that goes
#     stale silently.
#     """
#     import subprocess
#     from pathlib import Path
#     root = Path(__file__).resolve().parents[2]      # repo root, above bin/
#
#     def _git(*args) -> str:
#         try:
#             out = subprocess.run(("git", "-C", str(root)) + args,
#                                  capture_output=True, text=True, timeout=10)
#             return out.stdout.strip() if out.returncode == 0 else ""
#         except Exception:
#             return ""
#
#     tag = f"v{RELEASE_VERSION}"
#     if _git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}"):
#         build = _git("rev-list", "--count", f"{tag}..HEAD")
#     else:
#         build = _git("rev-list", "--count", "HEAD")
#     return f"{RELEASE_VERSION}.{build or '0'}"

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
    Mutates: nothing here; compute_provenance may read files and git state.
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
