# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/compiler_version.py — the compiler's own component version
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""The compiler's own component version — the one place it is read.

The compiler is a component like the kernel and every module, versioned
``MAJOR.MINOR.PATCH+BUILD`` (SemVer 2.0 with build metadata). Its version lives in
``bin/compiler.version``, a one-line file OUTSIDE the compiler-sync promote payload: a
commit-time BUILD bump to it is never overwritten by the next promote, and epm — which
is Envzn and cannot import Python — reads the same file.
Both trees read that one file: ``bin/compiler/`` and the development copy's ``compiler/``
sit at the same depth under the repository root.

It lives in ``common/`` because ``ces`` (common) and ``compiler/version.py`` (the
compiler root) both need it, and ``common`` imports no stage.
"""

from __future__ import annotations

from pathlib import Path

VERSION_FILE = Path(__file__).resolve().parents[3] / "bin" / "compiler.version"


def read_compiler_version() -> str:
    """Does:    reads the compiler's version from ``bin/compiler.version``.
    When:    once, at import of this module, to set COMPILER_VERSION.
    Expects: nothing.
    Returns: the file's text with surrounding whitespace stripped; ``0.0.0`` — the
             scheme's starting version — when the file is empty.
    Mutates: nothing.
    Fails:   returns ``0.0.0`` when the file is absent or unreadable (a partial checkout).
    Errors:  never.
    """
    try:
        text = VERSION_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return "0.0.0"
    return text or "0.0.0"


COMPILER_VERSION = read_compiler_version()
