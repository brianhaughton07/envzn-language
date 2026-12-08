# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/fs_util.py — write a file only when its bytes differ
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""`write_if_changed` — write a file only when its bytes differ."""

from __future__ import annotations


def write_if_changed(path, contents: str) -> bool:
    """Does:    writes `contents` to `path` only when the file's text differs.
    When:    cxx_emit/driver.write_artifact_unit, for every emitted unit not marked to
             be rewritten on every build.
    Expects: path: a file path, str or Path; its directory must exist. contents: the
             text to write.
    Returns: True when the file was written; False when it already held `contents`.
    Mutates: the file at `path`, only when written.
    Fails:   an existing file that cannot be read (bad encoding, permissions) is
             overwritten rather than skipped.
    Errors:  none of its own; an error from the write propagates.

    An emitted file rewritten with IDENTICAL bytes still gets a new mtime, and
    `build_staleness.kernel_artifacts()` globs `EV_*.hpp` as an input to EVERY
    module in the repo — so an unconditional write would mark the whole
    workspace stale on every kernel emit.
    """
    from pathlib import Path

    target_path = Path(path)
    try:
        # Identical bytes already on disk: leave the file (and its mtime) alone.
        if target_path.exists() and target_path.read_text() == contents:
            return False
    except Exception:
        # An unreadable existing file (bad encoding, permissions) is no reason
        # to skip the write; fall through and overwrite it.
        pass
    target_path.write_text(contents)
    return True
