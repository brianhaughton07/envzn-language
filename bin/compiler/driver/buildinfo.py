# compiler/driver/buildinfo.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Build provenance — the industry way.

On a successful build the driver writes provenance into the *emitted output*
(``<outdir>/buildinfo.json`` + a generated ``<component>_buildinfo.hpp``) and
**never** back into a tracked source manifest.

The version is the component manifest's ``version``, EXACTLY as written —
``MAJOR.MINOR.PATCH+BUILD``, SemVer 2.0 with build metadata, every part written by
the commit that changed the component (Brian, 2026-11-13; the scheme is in
HANDOFF_component_versioning.md §1). A build computes no version of its own, so two
clones at one commit stamp the same version line. ``semver`` is that string parsed.

What a build DOES compute stays, as facts beside the version and never in it:
  * ``build``  — the per-build counter (``EV_BUILD_NUMBER`` → ``GITHUB_RUN_NUMBER`` →
                 a local persisted ``<outdir>/.buildno``) and its hex spelling.
  * ``git``    — describe, commit, branch, tag, dirty, and ``commitsSinceTag``.
  * ``subgroups`` — each subgroup's and file's commit activity since the tag
                 (``patch`` = commits that touched it, ``lastCommit``). Activity data;
                 a subgroup has no version.

Until 2026-11-13 the version line was computed here instead — the manifest's
MAJOR.MINOR, a git-counted PATCH and a zero-padded hex counter (``8.1.4+000264``)
— so it disagreed with the manifest, and with itself across machines.

Everything here is best-effort: a non-git / detached / CI environment degrades
to a ``"local"`` / ``0`` provenance and never raises.
"""

from __future__ import annotations

import fnmatch
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from compiler.common.ast_nodes import ModuleManifest

# Width of the build counter's hex spelling (`build.hex`). It was appended to every
# version line until 2026-11-13; the counter is now a fact beside the version.
COUNTER_HEX_WIDTH = 6


# ── git plumbing (best-effort; None on any failure) ─────────────────────────


def _git(args, cwd):
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, cwd=str(cwd))
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _last_version_tag(cwd):
    """Nearest reachable ``vMAJOR.MINOR`` tag, or None before any is created."""
    return _git(["describe", "--tags", "--abbrev=0", "--match", "v[0-9]*"], cwd)


def _comp_rel_prefix(folder):
    """``folder`` relative to the repo root, e.g. ``kernel`` or
    ``Networking`` — the prefix to strip from git-log paths. ``""`` if unknown."""
    root = _git(["rev-parse", "--show-toplevel"], folder)
    if not root:
        return ""
    try:
        rel = os.path.relpath(Path(folder).resolve(), root)
        return "" if rel == "." else rel.replace(os.sep, "/")
    except Exception:
        return ""


def _walk_commits(folder, source_globs):
    """One batched ``git log`` over the range, restricted to ``folder`` and to
    the component's *source* files (``source_globs``, so generated headers,
    ``.deferred`` snapshots, manifests, etc. never pollute the counts).

    Returns ``(tag, [(short_sha, [component-relative source paths]), ...])``
    newest-first. Range is ``<tag>..HEAD`` when a ``v*`` tag exists, else HEAD.
    """
    tag = _last_version_tag(folder)
    rng = [f"{tag}..HEAD"] if tag else []
    # pathspec "." is relative to cwd (=folder), limiting the log to this
    # subtree; --name-only still prints repo-root-relative paths, so we strip
    # the component prefix below.
    out = _git(["log", *rng, "--no-merges", "--name-only", "--format=__C__%h", "--", "."], folder)
    if out is None:
        return tag, []
    prefix = _comp_rel_prefix(folder)
    pre_slash = prefix + "/" if prefix else ""
    commits, cur = [], None
    for line in out.splitlines():
        if line.startswith("__C__"):
            cur = (line[5:], [])
            commits.append(cur)
        elif line.strip() and cur is not None:
            p = line.strip()
            if pre_slash and not p.startswith(pre_slash):
                continue
            rel = p[len(pre_slash) :] if pre_slash else p
            name = rel.rsplit("/", 1)[-1]
            if any(fnmatch.fnmatch(name, sg) for sg in source_globs):
                cur[1].append(rel)
    # drop commits that touched no source file (e.g. only generated .hpp)
    return tag, [(s, fs) for (s, fs) in commits if fs]


# ── counter ─────────────────────────────────────────────────────────────────


def _resolve_counter(out_dir):
    """(counter, source). Env wins; else a local persisted ``<outdir>/.buildno``."""
    for var in ("EV_BUILD_NUMBER", "GITHUB_RUN_NUMBER"):
        v = os.environ.get(var)
        if v and v.strip().isdigit():
            return int(v.strip()), var
    if out_dir is not None:
        p = Path(out_dir) / ".buildno"
        n = 0
        try:
            n = int(p.read_text().strip())
        except Exception:
            n = 0
        n += 1
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"{n}\n")
        except Exception:
            pass
        return n, "local"
    return 0, "local"


# ── helpers ───────────────────────────────────────────────────────────────


def parse_semver(version):
    """``{major, minor, patch}`` of a SemVer string, plus ``prerelease`` (after ``-``)
    and ``build`` (after ``+``) when present. A part that is not a number reads as 0:
    provenance is best-effort and never refuses a build."""
    core, _, build = (version or "").lstrip("vV").partition("+")
    core, _, prerelease = core.partition("-")
    parts = core.split(".")

    def _int(i):
        try:
            return int(parts[i])
        except (IndexError, ValueError):
            return 0

    out = {"major": _int(0), "minor": _int(1), "patch": _int(2)}
    if prerelease:
        out["prerelease"] = prerelease
    if build:
        out["build"] = build
    return out


# DEAD-CANDIDATE 2026-11-13 — the computed version line (manifest MAJOR.MINOR, a
# git-counted PATCH, a zero-padded hex counter). The version is now the manifest's,
# exactly as written. Remove after a clean full-suite run.
# def _parse_major_minor(version):
#     parts = (version or "").lstrip("vV").split(".")
#     def _int(i):
#         try:
#             return int(parts[i])
#         except Exception:
#             return 0
#     return _int(0), _int(1)


def _matches(path, patterns):
    name = path.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(path, pat) or fnmatch.fnmatch(name, pat) for pat in patterns)


# DEAD-CANDIDATE 2026-11-13 — assembled the computed version line; see parse_semver.
# def _ver(major, minor, patch, counter):
#     return f"{major}.{minor}.{patch}+{counter:0{COUNTER_HEX_WIDTH}x}"


# ── the engine ──────────────────────────────────────────────────────────────

# Per-process cache: a component's provenance is computed ONCE per build and
# reused. The kernel computes it during emit (to generate the header) and again
# at the post-link hook (to write buildinfo.json) — the cache keeps both the
# counter and the git walk identical and increments `.buildno` exactly once.
_PROVENANCE_CACHE: dict[tuple[str, str], dict] = {}


def compute_provenance(
    component, folder, groups, manifest_version, *, out_dir=None, source_globs=("*.ev",)
):
    """Assemble the full provenance dict for one component build.

    ``groups`` maps a subgroup name to a list of fnmatch patterns (matched
    against each changed file's component-relative path *and* basename).
    ``source_globs`` limits accounting to the component's source files
    (``*.ev`` for the kernel/modules, ``*.py`` for the compiler).

    Cached per (component, folder) within the process so the counter is
    resolved (and `.buildno` incremented) exactly once per build.
    """
    folder = Path(folder)
    key = (component, str(folder.resolve()))
    if key in _PROVENANCE_CACHE:
        return _PROVENANCE_CACHE[key]
    tag, commits = _walk_commits(folder, source_globs)
    counter, counter_src = _resolve_counter(out_dir)
    counter_hex = f"{counter:0{COUNTER_HEX_WIDTH}x}"

    # whole-component PATCH = commits in range touching the folder
    whole_patch = len(commits)

    # per-file and per-subgroup PATCH from the single walk
    file_count, file_last = {}, {}
    group_count = {g: 0 for g in groups}
    group_last, group_files = {}, {g: set() for g in groups}
    for sha, files in commits:
        touched_groups = set()
        for p in files:
            file_count[p] = file_count.get(p, 0) + 1
            file_last.setdefault(p, sha)
            for g, pats in groups.items():
                if _matches(p, pats):
                    touched_groups.add(g)
                    group_files[g].add(p)
        for g in touched_groups:
            group_count[g] += 1
            group_last.setdefault(g, sha)

    subgroups = {}
    for g in groups:
        patch = group_count[g]
        files = {
            p: {"patch": file_count[p], "lastCommit": file_last[p]} for p in sorted(group_files[g])
        }
        subgroups[g] = {
            "patch": patch,
            "lastCommit": group_last.get(g),
            "files": files,
        }

    dirty = bool(_git(["status", "--porcelain"], folder))
    describe = (
        _git(["describe", "--tags", "--always", "--dirty", "--match", "v[0-9]*"], folder)
        or _git(["describe", "--always", "--dirty"], folder)
        or "unknown"
    )
    commit = _git(["rev-parse", "HEAD"], folder) or ""
    short = _git(["rev-parse", "--short", "HEAD"], folder) or ""
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], folder) or ""
    built_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

    result = {
        "component": component,
        "version": manifest_version,
        "semver": parse_semver(manifest_version),
        "build": {"counter": counter, "hex": counter_hex, "source": counter_src},
        "git": {
            "describe": describe,
            "commit": commit,
            "shortCommit": short,
            "branch": branch,
            "tag": tag,
            "commitsSinceTag": whole_patch,
            "dirty": dirty,
        },
        "builtAt": built_at,
        "languageVersion": "2.0",
        "subgroups": subgroups,
    }
    _PROVENANCE_CACHE[key] = result
    return result


# ── writers (emitted output only — never source) ────────────────────────────


def write_buildinfo_json(out_dir, data):
    try:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "buildinfo.json").write_text(json.dumps(data, indent=2) + "\n")
        return True
    except Exception:
        return False


def write_buildinfo_header(out_dir, component, data, *, file_stem=None, accessors=False):
    """Write build provenance as a DECLARATION header plus a DEFINITION ``.c``
    (``<stem>.hpp`` and ``<stem>.c``; the stem defaults to ``<component>_buildinfo``).
    The text comes from cxx_emit/buildinfo_header.render_buildinfo_header_pair,
    which explains why it is a pair.

    Returns the path of the generated ``.c`` when ``accessors`` is set (the caller
    appends it to the compile list), else True; False on any failure, since
    provenance is best-effort and never fails a build."""
    from compiler.cxx_emit.buildinfo_header import render_buildinfo_header_pair

    try:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = file_stem or f"{component}_buildinfo"
        header_text, source_text = render_buildinfo_header_pair(
            component, data, accessors=accessors
        )
        (out_dir / f"{stem}.hpp").write_text(header_text)
        c_path = out_dir / f"{stem}.c"
        c_path.write_text(source_text)
        return c_path if accessors else True
    except Exception:
        return False


# ── Writing a build's provenance (moved out of module_driver.py, Phase 3 of 11) ──


def _write_kernel_buildinfo(out_dir: Path, kernel_root: Path) -> None:
    """Write `EV_buildinfo_data.hpp` — the kernel's build-provenance constants and
    their `extern "C"` accessors, which BuildInfo.ev's FOREIGN BIND reaches.
    ENVZN.hpp #includes it before `namespace ENVZN`. The content changes every
    build (counter, timestamp); tests/golden_normalize.py blanks it so
    run_golden stays byte-identical. Best-effort: never raises.

    This is provenance, not emission, which is why the driver writes it after
    the kernel's emitted units rather than the emitter writing it among them.

    `kernel_root` is the module ROOT and `out_dir` is where artifacts land; for
    a flat kernel they are the same directory. The split matters twice: the
    manifest lives at the root, and `compute_provenance`'s git walk is scoped to
    `folder=` — pointing it at `build/` would silently report a component with
    zero sources. `folder=` must ALSO stay identical to what
    `_write_module_buildinfo` passes for component "ENVZN", because the
    provenance cache is keyed on `(component, folder)` and a divergence
    double-increments the build counter."""
    try:
        manifest_version: str = "1.0.0"
        source_groups: dict[str, list[str]] = {}
        manifest_path = kernel_root / "ENVZN.json"
        # Without a manifest the kernel still gets provenance, at the default version.
        if manifest_path.is_file():
            manifest_data = json.loads(manifest_path.read_text())
            manifest_version = manifest_data.get("version", "1.0.0")
            source_groups = manifest_data.get("groups", {}) or {}
        provenance = compute_provenance(
            component="ENVZN",
            folder=kernel_root,
            groups=source_groups,
            manifest_version=manifest_version,
            out_dir=out_dir,
            source_globs=("*.ev",),
        )
        write_buildinfo_header(
            out_dir, "ENVZN", provenance, file_stem="EV_buildinfo_data", accessors=True
        )
    # Provenance must never fail a kernel build: a missing git, an unreadable
    # manifest or a full disk leaves the previous header in place.
    except Exception:
        pass


def _write_module_buildinfo(out_dir: Path, folder: Path, manifest: ModuleManifest) -> None:
    """Write `<out_dir>/buildinfo.json` after a successful build — build
    provenance (git describe + counter) to the *output* side, never back into
    the tracked source manifest (the lesson of the retired GIT/BUILD stamp-back).
    `buildinfo.json` + the local `.buildno` counter are gitignored, so this is
    safe even for flat modules whose out_dir is the tracked source folder.
    Best-effort: a non-git environment degrades gracefully and never raises."""
    try:
        from compiler.common import ces

        data = compute_provenance(
            component=manifest.name,
            folder=folder,
            groups=getattr(manifest, "groups", {}) or {},
            manifest_version=manifest.version,
            out_dir=out_dir,
            source_globs=("*.ev",),
        )
        data["compiler"] = ces.Compiler.VERSION
        write_buildinfo_json(out_dir, data)
    except Exception:
        pass
