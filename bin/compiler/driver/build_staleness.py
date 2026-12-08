# compiler/driver/build_staleness.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Incremental rebuild — decide whether a module's artifacts are already current.

Nothing in the toolchain was incremental before this: every `evc <module>` invocation
recompiled wholesale. That is tolerable for one module and wrong for a workspace, where
`epm build envzn` after touching one file rebuilt six.

The rule is the classic one — *a target is stale if any input is newer than it* — but
"input" and "target" both have non-obvious members here, and getting either set wrong
produces a build that silently does nothing. The five cases below are the ones that
bite; they are settled, not guesses.

1.  **A library has TWO targets.** `<out_dir>/lib<name>.dylib` *and* the `--install`
    copy staged into the libs dir, which is what dependents actually read. Checking only
    the local one regresses the case incrementality exists to serve: delete `lib/` on a
    clean machine and every module reports up-to-date, because its own `build/` is
    intact, so nothing restages. Here the staged files are TARGETS, so a missing one
    forces a rebuild that restages as a side effect.

2.  **`.ev` is not the whole input set.** The manifest carries `dependencies`,
    `buildFlags` and `target`; the manifest's `entrypoint` key (or, without one,
    `entrypoint.json`) selects the entry class. A change to
    either must rebuild, and neither is a `.ev`.

3.  **mtime cannot see a DELETION.** Remove a `.ev` and nothing remaining is newer than
    the target, so the module looks current while its emitted C++ still reflects the
    removed class. The containing DIRECTORY's mtime is bumped on unlink, so the
    directories are inputs too.

4.  **This is only correct because the build walks in TOPOLOGICAL order.** C changes → B
    rebuilds → B's artifacts get a new mtime → A sees a newer dependency artifact → A
    rebuilds. Checking DIRECT dependencies is therefore sufficient, but only in
    post-order (epm's `Resolver.visit` appends after recursion). An "optimisation" of
    that order would break staleness invisibly — there is no gate that would notice.

5.  **Cached deps arrive with OLD mtimes.** `tar -xzf` restores the archive's
    timestamps, so a remote dependency's sources are dated when the release was cut,
    not when it was fetched. Benign *because tags are immutable* — same tag, same
    source, and a new tag extracts to a new directory — but the correctness there rests
    on tag immutability rather than on mtime. Recorded so it is not rediscovered as a
    bug.

The comparison is deliberately COARSE: any input newer than the OLDEST target rebuilds
the whole module. Envzn emits one translation unit per module, so there is no finer
grain available, and a conservative answer here costs a rebuild while an optimistic one
costs a wrong binary.
"""

from __future__ import annotations

from pathlib import Path


def _mtime(p: Path) -> float:
    """Does:    reads a path's modification time.
    When:    _newest, for every input, and is_current, for every target and the stamp.
    Expects: p: any path.
    Returns: the mtime in seconds.
    Mutates: nothing.
    Fails:   returns -1.0 when the path does not exist or cannot be read.
    Errors:  never.

    Missing INPUTS are ignored (-1 never wins a max); a missing TARGET is handled by
    the caller, which treats it as an outright rebuild rather than a timestamp.
    """
    try:
        return p.stat().st_mtime
    except OSError:
        return -1.0


def _newest(paths, *, _skip_missing: bool = True) -> tuple[float, Path | None]:
    """Does:    finds the newest mtime across `paths`, with the path that carried it.
    When:    compiler_sources, over the compiler package, and is_current, over the inputs.
    Expects: paths: an iterable of paths, missing ones allowed. _skip_missing: unused;
             a missing path is always skipped, since its -1.0 never wins.
    Returns: (newest mtime, its path); (-1.0, None) when `paths` is empty or every path
             is missing.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an OSError from iterating `paths` (a glob) propagates.
    """
    best = -1.0
    who: Path | None = None
    for p in paths:
        t = _mtime(p)
        if t > best:
            best, who = t, p
    return best, who


def module_targets(
    out_dir: Path, name: str, target_kind: str, shared_lib_name: str, libs_dir: Path | None
) -> list[Path]:
    """Does:    lists every artifact a successful build of this module must leave behind.
    When:    driver/module_build.compile_module, before deciding whether the module is current; also
             tests/test_build_staleness.py.
    Expects: out_dir: the module's output directory. name: the module's name.
             target_kind: the manifest `target`. shared_lib_name: the platform's library
             file name. libs_dir: the libs directory when --install is on, else None.
    Returns: the library (for "shared_library") or the executable `name` (any other
             kind), then `<name>.headers` and `<name>.evir` in out_dir; with libs_dir,
             also the staged `.headers`, `.hpp`, `.evir` and, for a library, the library.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `libs_dir` is None when --install is off, in which case the staged copies are not
    this build's responsibility and must not be demanded (case 1 applies only when the
    module is actually being installed).
    """
    targets: list[Path] = []
    if target_kind == "shared_library":
        targets.append(out_dir / shared_lib_name)
    else:
        targets.append(out_dir / name)
    # The Envzn-level public surface and the C++ template prelude are emitted for both
    # kinds and are read by dependents; a missing one is as fatal as a missing binary.
    targets.append(out_dir / f"{name}.headers")
    # The `.evir` sidecar is a TARGET, not an optional extra. It is emitted for
    # every module on every build — the writer is unconditional, the reader is
    # env-gated — and it is the module's BODY face, the half a consumer needs
    # that `.headers` (the interface face) does not carry. A build that left it
    # behind produced an incomplete module, so its absence has to force a
    # rebuild the same way a missing library does.
    #
    # It was omitted here while being staged by `--install` and listed in the
    # plan's `stage` set, so deleting it left every layer content: evc called
    # the module current, epm skipped a source it could not see, and the gap
    # persisted until something downstream tried to read it.
    targets.append(out_dir / f"{name}.evir")
    if libs_dir is not None:
        targets.append(libs_dir / f"{name}.headers")
        targets.append(libs_dir / f"{name}.hpp")
        targets.append(libs_dir / f"{name}.evir")
        if target_kind == "shared_library":
            targets.append(libs_dir / shared_lib_name)
    return targets


def module_inputs(folder: Path, ev_files, manifest_paths) -> list[Path]:
    """Does:    lists every file whose change must trigger a rebuild.
    When:    driver/module_build.compile_module, before deciding whether the module is current; also
             tests/test_build_staleness.py.
    Expects: folder: the module folder (unused, see below). ev_files: the module's `.ev`
             files. manifest_paths: its manifest and entrypoint files.
    Returns: the `.ev` files followed by the manifest paths, as one list.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Deliberately NOT the module directory. Directory mtime was the first answer to
    case 3 (a deletion leaves no newer file) and it is wrong for a FLAT module, where
    `out_dir == folder`: the build writes its own artifacts into the directory it is
    watching, so the folder is forever newer than the targets beside it and the module
    never goes current. That is not a tuning problem — smokes, negatives and the probe
    trees are all flat, so it disabled incrementality exactly where a harness would
    benefit most.

    Deletions are handled by the source-set sidecar instead (see `sources_changed`),
    which is exact for both layouts and immune to the directory being an output.
    """
    return list(ev_files) + list(manifest_paths)


def stamp_path(out_dir: Path, name: str) -> Path:
    """Does:    names the file of the build-completion stamp for `name`.
    When:    write_stamp, and driver/module_build.compile_module, handing is_current its stamp.
    Expects: out_dir: the module's output directory. name: the module's name.
    Returns: `<out_dir>/<name>.buildstamp`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return out_dir / f"{name}.buildstamp"


def write_stamp(out_dir: Path, name: str) -> None:
    """Does:    records that a build of `name` FINISHED, now, as an empty stamp file.
    When:    driver/module_build.compile_module, after a successful build.
    Expects: out_dir: the module's output directory. name: the module's name.
    Returns: nothing.
    Mutates: writes `<out_dir>/<name>.buildstamp`, empty, so its mtime is now.
    Fails:   does nothing when the stamp cannot be written: that costs incrementality,
             never correctness, since is_current then compares artifacts.
    Errors:  never.

    Exists because the emitted artifacts cannot answer that question. They are
    written through `write_if_changed`, which deliberately does not touch a file
    whose content is unchanged — that is what makes the tree diffable and makes
    `make install` twice a no-op. But it also means their mtimes stop advancing,
    and `is_current` was reading the oldest of them as "when this was built".

    The two are individually correct and jointly wrong: after any compiler edit
    that leaves output identical, the compiler is forever newer than an artifact
    whose mtime is pinned in the past, so the module is stale on every build and
    never converges. Correct output, no incrementality, and silent — the build
    is right, it is just doing all the work again, every time.

    A stamp separates the two facts a timestamp was being asked to carry at once:
    the ARTIFACTS answer "does the output exist", and the STAMP answers "when did
    a build last finish". The Makefile already reached this shape with
    `.emit.stamp`, for the same reason."""
    try:
        stamp_path(out_dir, name).write_text("")
    except OSError:
        # A stamp that cannot be written costs incrementality, never
        # correctness: without it `is_current` falls back to comparing
        # artifacts, which is what it did before this existed.
        pass


def sidecar_path(out_dir: Path, name: str) -> Path:
    """Does:    names the file holding the recorded source set for `name`.
    When:    write_sources and sources_changed.
    Expects: out_dir: the module's output directory. name: the module's name.
    Returns: `<out_dir>/<name>.sources`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return out_dir / f"{name}.sources"


def write_sources(out_dir: Path, name: str, ev_files) -> None:
    """Does:    records the source set this build consumed, one resolved path per line,
             sorted.
    When:    driver/module_build.compile_module, after a successful build;
             also tests/test_build_staleness.py.
    Expects: out_dir: the module's output directory. name: the module's name. ev_files:
             the `.ev` files the build read.
    Returns: nothing.
    Mutates: writes `<out_dir>/<name>.sources`.
    Fails:   does nothing when the file cannot be written: the next build reads nothing,
             finds a mismatch, and rebuilds.
    Errors:  never.

    Written AFTER a successful build, beside the artifacts, so a failed build leaves
    the previous record intact and the next run still sees itself as stale.
    """
    try:
        text = "".join(f"{Path(f).resolve()}\n" for f in sorted(ev_files))
        sidecar_path(out_dir, name).write_text(text)
    except OSError:
        # A sidecar we cannot write costs incrementality, never correctness: the
        # next build reads nothing, finds a mismatch, and rebuilds.
        pass


def sources_changed(out_dir: Path, name: str, ev_files) -> str:
    """Does:    compares the current source set with the one the last successful build
             recorded.
    When:    driver/module_build.compile_module, deciding whether the module is current; also
             tests/test_build_staleness.py.
    Expects: out_dir: the module's output directory. name: the module's name. ev_files:
             the module's current `.ev` files.
    Returns: "" when the sets match; otherwise a reason naming a removed file (checked
             first) or an added one, the first in sorted order.
    Mutates: nothing.
    Fails:   returns "no recorded source set (...)" when the record cannot be read.
    Errors:  never.

    This is case 3 done
    exactly: an ADDED file would also be caught by its own mtime, but a REMOVED one
    leaves no trace in any timestamp — the emitted C++ still reflects a class whose
    source is gone.
    """
    p = sidecar_path(out_dir, name)
    try:
        recorded = {ln for ln in p.read_text().splitlines() if ln}
    except OSError:
        return f"no recorded source set ({p.name})"
    current = {str(Path(f).resolve()) for f in ev_files}
    gone = recorded - current
    if gone:
        return f"source removed: {sorted(gone)[0]}"
    added = current - recorded
    if added:
        return f"source added: {sorted(added)[0]}"
    return ""


def dependency_artifacts(dep_dirs) -> list[Path]:
    """Does:    lists the artifacts of each DIRECT dependency, as staleness inputs.
    When:    driver/module_build.compile_module, building the input list;
             also tests/test_build_staleness.py.
    Expects: dep_dirs: an iterable of (name, artifact_dir), described below.
    Returns: per dependency, `<name>.headers`, `<name>.hpp`, `<name>.evir`,
             `lib<name>.dylib` and `lib<name>.so`, whether or not each exists (a missing
             input never wins the newest-mtime comparison).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The kernel is not listed here; kernel_artifacts names it.

    `dep_dirs` is an iterable of (name, artifact_dir) — for a path dependency the dir is
    the dep's own `build/` (or its root, flat-layout); for a libs-dir dependency every
    name resolves to the same staged directory.

    Case 4: direct dependencies suffice, because a transitive change propagates as a
    fresh mtime on the intermediate's artifacts — provided the caller builds in
    topological order.
    """
    out: list[Path] = []
    for name, d in dep_dirs:
        d = Path(d)
        out.append(d / f"{name}.headers")
        out.append(d / f"{name}.hpp")
        out.append(d / f"{name}.evir")
        for pattern in (f"lib{name}.dylib", f"lib{name}.so"):
            out.append(d / pattern)
    return out


def kernel_artifacts(
    kernel_dir: Path, *, artifact_dir: Path | None = None, prelude_dir: Path | None = None
) -> list[Path]:
    """Does:    lists the kernel's artifacts — a dependency of EVERY module, named explicitly.
    When:    driver/module_build.compile_module, building the input list;
             also tests/test_build_staleness.py.
    Expects: kernel_dir: the kernel directory. artifact_dir, prelude_dir: the split
             kernel's `build/` and `native/`, each defaulting to kernel_dir.
    Returns: `ENVZN.headers`, `ENVZN.hpp` (from prelude_dir), `libENVZN.dylib`,
             `libENVZN.so`, then every `EV_*.hpp` in artifact_dir, sorted.
    Mutates: nothing.
    Fails:   never quietly; see the caller contract below.
    Errors:  OSError when the artifact directory cannot be read, deliberately let out.

    The per-class `EV_*.hpp` headers are included: they are emitted from the kernel's
    `.ev` sources, so a kernel change that alters one must rebuild every consumer whose
    emitted C++ includes it.

    `artifact_dir`/`prelude_dir` split the emitted artifacts from the hand-written
    prelude for a SPLIT kernel (`build/` and `native/`); both default to `kernel_dir`,
    which is the flat shape. This module stays dependency-free by taking the resolved
    directories rather than importing `KernelPaths`.

    CALLER CONTRACT: an EMPTY `EV_*.hpp` set means "no kernel is built here", NOT
    "this input contributes nothing". `_mtime` returns -1.0 for a missing path, so a
    silently-empty result would make every consumer report up-to-date against a kernel
    that does not exist. The caller must treat that as STALE.
    """
    artifact_dir = artifact_dir or kernel_dir
    prelude_dir = prelude_dir or kernel_dir
    arts = [
        artifact_dir / "ENVZN.headers",
        prelude_dir / "ENVZN.hpp",
        artifact_dir / "libENVZN.dylib",
        artifact_dir / "libENVZN.so",
    ]
    # An unreadable kernel directory is a real fault, not "no headers" — let the
    # OSError out rather than degrading into a silent up-to-date verdict.
    arts.extend(sorted(artifact_dir.glob("EV_*.hpp")))
    return arts


def compiler_sources(compiler_pkg_dir: Path) -> list[Path]:
    """Does:    finds the compiler's newest `.py` file — an input to EVERY module it builds.
    When:    driver/module_build.compile_module, building the input list, with the compiler package
             directory; also tests/test_build_staleness.py.
    Expects: compiler_pkg_dir: the compiler package directory.
    Returns: a one-element list holding the newest `.py` file under it, recursively.
    Mutates: nothing.
    Fails:   returns [] when there is no `.py` file or the walk raises OSError.
    Errors:  never.

    A compiler change can alter emitted C++, so a module built by the old compiler is
    stale even though none of its own sources moved. Treating the package as an input
    makes that automatic, and it covers the case that motivated the rule: a REMOTE
    dependency is built in place inside the package cache, so its `build/` artifacts
    were emitted by whichever compiler was current then. On the next build the cached
    dep sees the newer `.py` and re-emits, rather than silently linking C++ that
    disagrees with the consumer's.

    Returning the single newest file (rather than all ~200) keeps the input list small;
    the reason string then names the compiler file that forced the rebuild, which is the
    honest answer to "why is everything rebuilding?".
    """
    try:
        _newest_t, newest_p = _newest(compiler_pkg_dir.rglob("*.py"))
    except OSError:
        return []
    return [newest_p] if newest_p is not None else []


def schema_changed(targets) -> str:
    """Does:    checks every existing `.evir` among `targets` against this compiler's EvIR
             schema hash.
    When:    driver/module_build.compile_module, beside the timestamp check; a reason here
             overrides a current verdict.
    Expects: targets: the module's target paths.
    Returns: "" when every existing `.evir` matches; otherwise a reason naming the first
             that was written under another schema or is in a retired format.
    Mutates: nothing.
    Fails:   returns a reason, not an exception, for an unreadable header (EvirFormatError).
             A missing `.evir` is skipped.
    Errors:  none of its own; any other error from reading a header propagates.

    No timestamp can see this. A sidecar from another compiler — the PROD tree after
    a DEV build, or the reverse — can be NEWER than every input and still be in a
    format this compiler refuses (E9042 at the first consumer). The format's identity
    is its schema hash (`serialize.schema_hash`), and every head seal
    carries it, so the content answers what the clock cannot: a sidecar under another
    hash is stale, and the module is rebuilt instead of handing its consumers a file
    they cannot read."""
    from compiler.evir import serialize as _ser

    want = None
    for t in targets:
        t = Path(t)
        if t.suffix != ".evir" or not t.is_file():
            continue
        if want is None:
            want = _ser.schema_hash()
        try:
            got = _ser.read_header(t).schema_hash
        except _ser.EvirFormatError:
            return f"{t} is in a retired .evir format"
        if got != want:
            return f"{t} was written under EvIR schema {got}; this compiler writes {want}"
    return ""


def is_current(targets, inputs, stamp: Path | None = None) -> tuple[bool, str]:
    """Does:    decides whether a module's artifacts are current.
    When:    driver/module_build.compile_module, before it rebuilds;
             also tests/test_build_staleness.py.
    Expects: targets: the artifacts the build must leave. inputs: every file whose change
             forces a rebuild. stamp: the build-completion stamp, or None.
    Returns: (True, "") when every target exists and no input is newer than the build;
             otherwise (False, a reason naming the file that forced the rebuild): no
             targets declared, a missing target, a missing stamp, or a newer input.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    TWO QUESTIONS, two sources. Every target must EXIST — a deleted library is
    stale however recently anything was built. But "when was this built" is read from
    the completion `stamp`, not from the artifacts: they go through `write_if_changed`
    and stop advancing when their content is unchanged, so using them as the clock made
    a module permanently stale after any compiler edit that left output identical. See
    `write_stamp`.

    Without a stamp — an older tree, or a build that could not write one — this
    falls back to the oldest artifact, which is the behaviour that predates it:
    correct, just pessimistic.

    On a stale verdict the reason NAMES the file that forced the rebuild. That string is
    the whole debugging story for "why did this rebuild again?", and without it an
    incremental build is a black box that is impossible to trust.
    """
    targets = list(targets)
    if not targets:
        return False, "no target artifacts declared"
    oldest = None
    oldest_path: Path | None = None
    for t in targets:
        t_mtime = _mtime(t)
        if t_mtime < 0:
            return False, f"missing target {t}"
        if oldest is None or t_mtime < oldest:
            oldest, oldest_path = t_mtime, t
    built_at, built_from = oldest, oldest_path
    if stamp is not None:
        stamp_mtime = _mtime(stamp)
        if stamp_mtime < 0:
            return False, f"no build stamp at {stamp}"
        built_at, built_from = stamp_mtime, stamp
    newest_in, who = _newest(inputs)
    if who is not None and built_at is not None and newest_in > built_at:
        return False, f"{who} is newer than {built_from}"
    return True, ""
