# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/ir_fingerprint.py — `ir_fp`, the narrow stamping fingerprint.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.evir.ir_fingerprint
#
# WHAT PROBLEM THIS SOLVES. A `.evir` carries a stamp naming the compiler that
# wrote it; a reader seeing a different stamp refuses and asks for a rebuild.
# `compiler_fingerprint()` hashes the WHOLE compiler source, so rewording a
# diagnostic invalidates every sidecar in existence. Measured since 2026-05-01:
# 1,154 commits touch `bin/compiler` and would invalidate everything, while only
# 227 touch a file that can change what an `.evir` CONTAINS.
#
# THE REASON IT MUST EXIST IS SAFETY, NOT CHURN. Of those 227 stamping commits,
# 173 touched NO schema module — so `schema_hash` stayed byte-identical while a
# stamping RULE moved. The walk TRUSTS these values as given: `ownership_flow`
# reads `is_move` because "build_ir already resolved move-vs-clone into the
# is_move flag"; `escape_flow` reads `stmt.is_move` and `stmt.self_root`. A
# sidecar written under a different rule and accepted as current hands the
# memory-safety walk a fact nobody vouched for.
#
# HOW THE SET IS DERIVED — AND WHY THE OBVIOUS ROUTES FAIL. The design suggested
# a directory- or import-graph-derived set. Both were measured and both MISS
# `analyze/move_analysis.py`, the very file whose six-commits-in-one-week
# motivated this field: it runs in the ANALYZE phase and its result reaches the
# IR through the `Program` object, never through an import, so no static import
# walk from `build_ir` can reach it however deep it goes.
#
# What works: a file is selected if it WRITES a field the walk later believes.
# Derived by AST scan, never curated — a hand-maintained list is the rot pattern
# `_NEVER_BLITTABLE_CONTAINERS` already cost this repo once.
#
# TWO CALIBRATION MISTAKES, BOTH PAID FOR, BOTH PINNED BY TESTS:
#   • a bare `kind` field-name match admits false positives —
#     `CfgEdge(kind='normal')` is a control-flow edge label, not a stamp;
#   • a bare-`Name` enum check misses EVERY real stamper, because the written
#     form is module-qualified (`kind=ir.CallKind.FOREIGN`).
# Wrong in opposite directions, and both silent.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

# The fields the verify walk reads and BELIEVES. `unchecked` is here because
# `loop_elision.py` writes it and `IrIndex` carries it — an elision decision is a
# changed IR attribute, and a wrong bounds proof is an out-of-bounds read.
TRUSTED_FIELDS = frozenset(
    {
        "is_move",
        "owns",
        "value_shape",
        "marks",
        "blit",
        "self_root",
        "ref_shape",
        "unchecked",
        "proven_write",
    }
)

# `kind` counts only as one of these — see the calibration note above.
# `CoerceKind` joined 2026-09-09: `coercion.py` decides whether an implicit scalar
# crossing happens and `coerce_pass.py` stamps the verdict as `IrCoerce.kind`. It was
# missed when the node landed, which is half of why the rule-module hole below went
# unnoticed — neither half of the derivation saw the new authority.
_STAMP_ENUMS = frozenset({"CallKind", "AssignKind", "CoerceKind"})

_CACHE: dict = {}


def _disk_cache_path(root: Path) -> Path:
    """Does:    names the file the derived stamping-file list is persisted in, OUTSIDE the repo.
    When:    _load_disk and _store_disk.
    Expects: root: the compiler package directory.
    Returns: `<tempdir>/envzn_ir_fp_<key>.json`, where the key is the first 16 hex digits of the
             SHA-256 of the resolved `root`.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an OSError resolving `root` propagates.

    ON DISK, not in memory, and this distinction is the whole feature. Every
    module build is a SEPARATE `evc` process, so a process-local cache is cold
    every single time: measured, the in-memory version cost 489 ms per build
    against the 11.6 ms `compiler_fp` it replaces — 42x WORSE, not cheaper. The
    2.9 ms figure that made it look cheap was measured in a warm process, which
    never occurs in a real build.

    Kept in the temp dir rather than the repo so it pollutes no tree and needs no
    .gitignore entry; it is derived data and losing it costs one re-derivation.
    """
    import hashlib
    import tempfile

    key = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"envzn_ir_fp_{key}.json"


def _load_disk(root: Path, sig: str):
    """Does:    reads the persisted stamping-file list, if it was derived for this exact tree.
    When:    stamping_files, on an in-memory cache miss.
    Expects: root: the resolved compiler package directory. sig: the current _change_signal.
    Returns: the cached file paths as a tuple of Path; None when the cache file is missing,
             unreadable or not JSON, or its `sig` differs (the tree moved).
    Mutates: nothing.
    Fails:   None on any of those misses, which makes the caller re-derive.
    Errors:  none of its own; a cache file holding JSON that is not an object would raise
             AttributeError.
    """
    import json

    try:
        blob = json.loads(_disk_cache_path(root).read_text())
    except (OSError, ValueError):
        return None
    if blob.get("sig") != sig:
        return None  # stale — the tree moved
    return tuple(Path(x) for x in blob.get("files", ()))


def _store_disk(root: Path, sig: str, files) -> None:
    """Does:    persists the derived stamping-file list with the signature it was derived under.
    When:    stamping_files, after a re-derivation.
    Expects: root: the resolved compiler package directory. sig: the _change_signal the list was
             derived under. files: the selected paths.
    Returns: nothing.
    Mutates: the cache file in the temp directory.
    Fails:   does nothing when the file cannot be written: a cache that cannot be written is not
             fatal.
    Errors:  never.
    """
    import json

    try:
        _disk_cache_path(root).write_text(
            json.dumps({"sig": sig, "files": [str(p) for p in files]})
        )
    except OSError:
        pass  # a cache that cannot be written is not fatal


def _is_stamp_kind(node) -> bool:
    """Does:    tests whether an AST expression names a member of a stamping enum.
    When:    _writes_trusted_field, for a `kind=` keyword or a `.kind =` assignment.
    Expects: node: an AST expression.
    Returns: True for `CallKind.X` and for `ir.CallKind.X` alike (any attribute chain that passes
             through CallKind, AssignKind or CoerceKind); False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    while isinstance(node, ast.Attribute):
        if node.attr in _STAMP_ENUMS:
            return True
        if isinstance(node.value, ast.Name) and node.value.id in _STAMP_ENUMS:
            return True
        node = node.value
    return False


def _writes_trusted_field(path: Path) -> bool:
    """Does:    decides whether a source file WRITES a field the verify walk believes.
    When:    stamping_files, over every `.py` under the package root, to pick the writers.
    Expects: path: a Python source file.
    Returns: True when a call passes a TRUSTED_FIELDS keyword or a `kind=` stamping-enum member, or
             an assignment targets such an attribute; False otherwise.
    Mutates: nothing.
    Fails:   False for a file that cannot be read or parsed.
    Errors:  never.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return False
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            for kw in n.keywords:
                if kw.arg in TRUSTED_FIELDS:
                    return True
                if kw.arg == "kind" and _is_stamp_kind(kw.value):
                    return True
        elif isinstance(n, ast.Assign):
            for tgt in n.targets:
                if isinstance(tgt, ast.Attribute):
                    if tgt.attr in TRUSTED_FIELDS:
                        return True
                    if tgt.attr == "kind" and _is_stamp_kind(n.value):
                        return True
    return False


def _imported_local_modules(path: Path, root: Path) -> set:
    """Does:    lists every module under `root` that `path` imports. AST only: no import is
             executed.
    When:    stamping_files, following the import closure of the writers.
    Expects: path: a Python source file under `root`. root: the compiler package directory.
    Returns: a set of resolved file paths; empty for a file that cannot be read or parsed.
    Mutates: nothing.
    Fails:   a name that does not land on a real file under `root` is dropped silently: this is a
             COVERAGE WIDENER, and a mis-resolution must never remove a file the writer test already
             selected.
    Errors:  never.

    Resolves the three spellings the compiler actually uses: `from compiler.x import`,
    the relative `from ...retention import` that a file under `evir/build_ir/` needs to
    reach the package root, and a plain `import compiler.x`.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return set()
    pkg_depth = len(path.relative_to(root).parts) - 1  # dirs between root and file
    out: set = set()

    def _add(dotted: str, level: int) -> None:
        """Does:    resolves one imported name to a file under `root` and records it.
        When:    _imported_local_modules, for each ImportFrom module, each name it imports, and each
                 plain Import.
        Expects: dotted: the dotted module name. level: the relative-import level, 0 for absolute.
        Returns: nothing.
        Mutates: the enclosing `out` set, adding the `.py` file or package `__init__.py` found.
        Fails:   does nothing when a relative import climbs above `root` or no file matches.
        Errors:  never.
        """
        if level:
            # `from ...retention import X` inside evir/build_ir/lower_expr.py:
            # level 1 == this file's own dir, so climb (level - 1) from there.
            up = level - 1
            if up > pkg_depth:
                return
            base = (
                root
                if up == pkg_depth
                else root.joinpath(*path.relative_to(root).parts[: pkg_depth - up])
            )
        else:
            parts = dotted.split(".")
            if parts and parts[0] == root.name:
                parts = parts[1:]
            base = root
            dotted = ".".join(parts)
        for cand in (
            base.joinpath(*dotted.split(".")).with_suffix(".py"),
            base.joinpath(*dotted.split(".")) / "__init__.py",
        ):
            if cand.is_file():
                out.add(cand.resolve())
                return

    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            _add(n.module or "", n.level or 0)
            # `from . import retention` — the name is on the alias, not the module.
            for a in n.names:
                _add(f"{n.module}.{a.name}" if n.module else a.name, n.level or 0)
        elif isinstance(n, ast.Import):
            for a in n.names:
                _add(a.name, 0)
    return out


def _change_signal(root: Path) -> str:
    """Does:    computes a CHEAP signal that any `.py` file under `root` changed: stat only, ~3.4
             ms.
    When:    stamping_files, to key both caches.
    Expects: root: the resolved compiler package directory.
    Returns: a SHA-256 hex digest over each file's path, mtime and size.
    Mutates: nothing.
    Fails:   a file that cannot be stat'ed is skipped.
    Errors:  never.

    NOT `ir_fp` itself: keying the cache on the fingerprint is circular, because
    the file list is what computes the fingerprint. This signal churns on every
    compiler edit, which is fine — it only decides whether to RE-DERIVE the list.
    It never invalidates anyone's `.evir`.
    """
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        try:
            st = p.stat()
        except OSError:
            continue
        h.update(f"{p}:{st.st_mtime_ns}:{st.st_size}".encode())
    return h.hexdigest()


# Modules the import closure cannot reach because they feed the writers as DATA:
# `{consumer: (producer, ...)}`, paths relative to the package. The kernel
# inventory's active copy, which the stampers read through
# `common/kernel_inventory.py`, is DERIVED from the parsed `ENVZN.headers`
# (`inventory_from_program`, 2026-11-17; a token scan, `parse/kernel_scan.py`,
# until then). No stamper imports the parser, so an edit to how it reads a
# declaration would change every `.evir` while `ir_fp` stayed put; the parser's
# own imports are followed from here. `tests/test_ir_fingerprint_rules.py` fails
# if a listed path stops existing, so this cannot rot silently.
_DATA_PRODUCERS: "dict[str, tuple[str, ...]]" = {
    "common/kernel_inventory.py": ("parse/parser/shell.py",),
    # build_ir's `instantiations` fact is the analyzer's template collection,
    # which the driver runs and hands to `_build_facts` as data (Phase 6 of 11);
    # until then facts_build imported the collector, so the closure found it.
    "evir/build_ir/facts_build.py": ("analyze/templates/collect.py",),
}


def stamping_files(root: Path) -> tuple:
    """Does:    derives the files that stamp the IR: the writers of a trusted field, their
             full import closure, and the `_DATA_PRODUCERS` they read as data.
    When:    ir_fingerprint. Also tests/test_ir_fp.py and tests/test_ir_fingerprint_rules.py.
    Expects: root: the compiler package directory, relative or absolute.
    Returns: a sorted tuple of resolved file paths.
    Mutates: the in-process `_CACHE` and the disk cache in the temp directory.
    Fails:   never.
    Errors:  none of its own; an OSError resolving `root` propagates.

    Deriving costs ~308 ms over the real compiler (AST across 211 files), which
    is far too much per module build — and every module is a separate `evc`
    process. So it is derived on a miss and reused otherwise, cached against
    `_change_signal`; the hit path is one stat sweep.
    """
    # RESOLVE ONCE, key everything on that. The disk cache keyed on
    # `root.resolve()` while the memory cache keyed on the path as given, so
    # `compiler-development/compiler` and its absolute spelling were two entries
    # for one tree — and the relative one paid a full 480 ms re-derivation on
    # every call while the absolute one hit in 9 ms.
    root = Path(root).resolve()
    sig = _change_signal(root)
    hit = _CACHE.get(root)
    if hit is not None and hit[0] == sig:
        return hit[1]
    files = _load_disk(root, sig)  # survives the process boundary
    if files is None:
        writers = tuple(p for p in sorted(root.rglob("*.py")) if _writes_trusted_field(p))
        # THE IMPORT CLOSURE of the writers — the rule modules, however deep.
        #
        # Selecting only writers has the same blind spot P0.4 found in
        # `schema_hash`: a module that DECIDES what gets stamped, without writing
        # the field itself, is invisible. All three root authorities were in that
        # position — `coercion.py` (via coerce_pass), `retention.py` (via
        # site_marks), `literal_types.py` (via lower_expr) — so editing a stamping
        # RULE left `ir_fp` byte-identical while every `.evir` changed.
        #
        # This took ONE hop from 2026-09-11 until Phase 6 of 11 of the compiler stage
        # restructure, on a measurement that a full closure "reaches most of the
        # package and would churn like `compiler_fp`". The restructure falsified both
        # halves. Re-measured on the restructured tree (2026-10-05): 19 writers, 66
        # files at one hop, 72 at two, a FIXED POINT of 73 at three — of 277. And the
        # one-hop cut had started to MISS rules: moving `resolve_overload` from
        # `analyzer_support.py` to `common/overload_resolution.py` put it two hops out
        # (the writers reach it through `analyze/support`'s re-export), so editing
        # overload resolution would have left `ir_fp` unchanged. A hop count is a
        # property of where code happens to sit, not of what decides a stamp; the
        # closure is not. (Brian, 2026-10-05: "as many hops as required.")
        #
        # DERIVED, never curated — with ONE stated exception, `_DATA_PRODUCERS`
        # below, for a rule that reaches the writers as DATA rather than as an import.
        #
        # An earlier narrowing was tried and REJECTED on evidence: "imported by a
        # writer AND mentions the stamping vocabulary" gave 40 files but selected
        # `coercion.py` while MISSING `retention.py` and `literal_types.py` — the
        # two rules whose vocabulary is their return type, not a field name.
        selected: set = set(writers)
        frontier = list(writers)
        while frontier:
            reached: list = []
            for module in frontier:
                for imported in _imported_local_modules(module, root):
                    if imported not in selected:
                        selected.add(imported)
                        reached.append(imported)
            # A selected module whose CONTENT is produced elsewhere brings its
            # producer — whose own imports the next round then follows.
            for consumer, producers in _DATA_PRODUCERS.items():
                if (root / consumer).resolve() in selected:
                    for producer in producers:
                        producer_path = (root / producer).resolve()
                        if producer_path.is_file() and producer_path not in selected:
                            selected.add(producer_path)
                            reached.append(producer_path)
            frontier = reached
        files = tuple(sorted(selected))
        _store_disk(root, sig, files)
    _CACHE[root] = (sig, files)
    return files


def ir_fingerprint(root: Path, length: int = 12) -> str:
    """Does:    hashes the CONTENTS of the stamping files. ~3.3 ms once the list is cached.
    When:    serialize.ir_fingerprint_cached, once per process, for the `ir=` token of a seal. Also
             tests/test_ir_fp.py and tests/test_ir_fingerprint_rules.py.
    Expects: root: the compiler package directory. length: how many hex digits to keep.
    Returns: the first `length` hex digits of a SHA-256 over a version tag, then each file's name
             and bytes.
    Mutates: what stamping_files mutates: its two caches.
    Fails:   a file that cannot be read contributes `<unreadable>` instead of its bytes.
    Errors:  none of its own; an OSError resolving `root` propagates.

    Content-addressed for the same reason `compiler_fingerprint` is: the DEV and
    PROD trees are byte-identical after a promote and must agree, so location
    cannot be part of identity — only what the compiler DOES.
    """
    h = hashlib.sha256()
    h.update(b"ENVZN-IR-FP-v1")
    for p in stamping_files(root):
        h.update(p.name.encode())
        try:
            h.update(p.read_bytes())
        except OSError:
            h.update(b"<unreadable>")
    return h.hexdigest()[:length]
