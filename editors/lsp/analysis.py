"""Turning an Envzn buffer into LSP diagnostics.

The server does NOT re-derive a diagnostic's shape. `evc --diagnostics=json`
already emits real LSP `Diagnostic` objects — range, severity, code, source,
`codeDescription`, and everything Envzn-specific namespaced under `data.evzn.*`
— with the code-point→UTF-16 column conversion already done. This module runs
the compiler and adapts the edges the stream cannot own by itself:

  * PRECONDITIONS — is full module analysis even possible? If not, say so, once,
    and never guess. Measured in Phase 1: single-file fallback on a perfectly
    good module file invents E9026 ("used type's module is not in
    dependencies.json"), so a false error is the thing to avoid, not the
    missing one.
  * VOLUME — 15 battery cases storm past 1,000 records, and `--max-errors` is
    inert in lint mode (`ces.py`: the report methods become a collecting sink),
    so `--max-issues` is the only cap that bites.
  * WIDTH — 89.3% of records are zero-width: a caret, not an underline. #15's
    `at=` sweep is the real fix (84 of 637 sites today); until then a token
    extent from `evc --dump-tokens` gives the editor something to underline.

Everything in here is per-MODULE: `--lint` analyses the whole module, so one
save yields diagnostics for every file in it, and the server publishes them all.
"""
from __future__ import annotations

import bisect
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable, Iterable

# The cap the server passes. Well above any honest file's error count and well
# below the 9,999 a parse storm produces.
MAX_ISSUES = 100
# Hard ceiling on what is published per file, after dedup. An editor's problem
# list stops being useful long before this.
MAX_PUBLISHED = 200

_UNANALYZABLE_CODE = "envzn.unanalyzable"


# ── locating the toolchain ────────────────────────────────────────────────────
def repo_root() -> Path:
    """The Envzn checkout this server was installed from (editors/lsp/../..)."""
    return Path(__file__).resolve().parents[2]


def evc_path(root: Path | None = None) -> Path:
    return (root or repo_root()) / "bin" / "evc"


def libs_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "lib"


# ── preconditions ─────────────────────────────────────────────────────────────
class Unanalyzable(Exception):
    """Full module analysis is impossible, and here is the reason to show."""


# The compiler package uses PEP 604 (`X | None`) at RUNTIME, not only in
# annotations, so it cannot even be imported below this. macOS ships 3.9.6 at
# /usr/bin/python3 and a GUI-launched editor finds exactly that, so this is the
# common case, not an exotic one.
MIN_PYTHON = (3, 10)


def check_interpreter() -> None:
    """Refuse to answer at all under a Python that cannot run the compiler.

    Raises `Unanalyzable` naming the interpreter. Without this the failure wore
    a disguise: `_load_manifest` swallowed the ImportError, every buffer came
    back "no module manifest found", and a correct file looked like a
    misconfigured one — the exact false answer the report-unanalyzable policy
    exists to prevent.
    """
    if sys.version_info[:2] < MIN_PYTHON:
        have = ".".join(str(n) for n in sys.version_info[:3])
        need = ".".join(str(n) for n in MIN_PYTHON)
        raise Unanalyzable(
            f"this server is running on Python {have} ({sys.executable}) but "
            f"the Envzn compiler needs {need}+. Point your editor at a newer "
            f"interpreter — in VS Code set \"envzn.python\"; for vim/emacs set "
            f"g:envzn_python / envzn-lsp-python")


def _load_manifest(folder: Path):
    """The compiler's OWN manifest rule, imported rather than mirrored.

    `<Folder>/<Folder>.json` is a plausible-looking rule and it is WRONG — the
    kernel's manifest is `ENVZN.json`, so a mirrored rule declares the kernel
    unanalyzable. `load_module_manifest` scans for the `*.json` carrying
    name/version/target. Importing it means this cannot drift.
    """
    root = repo_root()
    if str(root / "bin") not in sys.path:
        sys.path.insert(0, str(root / "bin"))
    try:
        from compiler.driver.manifests import load_module_manifest
    except Exception as exc:
        # NOT "not a module" — the compiler itself is unusable here. Saying
        # otherwise is how a 3.9 interpreter made every correct file look
        # manifest-less. `check_interpreter` catches the common cause first;
        # this covers the rest.
        raise Unanalyzable(
            f"the Envzn compiler cannot be imported by this server "
            f"({sys.executable}): {type(exc).__name__}: {str(exc)[:120]}")
    try:
        return load_module_manifest(folder)
    except Exception:
        # A malformed manifest reports through CES, which has no engine here.
        # "Not a module" is the honest reading for this caller either way.
        return None


def resolve_module(buf: Path, root: Path | None = None) -> Path:
    """The module folder owning `buf`, or raise `Unanalyzable` saying why."""
    check_interpreter()          # a wrong Python must not read as a wrong file
    root = root or repo_root()
    folder = None
    for cand in [buf.parent, *buf.parents]:
        if _load_manifest(cand) is not None:
            folder = cand
            break
    if folder is None:
        raise Unanalyzable(
            f"no Envzn module manifest found above {buf.name} — a buffer must "
            f"live in a module folder (one carrying <Name>.json) to be analyzed")

    libs = libs_dir(root)
    if not (libs / "ENVZN.headers").exists():
        raise Unanalyzable(
            f"the kernel interface is not staged ({libs}/ENVZN.headers is "
            f"missing) — run `make install` in the Envzn repo")

    manifest = _load_manifest(folder)
    missing = []
    for dep in getattr(manifest, "dependencies", []) or []:
        name = getattr(dep, "name", None) or (
            dep.get("name") if isinstance(dep, dict) else str(dep))
        if not (libs / f"{name}.headers").exists():
            missing.append(str(name))
    if missing:
        raise Unanalyzable(
            f"dependency not built: {', '.join(missing)} — build it, or run "
            f"`make bootstrap && epm build envzn`")
    return folder


def unanalyzable_diagnostic(reason: str) -> dict:
    """The one diagnostic published when analysis cannot run.

    A WARNING at the top of the file, never an error: nothing is wrong with the
    developer's code, the toolchain simply cannot answer yet, and saying so is
    the whole point of not guessing.
    """
    return {
        "range": {"start": {"line": 0, "character": 0},
                  "end": {"line": 0, "character": 0}},
        "severity": 2,
        "code": _UNANALYZABLE_CODE,
        "source": "envzn-lsp",
        "message": f"Envzn analysis unavailable — {reason}",
        "data": {"evzn.unanalyzable": True},
    }


# ── running the compiler ──────────────────────────────────────────────────────
def ensure_c_catalog(folder: Path, root: Path | None = None,
                     log: Callable[[str], None] | None = None) -> None:
    """Make the module's C catalog before evc reads it.

    evc never makes `<module>/build/c-catalog.json`, and a module analysed without
    one gets only E9064. epm and make make it before they call evc; this server
    calls evc directly, so it runs the same product tool they do,
    `epm/tools/c_catalog.py <folder>`. Any failure here (no tool, a crash, a
    timeout) is left for evc to report: analysis must still run. A failure's
    message goes to `log` (the server's window/logMessage) when one is given.
    """
    tool = (root or repo_root()) / "epm" / "tools" / "c_catalog.py"
    try:
        r = subprocess.run([sys.executable, str(tool), str(folder)],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        if log is not None:
            log(f"C catalog for {folder} not made: {exc}")
        return
    if r.returncode != 0 and log is not None:
        log(f"C catalog for {folder} not made (exit {r.returncode}):\n"
            f"{(r.stderr or r.stdout).strip()}")


def run_lint(folder: Path, out_path: Path, root: Path | None = None,
             timeout: float = 60.0, symbols_out: Path | None = None,
             log: Callable[[str], None] | None = None) -> list[dict]:
    """`evc --lint --diagnostics=json` over a module folder → its records.

    `--lint` runs parse + analyze and stops before emit, which is the pipeline
    an editor wants. The document is written even when the compiler exits on
    error (an `atexit` hook puts it there), so a failed build still yields a
    readable answer — that totality is what this whole path rests on.
    """
    root = root or repo_root()
    ensure_c_catalog(folder, root, log)
    cmd = [sys.executable, str(evc_path(root)), str(folder), "--lint",
           "--diagnostics=json", f"--diagnostics-out={out_path}",
           f"--max-issues={MAX_ISSUES}", "--non-interactive"]
    if symbols_out is not None:
        # Rides the SAME run (#30 §6.2). Measured at +22 ms on a 4-file module —
        # navigation costs 3% of an analysis rather than a second one.
        cmd.append(f"--symbols-out={symbols_out}")
    try:
        subprocess.run(cmd, cwd=str(root / "bootstrap"), capture_output=True,
                       text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise Unanalyzable(
            f"analysis timed out after {timeout:.0f}s — the kernel takes ~6s, "
            f"an ordinary module ~1s; something is wrong")
    if not out_path.exists():
        raise Unanalyzable("the compiler produced no diagnostics document")
    try:
        doc = json.loads(out_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Unanalyzable(f"unreadable diagnostics document: {exc}")
    if doc.get("version") != 1:
        # Fail loud on a contract change rather than mis-rendering it.
        raise Unanalyzable(
            f"unsupported diagnostics contract version {doc.get('version')!r} "
            f"— this server understands version 1")
    return [r for r in doc.get("diagnostics", []) if isinstance(r, dict)]


# ── widening a caret into an underline ────────────────────────────────────────
def token_starts(path: Path, root: Path | None = None,
                 timeout: float = 30.0) -> dict[int, list[int]]:
    """Token start columns per line, from the compiler's own lexer.

    `--dump-tokens` costs ~0.12s (tokenize only — no analyze, no kernel load).
    Only STARTS are read: a token's end is NOT `col + len(value)`, which #15's
    spike 2 measured wrong for 2.99% of tokens (string and hex literals), so
    `widen` derives the end from the next start instead.
    """
    root = root or repo_root()
    cmd = [sys.executable, str(evc_path(root)), str(path), "--dump-tokens",
           "--non-interactive"]
    try:
        p = subprocess.run(cmd, cwd=str(root / "bootstrap"),
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {}
    starts: dict[int, list[int]] = {}
    for raw in (p.stdout or "").splitlines():
        raw = raw.strip()
        if not raw.startswith("{"):
            continue
        try:
            tok = json.loads(raw)
        except json.JSONDecodeError:
            continue
        line, col = tok.get("line"), tok.get("col")
        if isinstance(line, int) and isinstance(col, int):
            starts.setdefault(line, []).append(col)
    for cols in starts.values():
        cols.sort()
    return starts


def widen(diag: dict, source_lines: list[str],
          starts: dict[int, list[int]]) -> dict:
    """Give a zero-width diagnostic the extent of the token it points at.

    DISPLAY ONLY — the diagnostic, its code and its anchor are untouched; this
    decides how wide the squiggle is. Retire it per-code as #15's `at=` sweep
    lands real ranges; a record that already carries one is returned unchanged.
    """
    rng = diag.get("range") or {}
    start, end = rng.get("start") or {}, rng.get("end") or {}
    if start != end:
        return diag                                   # already an underline

    line0 = start.get("line")
    char0 = start.get("character")
    if not isinstance(line0, int) or not isinstance(char0, int):
        return diag
    if line0 < 0 or line0 >= len(source_lines):
        return diag
    text = source_lines[line0]

    # LSP is 0-based; the token dump is the compiler's 1-based line/col.
    cols = starts.get(line0 + 1) or []
    col1 = char0 + 1

    # COLUMN UNKNOWN. Most fire sites still pass `col=0` (#15's `at=` coverage
    # is 84 of 637 sites), which arrives here as character 0 — the start of the
    # indent, not the start of anything. A caret on column 1 of an indented line
    # points at whitespace and reads as a bug in the editor. Underline the
    # statement instead: it says "on this line" without claiming a token we were
    # never told. A real column of 1 keeps the token path below, because then
    # the first token IS at column 1.
    if col1 == 1 and cols and cols[0] > 1:
        body = text.rstrip()
        if body:
            return dict(diag, range={
                "start": {"line": line0, "character": cols[0] - 1},
                "end": {"line": line0, "character": len(body)}})
        return diag

    idx = bisect.bisect_right(cols, col1) - 1
    if idx < 0 or cols[idx] != col1:
        return diag                     # not on a token start — leave the caret

    end_col1 = cols[idx + 1] if idx + 1 < len(cols) else len(text) + 1
    slice_ = text[col1 - 1:end_col1 - 1].rstrip()
    if not slice_:
        return diag
    out = dict(diag)
    out["range"] = {"start": dict(start),
                    "end": {"line": line0, "character": char0 + len(slice_)}}
    return out


# ── shaping what reaches the editor ───────────────────────────────────────────
def dedupe(records: Iterable[dict]) -> list[dict]:
    """Collapse repeats of the same code at the same position, first wins.

    A parse storm is not N insights, it is one insight the recovery loop
    re-reported; the developer should see it once.
    """
    seen: set[tuple] = set()
    out: list[dict] = []
    for r in records:
        start = (r.get("range") or {}).get("start") or {}
        key = (r.get("code"), start.get("line"), start.get("character"))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def truncation_notice(hidden: int, total: int) -> dict:
    """Say what was dropped. Silent truncation reads as 'this is everything'."""
    return {
        "range": {"start": {"line": 0, "character": 0},
                  "end": {"line": 0, "character": 0}},
        "severity": 3,
        "code": "envzn.truncated",
        "source": "envzn-lsp",
        "message": (f"Envzn: showing {total - hidden} of {total} diagnostics for "
                    f"this file — {hidden} more suppressed"),
        "data": {"evzn.truncated": hidden},
    }


def group_by_uri(records: Iterable[dict]) -> dict[str, list[dict]]:
    """Module analysis reports on every file in the module; LSP publishes per
    file. `data['evzn.uri']` carries the absolute path the record belongs to."""
    out: dict[str, list[dict]] = {}
    for r in records:
        path = (r.get("data") or {}).get("evzn.uri")
        if not path:
            continue
        out.setdefault(path, []).append(r)
    return out


# ── hover + code actions (Phase 3) ────────────────────────────────────────────
# Both are built from records the server ALREADY holds. The compiler puts the
# whole catalog entry on every diagnostic — message, category, example,
# corrected, options, constitution ref, and a machine-applicable fix — so this
# phase adds no compiler data and no second lookup. It reformats what arrived.

def _fence(code: str) -> str:
    return f"```envzn\n{code}\n```"


def hover_markdown(diag: dict) -> str | None:
    """The catalog entry behind a diagnostic, as markdown. None if it has none.

    A diagnostic tells you what is wrong; the entry tells you what the language
    expects and what the fix looks like. That is the whole of Envzn's teaching
    surface, and until now it was only reachable in a terminal.
    """
    data = diag.get("data") or {}
    if not any(k in data for k in ("evzn.example", "evzn.corrected",
                                   "evzn.constitution", "evzn.options")):
        return None                       # our own notices carry no entry

    code = diag.get("code", "")
    parts = [f"**{code}** — {diag.get('message', '')}".rstrip(" —")]

    category = data.get("evzn.category")
    if category:
        parts.append(f"`{category}`")
    detail = data.get("evzn.detail")
    if detail:
        parts.append(str(detail))

    example = data.get("evzn.example")
    if example:
        parts.append("**Example**\n" + _fence(str(example)))

    options = list(data.get("evzn.options") or ())
    corrected = data.get("evzn.corrected")
    if options:
        parts.append("**Corrected** — one of:\n" + "\n".join(
            f"{i}. `{opt}`" for i, opt in enumerate(options, 1)))
    elif corrected:
        parts.append("**Corrected**\n" + _fence(str(corrected)))

    fix = data.get("evzn.fix") or {}
    if fix.get("title"):
        parts.append(f"**Quick fix available** — {fix['title']}")

    ref = data.get("evzn.constitution")
    if ref:
        parts.append(f"See `ENVZN_CONSTITUTION.md` §{ref}")
    return "\n\n".join(parts)


def _le(a: dict, b: dict) -> bool:
    """Position `a` at or before `b`. Both are LSP (0-based, utf-16)."""
    return (a.get("line", 0), a.get("character", 0)) <= \
           (b.get("line", 0), b.get("character", 0))


def covers(rng: dict, pos: dict) -> bool:
    """Does `rng` contain `pos`? A zero-width range covers its own position, so
    a diagnostic we could not widen is still hoverable."""
    start, end = rng.get("start") or {}, rng.get("end") or {}
    if start == end:
        return (start.get("line"), start.get("character")) == \
               (pos.get("line"), pos.get("character"))
    return _le(start, pos) and _le(pos, end)


def overlaps(a: dict, b: dict) -> bool:
    """Do two ranges intersect? An editor asks for code actions over the
    SELECTION, which is usually a cursor (a zero-width range) but may be a
    sweep across several diagnostics."""
    a0, a1 = a.get("start") or {}, a.get("end") or {}
    b0, b1 = b.get("start") or {}, b.get("end") or {}
    if a0 == a1:
        return covers(b, a0) or _le(b0, a0) and _le(a0, b1)
    if b0 == b1:
        return covers(a, b0) or _le(a0, b0) and _le(b0, a1)
    return _le(a0, b1) and _le(b0, a1)


def hover_at(diags: Iterable[dict], pos: dict) -> dict | None:
    """The LSP `Hover` for the innermost diagnostic under `pos`, or None.

    Innermost wins: when a statement-wide underline and a token-wide one both
    contain the cursor, the specific one is the useful one.
    """
    def width(d: dict) -> tuple:
        r = d.get("range") or {}
        s, e = r.get("start") or {}, r.get("end") or {}
        return (e.get("line", 0) - s.get("line", 0),
                e.get("character", 0) - s.get("character", 0))

    hits = [d for d in diags if covers(d.get("range") or {}, pos)]
    for diag in sorted(hits, key=width):
        markdown = hover_markdown(diag)
        if markdown:
            return {"contents": {"kind": "markdown", "value": markdown},
                    "range": diag.get("range")}
    return None


def wants_quickfix(context: dict | None) -> bool:
    """Does the client's `CodeActionContext.only` filter admit a quickfix?

    An editor asking specifically for, say, `source.organizeImports` should get
    nothing rather than an unrelated fix. Absent or empty `only` means "any".
    LSP kinds are hierarchical, so `quickfix.foo` is admitted by `quickfix`.
    """
    only = (context or {}).get("only")
    if not only:
        return True
    return any(k == "quickfix" or str(k).startswith("quickfix.")
               or "quickfix".startswith(f"{k}.") for k in only)


def code_actions(diags: Iterable[dict], rng: dict, uri: str) -> list[dict]:
    """Quick fixes for diagnostics intersecting `rng`.

    The edit is the compiler's, forwarded unchanged — `data['evzn.fix'].edit` is
    already an LSP `TextEdit`, and its range is deliberately NOT always the
    diagnostic's (`x = 5` reported at `x` may be fixed by replacing the `5`).
    Rewriting it here would be inventing an edit the roundtrip gate never proved.
    """
    out: list[dict] = []
    for diag in diags:
        fix = (diag.get("data") or {}).get("evzn.fix") or {}
        edit = fix.get("edit") or {}
        if not edit.get("range") or "newText" not in edit:
            continue
        if not overlaps(diag.get("range") or {}, rng):
            continue
        out.append({
            "title": f"{fix.get('title') or 'apply the suggested edit'} "
                     f"({diag.get('code', '')})".strip(),
            "kind": "quickfix",
            "diagnostics": [diag],
            "isPreferred": True,
            "edit": {"changes": {uri: [{"range": edit["range"],
                                        "newText": edit["newText"]}]}},
        })
    return out


# ── symbols: outline + navigation (Phase 4) ───────────────────────────────────
# `--symbols-out` gives declarations with a name, a kind, a file and an LSP
# position — start positions only, because that is what the front end records.
# Everything below composes the shapes LSP wants from those honest facts; where
# an END is needed it comes from the SOURCE TEXT, never from a guess.

# Envzn kind → LSP SymbolKind.
_SYMBOL_KIND = {
    "class": 5, "interface": 11, "struct": 23, "enum": 10,
    "group": 10,        # a sum type over types — Enum is the nearest LSP kind
    "union": 23,
    "method": 6, "field": 8, "enum-case": 22, "member": 8,
}

_IDENT = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")


def load_symbols(path: Path) -> dict | None:
    """Read a `--symbols-out` document, or None if it is absent/unusable."""
    if not path.exists():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(doc, dict) or doc.get("version") != 1:
        return None            # a contract change must not be half-understood
    return doc


def word_at(line: str, character: int) -> str:
    """The identifier under `character`, or "".

    Navigation is NAME-based: the compiler exports declarations, not a
    reference index, so this resolves what the developer's cursor is sitting on
    and looks the name up. Scope is not consulted — see `definitions`.
    """
    if character < 0 or character > len(line):
        return ""
    start = character
    while start > 0 and line[start - 1] in _IDENT:
        start -= 1
    end = character
    while end < len(line) and line[end] in _IDENT:
        end += 1
    return line[start:end]


def _name_range(line: str, pos: dict, name: str) -> dict:
    """The range covering `name` on its declaration line.

    Read out of the source rather than assumed: the exported position points at
    the declaration's first token (`CLASS`), not at the name.
    """
    idx = line.find(name, pos.get("character", 0))
    if idx < 0:
        idx = line.find(name)
    if idx < 0:
        return {"start": dict(pos), "end": dict(pos)}
    return {"start": {"line": pos["line"], "character": idx},
            "end": {"line": pos["line"], "character": idx + len(name)}}


def _decl_range(line: str, pos: dict) -> dict:
    """The declaration's own line, trimmed. NOT the body: the front end does not
    record where a declaration ends, and inventing that is how an outline starts
    lying about structure."""
    return {"start": dict(pos),
            "end": {"line": pos["line"], "character": len(line.rstrip())}}


def document_symbols(doc: dict | None, path: Path) -> list[dict]:
    """LSP `DocumentSymbol[]` for one file — declarations, each with members."""
    if not doc:
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    target = str(path.resolve())

    out: list[dict] = []
    for decl in doc.get("declarations", []):
        if str(Path(decl.get("file", "")).resolve()) != target:
            continue
        pos = decl.get("position") or {}
        line_no = pos.get("line", 0)
        if line_no >= len(lines):
            continue
        text = lines[line_no]
        children = []
        for member in decl.get("members", []):
            mpos = member.get("position") or {}
            if mpos.get("line", 0) >= len(lines):
                continue
            mline = lines[mpos["line"]]
            children.append({
                "name": member.get("name", ""),
                "detail": member.get("type", ""),
                "kind": _SYMBOL_KIND.get(member.get("kind", ""), 8),
                "range": _decl_range(mline, mpos),
                "selectionRange": _name_range(mline, mpos, member.get("name", "")),
            })
        out.append({
            "name": decl.get("name", ""),
            "detail": decl.get("kind", ""),
            "kind": _SYMBOL_KIND.get(decl.get("kind", ""), 5),
            "range": _decl_range(text, pos),
            "selectionRange": _name_range(text, pos, decl.get("name", "")),
            "children": children,
        })
    out.sort(key=lambda s: s["range"]["start"]["line"])
    return out


def _location(decl: dict) -> dict | None:
    """The LSP Location of a declaration; None when its file names nothing that exists."""
    uri = to_uri(decl["file"])
    if uri is None:
        return None
    pos = decl.get("position") or {}
    return {"uri": uri, "range": {"start": dict(pos), "end": dict(pos)}}


def _type_locations(doc: dict, name: str) -> list[dict]:
    """Top-level declarations named `name` — TYPES only, never members.

    Kept separate from `definitions` because `typeDefinition` must resolve
    THROUGH a member to its declared type: folding members into this lookup
    made `out` resolve to the field itself instead of to `DynamicString`.
    """
    found = [_location(d) for d in doc.get("declarations", [])
             if d.get("name") == name and d.get("file")]
    return [loc for loc in found if loc is not None]


def definitions(doc: dict | None, name: str) -> list[dict]:
    """Every declaration of `name`, as LSP `Location`s.

    NAME-based, and honestly so: with no reference index, a local variable that
    shadows a class name resolves to the class. Returning ALL matches rather
    than guessing one is the concession — the editor shows a picker, and the
    developer, who can see the scope, decides.
    """
    if not doc or not name:
        return []
    hits = _type_locations(doc, name)
    if hits:
        return hits
    # No type of that name — try MEMBERS, so a cursor on a method call reaches
    # the method. Types win when both exist: a class named `Writer` is what
    # `Writer` most likely means, and the member hits would drown it.
    for decl in doc.get("declarations", []):
        if not decl.get("file"):
            continue
        for member in decl.get("members", []):
            if member.get("name") == name:
                pos = member.get("position") or {}
                uri = to_uri(decl["file"])
                if uri is not None:
                    hits.append({"uri": uri,
                                 "range": {"start": dict(pos), "end": dict(pos)}})
    return hits


def type_definitions(doc: dict | None, name: str) -> list[dict]:
    """Where the TYPE of `name` is declared.

    Resolves through a member's exported `type`: the cursor on a field named
    `out` jumps to `DynamicString`. When `name` is itself a type, this is
    `definitions`. Local variables are not in the symbol tables, so a cursor on
    one yields nothing rather than a plausible wrong answer.
    """
    if not doc or not name:
        return []
    direct = _type_locations(doc, name)      # NOT `definitions`: see above
    if direct:
        return direct
    for decl in doc.get("declarations", []):
        for member in decl.get("members", []):
            if member.get("name") == name and member.get("type"):
                hits = definitions(doc, member["type"])
                if hits:
                    return hits
    return []


# A copy of the compiler's `common/spans.is_module_location` test (this server
# imports only the PROD compiler in bin/, which may not carry it yet): an
# identifier of two or more characters, a colon, and no slash right after it, so a
# Windows drive letter (`C:/...`) is never one.
_MODULE_LOCATION = re.compile(r"^([A-Za-z_][A-Za-z0-9_]+):(?![/\\])(.+)$")


def module_location_path(path: str | Path, root: Path | None = None) -> Path | None:
    """The source file a module-qualified location names, or None.

    The compiler prints a kernel template's location as `ENVZN:Array.ev` and a
    dependency's as `<module>:<file>`, never as a path. `ENVZN:<file>` is
    `<root>/kernel/src/<file>`; `<module>:<file>` is `<root>/<module>/src/<file>`
    or, for a flat module, `<root>/<module>/<file>`. Anything that names no
    existing file is None, so the editor gets no location rather than a fake one.
    Not a module location at all: None too (the caller treats it as a path).
    """
    m = _MODULE_LOCATION.match(str(path))
    if not m:
        return None
    module, rel = m.group(1), m.group(2)
    base = root or repo_root()
    if module == "ENVZN":
        candidates = [base / "kernel" / "src" / rel]
    else:
        candidates = [base / module / "src" / rel, base / module / rel]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def to_uri(path: str | Path) -> str | None:
    """The file uri for a span's file: a path as itself, a module-qualified location
    (`ENVZN:Array.ev`) as the source file it names, or None when that file does not
    exist."""
    if _MODULE_LOCATION.match(str(path)):
        found = module_location_path(path)
        return found.as_uri() if found is not None else None
    return Path(path).resolve().as_uri()


def from_uri(uri: str) -> Path:
    from urllib.parse import unquote, urlparse
    parsed = urlparse(uri)
    return Path(unquote(parsed.path))
