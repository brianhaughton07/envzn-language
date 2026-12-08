# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/diagnostic_json.py — LSP-shaped JSON for `--diagnostics=json`
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""LSP-`Diagnostic`-shaped JSON for `--diagnostics=json`.

The oracle/LSP boundary. An LSP `Diagnostic` and a rustc-class terminal
diagnostic are the same richer shape, so this serializes the record the
reporter already builds rather than a second, parallel one.

THE COORDINATE CONTRACT — the whole reason this is a module and not an f-string.

    internal  line 1-based, column 1-based, counted in UNICODE CODE POINTS
              (the lexer walks a `str`, so that is what a Span stores)
    LSP       line 0-based, character 0-based, counted in UTF-16 CODE UNITS
              (`positionEncoding` defaults to utf-16, LSP 3.17)

The line conversion is `line - 1`. The COLUMN conversion is NOT the identity:
one non-BMP character (emoji, some CJK extensions) is a single code point but
TWO UTF-16 units, so any line containing one shifts every column after it.
Converting needs the source LINE, not just the number — which is why the source
provider is a dependency of the JSON path and not only of the pretty renderer.

Measured on a real line: code-point 30 · UTF-16 31 · display 39.
"""

from __future__ import annotations

import json
from typing import Any

# LSP DiagnosticSeverity
_SEVERITY = {"error": 1, "warn": 2, "warning": 2, "info": 3, "hint": 4}


def _pos(path: str, line: int, col: int) -> dict:
    """Does:    converts an internal location (1-based line, 1-based code-point column) to
             one LSP Position (0-based line, 0-based UTF-16 character).
    When:    record, for the diagnostic's range and a fix's range; analyze/symbol_json, which
             reuses this coordinate contract.
    Expects: path: the source file. line: the 1-based line. col: the 1-based code-point
             column.
    Returns: `{"line": ..., "character": ...}`, both clamped at 0; a column past the end of
             the line is clamped to the line's length before conversion.
    Mutates: nothing here; the shared source PROVIDER may cache the file it reads.
    Fails:   when the source line cannot be read, the character is the code-point column
             minus one, unconverted.
    Errors:  never.
    """
    from compiler.common.diagnostic_render import PROVIDER, utf16_col

    text = PROVIDER.line(path, line)
    ch = max(0, col - 1)
    if text is not None:
        # code-point index -> UTF-16 units; clamped because a stale span may
        # point past a line the file no longer has.
        ch = utf16_col(text, min(max(0, col - 1), len(text)))
    return {"line": max(0, line - 1), "character": ch}


def record(
    *,
    code: int,
    kind: str,
    severity: str,
    path: str,
    line: int,
    col: int,
    end_line: int,
    end_col: int,
    message: str,
    entry: Any = None,
    situation: str | None = None,
    detail: str | None = None,
    fix: Any = None,
) -> dict:
    """Does:    builds one LSP `Diagnostic` plus namespaced oracle extensions under `data`.
    When:    Compiler._json_collect in common/ces.py, once per reported diagnostic under
             `--diagnostics=json`.
    Expects: code: the diagnostic number. kind: "E" for an error, anything else for a
             warning. severity: "error", "warn", "warning", "info" or "hint". path, line,
             col: the start, 1-based. end_line, end_col: the end, 1-based, or 0 for none.
             message: the message text. entry: the catalog entry, or None. situation,
             detail: the reporter's extra text, or None. fix: a FixIt, or None.
    Returns: the Diagnostic dict: range, severity (1 when unrecognised), `E####`/`W####`
             code, source "evc", message, an empty relatedInformation and the `evzn.*`
             data. An end of 0 makes the range empty at the start. A fix adds
             `evzn.fix` as a TextEdit over the fix's own span, or the diagnostic's range
             when it carries none; an entry adds its catalog fields and, when it names a
             constitution reference, a codeDescription link.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The core keys are exactly the LSP ones so an editor needs no translation;
    everything Envzn-specific is namespaced under `evzn.` in `data`, which LSP
    defines as opaque passthrough. That split is what lets the LSP be a thin
    adapter rather than a mapping layer.
    """
    start = _pos(path, line, col)
    end = _pos(path, end_line, end_col) if end_line and end_col else dict(start)
    out: dict = {
        "range": {"start": start, "end": end},
        "severity": _SEVERITY.get(severity, 1),
        "code": f"{'E' if kind == 'E' else 'W'}{code}",
        "source": "evc",
        "message": message,
        "relatedInformation": [],  # secondary labels land here
        "data": {
            "evzn.situation": situation,
            "evzn.detail": detail,
            "evzn.autoFixable": fix is not None,
            "evzn.uri": path,
        },
    }
    if fix is not None:
        # The machine-applicable edit, in LSP `TextEdit` shape so an editor can
        # hand it straight to a code action. Its range is the FIX's span, which
        # is not always the diagnostic's: `x = 5` reported at `x` may be fixed by
        # replacing the `5`. Falls back to the diagnostic range when the fix
        # carries no span of its own.
        fs: Any = getattr(fix, "span", None)
        fr = None
        sl: int = int(getattr(fs, "start_line", 0) or 0)
        if sl:
            sc = int(getattr(fs, "start_col", 0) or 0)
            el = int(getattr(fs, "end_line", 0) or 0) or sl
            ec = int(getattr(fs, "end_col", 0) or 0) or sc
            fr = {"start": _pos(path, sl, sc), "end": _pos(path, el, ec)}
        out["data"]["evzn.fix"] = {
            "title": getattr(fix, "title", "") or "apply the suggested edit",
            "edit": {"range": fr or out["range"], "newText": getattr(fix, "replacement", "")},
        }
    if entry is not None:
        out["data"].update(
            {
                "evzn.category": getattr(entry, "category", ""),
                "evzn.constitution": getattr(entry, "constitution", ""),
                "evzn.example": getattr(entry, "example", ""),
                "evzn.corrected": getattr(entry, "corrected", ""),
                "evzn.options": list(getattr(entry, "options", None) or ()),
            }
        )
        ref = getattr(entry, "constitution", "")
        if ref:
            out["codeDescription"] = {"href": f"ENVZN_CONSTITUTION.md#{ref}"}
    return out


def dump(records: list, out) -> None:
    """Does:    writes the JSON document: one object, `version` + `diagnostics`, indented,
             with a trailing newline.
    When:    Compiler.dump_json_diagnostics in common/ces.py, once at the end of a
             `--diagnostics=json` build.
    Expects: records: the Diagnostic dicts `record` built. out: a writable text stream.
    Returns: nothing.
    Mutates: writes to `out`.
    Fails:   never.
    Errors:  none of its own; an error writing to `out` or serializing a record propagates.

    A LIST, always — a build with no diagnostics emits `"diagnostics": []`
    rather than nothing, so a consumer can distinguish "compiled clean" from
    "the compiler died before it could tell me". That distinction is the whole
    point of the totality requirement.
    """
    json.dump({"version": 1, "diagnostics": records}, out, indent=2)
    out.write("\n")
