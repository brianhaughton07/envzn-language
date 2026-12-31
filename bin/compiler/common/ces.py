# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/ces.py — Compiler Error Strategy engine
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.ces
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Owns the CES dispatch engine: the per-error logging dataclasses,
#   the error / warning catalog facade, the build-log writer, the
#   `Compiler` state machine that drives interactive prompts / log
#   replay / `.evrc` pre-answers, and the process-wide `_ces`
#   singleton (set by the `evc` entry script at startup). The diagnostic
#   message catalog itself (~9.4k lines of data) lives in the sibling
#   `compiler.common.diagnostic_messages` module — separated so the engine
#   stays readable.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   The CES (Compiler Error Strategy) machinery is the compiler's
#   uniform error-handling surface. Every diagnostic site calls
#   `ces._ces.report_error(code, file, line, col)` or
#   `ces._ces.report_fatal(...)` and the engine handles message
#   lookup, location formatting, interactive prompts (when ambiguity
#   resolution is required), log replay (for deterministic rebuilds
#   via `--from-log`), config-file pre-answers (via `.evrc`), and
#   multi-error recovery up to a configurable cap.
#
#   `Compiler.report_error` returns the chosen answer string (for the
#   CES dialog forms — A / B / C / X) or None for plain errors.
#   `Compiler.report_fatal` never returns; it raises `RecoverableError`
#   below the error cap (caught by parser / analyzer catch
#   boundaries that skip ahead to the next sync point) or `sys.exit`s
#   at the cap. Warnings route through `report_warning`, which logs
#   without raising and respects `--quiet`.
#
#   `BuildLogger` writes to `.ev_build.log`. Its `load_from_file`
#   reader is what powers `--from-log` replay: it scans previous log
#   entries for `user-answer:` lines and keys them by location.
#
#   `ErrorMessage`, `ERROR_MESSAGES`, `WARNING_MESSAGES` are re-exported
#   from `compiler.common.diagnostic_messages` via the import below so existing
#   `from compiler.common.ces import ErrorMessage` consumers keep working.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Locations
#     span_of(node) / file_of(node)        — a node's position and file
#     _format_see(ref)                     — render a `See:` citation
#
#   ─ Error / warning log entries
#     class LogEntry                       — one error log line
#     class WarningEntry                   — one warning log line
#
#   ─ Catalog + logger
#     class ErrorCatalog                   — lookup facade over the dict
#     class BuildLogger                    — `.ev_build.log` writer
#     load_evrc(config_path)               — `.evrc` parser
#
#   ─ Exceptions and records
#     class RecoverableError               — skip-ahead sentinel exception
#     class CompilerInvariantError         — a compiler bug, never a user error
#     class Finding                        — one collected lint finding
#     class LintBudgetExceeded             — the lint cap was reached
#
#   ─ Compiler state machine
#     class Compiler
#       __init__(...)                      — flags, catalogs, logger, replay
#       report_error(...)                  — main diagnostic entry
#       _count_and_stop_or_recover(...)    — multi-error cap + raise
#       _json_collect(...) / dump_json_diagnostics(out)
#       _frame_rows / _location_line / _display_location / _render_remedy
#       _effective_severity / _lint_collect / _print_finding
#       print_lint_summary()
#       report_fatal(...)                  — non-returning error
#       report_warning(...)                — warning emit (respects --quiet)
#       _prompt(...)                       — interactive A/B/C/X dialog
#       _log_answer(...) / _log_warning(...)
#     class DiagnosticCollector(Compiler)  — collects instead of reporting
#     _located(file, line, col, at)        — fill a location from `at`
#
#   ─ Module-level singleton
#     _ces                                 — set by `evc`; None until then
#     active()                             — `_ces`, typed as set
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.common.ces — CES (Compiler Error Strategy) infrastructure.

Owns the dispatch logic: LogEntry, WarningEntry, ErrorCatalog,
BuildLogger, load_evrc, Compiler, and the process-wide _ces singleton
(set by the `evc` entry script at startup).

The diagnostic catalog itself (the ErrorMessage dataclass plus
ERROR_MESSAGES and WARNING_MESSAGES dicts) lives in the sibling
`compiler.common.diagnostic_messages` module — pulled out so editing or
auditing diagnostics doesn't mean scrolling through 9k lines of
unrelated dispatch code. Names re-exported here via the import line
below so existing `from compiler.common.ces import ErrorMessage` consumers
continue to work transparently.
"""

from __future__ import annotations
import hashlib
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import NoReturn, Optional
from compiler.common.compiler_version import COMPILER_VERSION
from compiler.common.diagnostic_messages import (
    ErrorMessage,
    ERROR_MESSAGES,
    WARNING_MESSAGES,
    normalize_severity,
    LINT_ONLY_WARNINGS,
    STRICT_ONLY_WARNINGS,
)


# Section-address shape, e.g. `I.K`, `II.L` (a constitution ref is a Section
# address, not an `#anchor` link). Render one as a constitution citation; leave a
# non-address ref (a path to another document) exactly as written.
_SECTION_ADDR_RE = re.compile(r"^[IVX]+\.[A-Z](\.[ivx]+)?(\.[a-z])?$")


def span_of(node) -> tuple[int, int, int, int]:
    """Does:    reads a node's position as `(line, col, end_line, end_col)`.
    When:    Compiler.report_error and report_warning, resolving `at=`; _json_collect,
             _frame_rows, _display_location and _located; analyzer passes that locate a
             diagnostic themselves (cross_module_diagnostics, cxx_wrapper_diagnostics,
             entry_options, acceptance/verdict_ledger).
    Expects: node: an IR node (carrying `.span`), an AST node (carrying the coordinates
             directly), or any other object.
    Returns: the four coordinates. From an IR node's `.span`: `start_line` (else `line`),
             `start_col`, `end_line`, `end_col`; from any other node: `line`, `col`,
             `end_line`, `end_col`. Each missing or falsy coordinate is 0.
    Mutates: nothing.
    Fails:   a node with no position yields zeros, which renders exactly as the point form
             did before.
    Errors:  never — a diagnostic must not fail while reporting a failure.

    The ONE place a diagnostic asks a node where it is. Every `_fire` helper grew its own
    `getattr(node, "line", 0)` and passed `col` as a literal 0; this replaces that with a
    single reader, so a node type that gains a span starts reporting one everywhere at once.
    """
    sp = getattr(node, "span", None)
    if sp is not None:
        return (
            getattr(sp, "start_line", 0) or getattr(sp, "line", 0) or 0,
            getattr(sp, "start_col", 0) or 0,
            getattr(sp, "end_line", 0) or 0,
            getattr(sp, "end_col", 0) or 0,
        )
    return (
        getattr(node, "line", 0) or 0,
        getattr(node, "col", 0) or 0,
        getattr(node, "end_line", 0) or 0,
        getattr(node, "end_col", 0) or 0,
    )


def file_of(node) -> str:
    """Does:    names the source file a node came from.
    When:    Compiler.report_error and report_warning, when the caller's `file` is empty and
             `at=` names a node; _located; driver/stage_guard (E9039) and
             driver/kernel_header_checks; analyzer passes that locate a diagnostic
             themselves (move_rhs_diagnostics, cross_module_diagnostics, …).
    Expects: node: an IR or AST node, or any other object.
    Returns: the IR `.span.file` when it is set, else the AST `source_file`, as a string;
             "" when neither exists.
    Mutates: nothing.
    Fails:   returns "" rather than raising when the node carries no file.
    Errors:  never.

    THE FIX FOR `at :4:5` (a location with no filename). Analyzer passes receive
    `src=_src(program)`, and `_src` returns the PROGRAM's `source_file`, which is EMPTY for
    the merged multi-file program its own docstring describes (`parse/driver._merge_programs`).
    So every diagnostic on a multi-file module reported a line and column against no file at
    all — precise and unnavigable. Each declaration knows its own file, so when the caller's
    `file` is empty the node can supply it.
    """
    sp = getattr(node, "span", None)
    if sp is not None:
        f = getattr(sp, "file", None)
        if f:
            return str(f)
    return str(getattr(node, "source_file", "") or "")


def _format_see(ref: Optional[str]) -> str:
    """Does:    formats a diagnostic's `constitution` reference for its `See:` line.
    When:    Compiler.report_error, report_warning and _print_finding, printing `See:`;
             driver/build_plan, filling a planned diagnostic's `see` field.
    Expects: ref: the catalog entry's `constitution` string, or None or "".
    Returns: `ENVZN_CONSTITUTION.md §I.K` for a Section address such as `I.K`; any other ref
             (a link to another document) exactly as written; "" for None or
             "".
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not ref:
        return ""
    if _SECTION_ADDR_RE.match(ref):
        return f"ENVZN_CONSTITUTION.md §{ref}"
    return ref


# ── Error infrastructure ──────────────────────────────────────────────────────


@dataclass
class LogEntry:
    timestamp: str
    compiler_version: str
    file: str
    line: int
    col: int
    error_code: int
    category: str
    question_id: str
    user_answer: str
    decision: str
    code_path: str

    def to_log_string(self) -> str:
        """Does:    renders this error entry as the block written to the build log.
        When:    BuildLogger.log, appending the entry to `.ev_build.log`.
        Expects: nothing; reads the entry's own fields.
        Returns: five lines joined by newlines, with no trailing newline: the
                 `[timestamp] [evc version] [file:line:col] [E<code>] [category]` header,
                 then indented `question-id`, `user-answer`, `decision` and `code-path` lines.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        lines = [
            f"[{self.timestamp}] [evc {self.compiler_version}] "
            f"[{self.file}:{self.line}:{self.col}] [E{self.error_code}] [{self.category}]",
            f"  question-id: {self.question_id}",
            f"  user-answer: {self.user_answer}",
            f"  decision: {self.decision}",
            f"  code-path: {self.code_path}",
        ]
        return "\n".join(lines)


@dataclass
class WarningEntry:
    timestamp: str
    compiler_version: str
    file: str
    line: int
    col: int
    warning_code: int
    category: str
    message: str
    user_response: str
    code_path: str

    def to_log_string(self) -> str:
        """Does:    renders this warning entry as the block written to the build log.
        When:    BuildLogger.log_warning, appending the entry to `.ev_build.log`.
        Expects: nothing; reads the entry's own fields.
        Returns: four lines joined by newlines, with no trailing newline: the
                 `[timestamp] [evc version] [file:line:col] [W<code>] [category]` header,
                 then indented `message`, `user-response` and `code-path` lines.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        lines = [
            f"[{self.timestamp}] [evc {self.compiler_version}] "
            f"[{self.file}:{self.line}:{self.col}] [W{self.warning_code}] [{self.category}]",
            f"  message: {self.message}",
            f"  user-response: {self.user_response}",
            f"  code-path: {self.code_path}",
        ]
        return "\n".join(lines)


class ErrorCatalog:
    """Lookup facade over an `{int: ErrorMessage}` dict."""

    def __init__(self, messages: dict[int, ErrorMessage]):
        """Does:    wraps a code-to-ErrorMessage dict for lookup.
        When:    Compiler.__init__, once for ERROR_MESSAGES and once for WARNING_MESSAGES.
        Expects: messages: the catalog dict, keyed by the number without its E or W.
        Returns: nothing.
        Mutates: self._m, which holds the dict itself, not a copy: an entry added to the dict
                 later is visible through the catalog.
        Fails:   never.
        Errors:  never.
        """
        self._m = messages

    def get(self, code: int) -> Optional[ErrorMessage]:
        """Does:    looks up a code's catalog entry.
        When:    Compiler.report_error, report_warning, _log_answer and _log_warning, and
                 DiagnosticCollector's two reporters, before anything is reported.
        Expects: code: the number without its E or W.
        Returns: the ErrorMessage, or None when the catalog has no such code.
        Mutates: nothing.
        Fails:   returns None for an unknown code; every caller then reports nothing.
        Errors:  never.
        """
        return self._m.get(code)

    def has(self, code: int) -> bool:
        """Does:    tests whether a code is in the catalog.
        When:    no caller in the compiler or its tests; part of the lookup surface.
        Expects: code: the number without its E or W.
        Returns: True when the code is present, else False.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return code in self._m

    def count(self) -> int:
        """Does:    counts the catalog's entries.
        When:    no caller in the compiler or its tests; part of the lookup surface.
        Expects: nothing.
        Returns: the number of entries.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return len(self._m)


class BuildLogger:
    """File-backed writer for `.ev_build.log`: each build starts a fresh log in its own
    `build/` folder (`start_build`), then appends one entry per answered error or warning."""

    def __init__(self, log_path: str = ".ev_build.log", version: str = "v2.0.0"):
        """Does:    sets up a logger for `log_path` without touching the file.
        When:    Compiler.__init__, which passes `version=Compiler.VERSION`.
        Expects: log_path: the log file; `.ev_build.log` in the working directory by default.
                 version: the compiler version for the header line.
        Returns: nothing.
        Mutates: sets log_path and version, and empty `entries` and `warnings` lists, on self.
        Fails:   never.
        Errors:  never.

        The file is created by the first write, not here.
        """
        self.log_path = log_path
        self.version = version
        self.entries: list[LogEntry] = []
        self.warnings: list[WarningEntry] = []

    def start_build(self, log_path: "str | Path", module_name: str = "") -> None:
        """Does:    points the logger at a build's own log file and starts it afresh.
        When:    driver/module_build.compile_module (`<module>/build/.ev_build.log`) and
                 driver/single_file.compile_file (`<file's folder>/build/<stem>.ev_build.log`), at
                 the start of a build.
        Expects: log_path: the build's log file. module_name: the module or file stem.
        Returns: nothing.
        Mutates: sets self.log_path; creates the file's folder; truncates the file through
                 write_header.
        Fails:   never.
        Errors:  OSError when the folder or the file cannot be written.

        One log per build, holding only that build: a log appended to forever grew without
        bound at whatever folder evc ran from, and `--from-log` replays one build anyway.
        """
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        self.log_path = str(log_path)
        self.write_header(module_name)

    def write_header(self, module_name: str = "") -> None:
        """Does:    truncates the log file and writes the build-header preamble.
        When:    start_build, at the start of each build.
        Expects: module_name: the module for the `# Module:` line, or "".
        Returns: nothing.
        Mutates: overwrites the file at self.log_path with four `#` lines (log format version,
                 module, UTC timestamp, compiler version) and a blank line.
        Fails:   never.
        Errors:  OSError when the file cannot be opened for writing.
        """
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        with open(self.log_path, "w") as f:
            f.write("# Envzn Compiler Build Log — version 1.0\n")
            f.write(f"# Module: {module_name}\n")
            f.write(f"# Timestamp: {ts}\n")
            f.write(f"# Compiler: {self.version}\n\n")

    def log(self, entry: LogEntry) -> None:
        """Does:    records an error entry in memory and appends it to the log file.
        When:    Compiler._log_answer, after an error's answer is used.
        Expects: entry: a LogEntry.
        Returns: nothing.
        Mutates: appends to self.entries; appends the entry's text and a blank line to the file
                 at self.log_path, creating the file if it is absent.
        Fails:   never.
        Errors:  OSError when the file cannot be opened; the entry is already in memory.
        """
        self.entries.append(entry)
        with open(self.log_path, "a") as f:
            f.write(entry.to_log_string() + "\n\n")

    def log_warning(self, entry: WarningEntry) -> None:
        """Does:    records a warning entry in memory and appends it to the log file.
        When:    Compiler._log_warning, for each warning reported.
        Expects: entry: a WarningEntry.
        Returns: nothing.
        Mutates: appends to self.warnings; appends the entry's text and a blank line to the
                 file at self.log_path, creating the file if it is absent.
        Fails:   never.
        Errors:  OSError when the file cannot be opened; the entry is already in memory.
        """
        self.warnings.append(entry)
        with open(self.log_path, "a") as f:
            f.write(entry.to_log_string() + "\n\n")

    def load_from_file(self, log_path: Optional[str] = None) -> dict[str, str]:
        """Does:    reads the answers a previous build recorded, for `--from-log` replay.
        When:    Compiler.__init__, when `from_log` names an existing file.
        Expects: log_path: the log to read; None or "" reads self.log_path.
        Returns: `{location: answer}`: each `user-answer:` line keyed by the `file:line:col`
                 of the nearest bracketed header line above it, the answer being the text
                 after the line's last colon. A later entry for the same location wins. Empty
                 when the file does not exist.
        Mutates: nothing.
        Fails:   a missing file yields an empty dict; a `user-answer:` line with no located
                 header above it is skipped.
        Errors:  OSError when the file exists but cannot be read.
        """
        path = log_path or self.log_path
        answers: dict[str, str] = {}
        if not Path(path).exists():
            return answers
        with open(path) as f:
            current_loc = None
            for line in f:
                if line.startswith("["):
                    m = re.search(r"\[([^]]*:\d+:\d+)\]", line)
                    if m:
                        current_loc = m.group(1)
                elif line.strip().startswith("user-answer:") and current_loc:
                    answers[current_loc] = line.split(":")[-1].strip()
        return answers


def load_evrc(config_path: str = ".evrc") -> dict[str, str]:
    """Does:    reads a `.evrc` config file of pre-answers into `{location: pre-answer}`.
    When:    Compiler.__init__, when `config_path` exists.
    Expects: config_path: the file; `.evrc` in the working directory by default.
    Returns: one entry per line holding `=`, split at the first `=` with both sides
             stripped; the key is matched against a diagnostic's `file:line:col`. Empty
             when the file is absent.
    Mutates: nothing.
    Fails:   blank lines, `#` comments, `[section]` headers and lines without `=` are
             skipped; a missing file yields an empty dict.
    Errors:  OSError when the file exists but cannot be read.
    """
    config: dict[str, str] = {}
    if not Path(config_path).exists():
        return config
    with open(config_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("["):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                config[k.strip()] = v.strip()
    return config


# ── Multi-error recovery sentinel ─────────────────────────────────────────────
#
# Raised by `Compiler.report_fatal` (and the exit-paths in `report_error`)
# when the per-compilation error count is still below `Compiler.max_errors`.
# The nearest catch boundary in the parser / analyzer (class-member loop,
# statement loop, top-level program loop) absorbs it, skips ahead to a
# sync point, and continues — so the next error surfaces instead of the
# process exiting on the first one.
#
# Caught only by the parser / analyzer's outer dispatchers; a `RecoverableError`
# that propagates out of the compilation pipeline lands in the entry script
# and surfaces as a normal abort — equivalent to single-error behaviour for
# the truly-fatal cases where no catch boundary intervenes.
class RecoverableError(Exception):
    """Sentinel for the parser / analyzer multi-error skip-ahead path."""

    def __init__(self, code: int, file: str, line: int, col: int):
        """Does:    builds the skip-ahead exception for one error, with the message
                 `E<code> at file:line:col`.
        When:    Compiler._count_and_stop_or_recover below the error cap; Compiler.report_error
                 and report_fatal in lint mode; DiagnosticCollector.report_error; test stubs
                 that stand in for the CES engine.
        Expects: code: the error number without its E. file, line, col: where it was reported.
        Returns: nothing.
        Mutates: sets code, file, line and col on self.
        Fails:   never.
        Errors:  never.
        """
        super().__init__(f"E{code} at {file}:{line}:{col}")
        self.code = code
        self.file = file
        self.line = line
        self.col = col


# The COMPILER'S OWN invariants — not a user-facing diagnostic and never a
# catalog code. Raise this when the compiler catches itself in an impossible
# state (a duplicate pass name, a pass whose declared inputs no earlier pass
# produces): no `.ev` program can cause it, so there is nothing to teach the
# developer and no remedy to offer. It exists to make that distinction
# MACHINE-READABLE. `run_diagnostic_protocol.sh` asks "does every user-facing
# failure carry a code?", and a bare `ValueError` cannot answer, because in
# this codebase `ValueError` means both "the developer wrote something wrong"
# and "the compiler is broken". Naming the second frees the first to be
# checked.
class CompilerInvariantError(Exception):
    """A compiler-internal invariant failed — a compiler bug, not user error."""

    # The AST or IR node the invariant failed at, when the raiser knows it, so the
    # stage guard's E9039 names that line rather than `:0:0` (driver/stage_guard.py).
    node: object = None


# ── Lint mode ─────────────────────────────────────────────────────────────────
#
# `envzn lint` reuses the analyzer's diagnostic chokepoint (report_error /
# report_warning / report_fatal) as a collecting sink. Lint behaviour is gated
# entirely on `Compiler.lint_mode`; when it is False every report method behaves
# exactly as in a normal build (so `run_golden.sh` stays byte-identical).
@dataclass
class Finding:
    """One collected lint finding. `severity` is the EFFECTIVE user-facing
    severity (`info`/`warn`/`error`) after config overrides and `--strict` —
    not the catalog's internal string. `kind` is the code letter (`E`/`W`)."""

    code: int
    severity: str
    kind: str
    file: str
    line: int
    col: int
    message: str


class LintBudgetExceeded(Exception):
    """Raised by the lint sink once collected findings reach `--max-issues`.
    Caught by the module driver's lint gate to stop analysis and print the
    truncated summary. Distinct from `RecoverableError` (in-pass skip-ahead) so
    it propagates *past* the pass-registry recovery boundary up to the gate."""

    pass


# ── Compiler class ────────────────────────────────────────────────────────────


class Compiler:
    """Holds CES state for one compilation run. Set _ces before parsing."""

    # The compiler's component version (bin/compiler.version), shown in every
    # CES log line. It was the literal "v2.0.0", a second copy that disagreed
    # with version.py.
    VERSION = COMPILER_VERSION

    def __init__(
        self,
        interactive: bool = True,
        from_log: Optional[str] = None,
        non_interactive: bool = False,
        config_path: str = ".evrc",
        quiet_warnings: bool = False,
        max_errors: int = 20,
        lint_mode: bool = False,
        strict: bool = False,
        lint_strict: bool = False,
        strict_templates: bool = False,
        max_issues: int = 20,
        diagnostics: str = "text",
        severity_overrides: Optional[dict[int, str]] = None,
    ):
        """Does:    builds the CES state for one compilation run: flags, catalogs, the build
                 logger, and the replay and `.evrc` answers.
        When:    the `evc` entry script at startup, which stores it as `ces._ces`;
                 DiagnosticCollector.__init__; tests that build their own engine.
        Expects: interactive, non_interactive: the prompt mode. from_log: a build log to
                 replay, or None. config_path: the `.evrc` file. quiet_warnings: `--quiet`.
                 max_errors: the error cap. lint_mode, strict, lint_strict, strict_templates,
                 max_issues: the lint and template flags. diagnostics: "text" or "json".
                 severity_overrides: per-code lint severities, or None.
        Returns: nothing.
        Mutates: self only: the flags above, zeroed counters, empty finding lists,
                 `rich_diagnostics` = True, the two ErrorCatalogs and a BuildLogger.
        Fails:   `max_errors` is clamped to [1, 99] and `max_issues` to at least 1; a
                 `from_log` or `config_path` that does not exist loads no answers.
        Errors:  none of its own; an OSError reading either answer file propagates.

        The cap is 20, not 9: a width migration surfaces errors in BATCHES —
        one edit to a shared signature lights up every caller — and stopping at 9 turns one pass
        over the corpus into three. Seeing twenty at a time is the difference between fixing a
        file and fixing a file per run.

        Lint mode (`lint_mode=True`, set only by the `--lint` front door) turns the report
        methods into a collecting sink: findings accumulate in `self.findings` rather than
        printing-and-exiting, honour per-code `severity_overrides` (from the manifest `lint`
        block), promote warn/info → error under `strict`, and stop at `max_issues`. When
        `lint_mode` is False these fields are inert and build behaviour is unchanged.
        """
        self.is_interactive = interactive
        self.is_non_interactive = non_interactive
        self.from_log = from_log
        self.config_path = config_path
        # --quiet: suppress info-severity W-code prints AND the long-form
        # warning prompt text. Errors still print. Warning answers still
        # come from .evrc / log replay (no terminal interaction added).
        self.quiet_warnings = quiet_warnings
        # Multi-error reporting. The parser /
        # analyzer report each error as encountered (printed to stderr —
        # no buffering or accumulation); the count tracks how many have
        # fired. When the count reaches `max_errors`, the next
        # `report_fatal` / `report_error` exits the process; below the
        # cap, hard-error calls raise `RecoverableError` so the nearest
        # parser / analyzer catch boundary can skip past the broken
        # site and surface the next error. 1 reproduces the legacy
        # stop-on-first-error behaviour.
        self.max_errors = max(1, min(99, max_errors))
        self.error_count = 0
        # ── Lint-mode state (inert unless lint_mode) ─────────────────────────
        self.lint_mode = lint_mode
        self.strict = strict
        # `--lint-strict` widens which advisories RUN; `--strict` (above) changes
        # how loudly they land. Orthogonal on purpose — see STRICT_ONLY_WARNINGS.
        self.lint_strict = lint_strict
        # `--strict-templates`: also check this module's templates over stand-in
        # types. Opt-in — it re-analyzes the module.
        self.strict_templates = strict_templates
        self.max_issues = max(1, max_issues)
        # "text" | "json" — the structured-output channel.
        # Collected BESIDE the text render; never replaces it.
        self.diagnostics = diagnostics
        self.json_findings: list = []
        # The source frame, ON by default. It is additive: a frame
        # is drawn only when the source is readable AND the column is known, so
        # a diagnostic that cannot draw one prints exactly what it printed
        # before. `--no-source-frame` restores the bare form for a terminal that
        # cannot render the box glyphs, and for bisecting a render change.
        self.rich_diagnostics = True
        self.severity_overrides: dict[int, str] = severity_overrides or {}
        self.findings: list[Finding] = []
        self.issue_count = 0
        self.lint_truncated = False
        self.error_catalog = ErrorCatalog(ERROR_MESSAGES)
        self.warning_catalog = ErrorCatalog(WARNING_MESSAGES)
        self.logger = BuildLogger(version=self.VERSION)
        self.log_answers: dict[str, str] = {}
        self.config_answers: dict[str, str] = {}
        if from_log and Path(from_log).exists():
            self.log_answers = self.logger.load_from_file(from_log)
        if Path(config_path).exists():
            self.config_answers = load_evrc(config_path)

    # ── error reporting ────────────────────────────────────────────────────────

    def report_error(
        self,
        code: int,
        file: str,
        line: int,
        col: int = 0,
        stop_compilation: bool = True,
        detail: Optional[str] = None,
        situation: Optional[str] = None,
        at=None,
        fix=None,
    ) -> Optional[str]:
        """Does:    reports error E<code> at a location: answers it from replay, `.evrc` or a
                 prompt, or prints its teaching block, then stops or recovers.
        When:    every error fire site in parse/, analyze/, verify/ and driver/, through
                 `ces._ces` or `ces.active()`; report_fatal, for every fatal.
        Expects: code: an error number without its E. file, line, col: the location; explicit
                 values win, and `at` fills a missing column (and line and file).
                 stop_compilation: whether this error ends the current pass. detail: the
                 per-site context line, or None. situation: a key in the code's `situations`
                 family, or None. at: the node the error is about, or None. fix: a FixIt (read
                 duck-typed), or None.
        Returns: the answer (A / B / C / X, or whatever the log or `.evrc` holds) when one was
                 replayed, pre-answered or prompted for; otherwise None.
        Mutates: self.error_count; the lint findings in lint mode; json_findings under
                 `--diagnostics=json`; the build log, when an answer is used. Prints the error
                 block to stderr.
        Fails:   an unknown code returns None and reports nothing. With stop_compilation False
                 the error is printed and counted (non-interactive) or only printed
                 (interactive), and None is returned.
        Errors:  RecoverableError when stop_compilation is set and the count is below
                 max_errors (in lint mode, at any count); SystemExit(1) at the cap, and under
                 `--from-log` for any error whose location the log does not answer.
                 LintBudgetExceeded in lint mode at `--max-issues`.

        `detail` is optional dynamic context printed on its own indented line beneath `at
        <location>` — used by diagnostics whose static catalog message needs a per-site specific
        (e.g. the concrete types involved and where a prior declaration lives). The catalog
        message stays the stable prose; `detail` carries only the variable part.
        """
        error = self.error_catalog.get(code)
        if not error:
            return None

        # Lint mode: collect rather than print-and-exit. An E-code still raises
        # RecoverableError (skip-ahead) below the cap so the analyzer recovers
        # exactly as in a build; it never prompts or hard-exits.
        if self.lint_mode:
            self._lint_collect(code, error, "E", file, line, col, situation, detail, at, fix)
            if stop_compilation:
                raise RecoverableError(code, file, line, col)
            return None

        # `at=` supplies the position from a node, so call sites need not pass `col`
        # as a literal 0. Explicit line/col still win, so a site that already
        # computes a precise position is untouched.
        if at is not None and not col:
            _l, _c, _el, _ec = span_of(at)
            line = line or _l
            col = _c
            file = file or file_of(at)  # see file_of
        location = f"{file}:{line}:{col}"

        # Replay mode
        if self.from_log:
            if location in self.log_answers:
                ans = self.log_answers[location]
                self._log_answer(code, file, line, col, ans, "log")
                return ans
            else:
                print(f"\nerror [E{code}]: New ambiguity in --from-log mode at {location}")
                print(f"  {error.message}")
                print("  Run with --interactive to resolve, or add answer to .evrc")
                sys.exit(1)

        # Config answers
        if location in self.config_answers:
            ans = self.config_answers[location]
            self._log_answer(code, file, line, col, ans, "config")
            return ans

        # Display error — teaching layout: code · analysis-id · situation · 4 parts.
        # The situation-specific message specializes the generic `message` when a
        # situation key is supplied and present in this code's `situations` family.
        sel_msg = error.situations.get(situation, error.message) if situation else error.message
        print(f"\nerror [E{code}] {error.category}: {sel_msg}", file=sys.stderr)
        # The source frame, when one can be drawn. It goes BESIDE
        # `at {location}`, never instead of it: `location` is the replay key for
        # `--from-log` / `.evrc`, so the point string must keep appearing
        # verbatim. `_frame_rows` returns [] whenever the source is unavailable
        # or the column is unknown, so this is additive by construction.
        self._json_collect(
            code, error, "E", file, line, col, sel_msg, situation, detail, at, fix=fix
        )
        for _row in self._frame_rows(file, line, col, at):
            print(_row, file=sys.stderr)
        print(
            self._location_line(file, line, col, at, getattr(error, "scope", "source")),
            file=sys.stderr,
        )
        if situation:
            print(f"  situation: {situation}", file=sys.stderr)
        if detail:
            print(f"  {detail}", file=sys.stderr)
        if error.example:
            print(f"\n  Example:    {error.example}", file=sys.stderr)
        self._render_remedy(error, file=sys.stderr, fix=fix)
        if error.constitution:
            print(f"  See: {_format_see(error.constitution)}", file=sys.stderr)

        # Non-interactive
        if self.is_non_interactive:
            # No ".evrc / --interactive" hint line here. Printed after EVERY error
            # in non-interactive mode — which is every build — a run with a dozen
            # diagnostics would carry a dozen copies of the same advice, doubling
            # the output a developer has to read past to reach the next real
            # error. The advice is discoverable where it belongs (`--help`, the
            # build documentation) rather than repeated once per failure.
            #
            # PURELY PRESENTATIONAL: the `.evrc` pre-answer mechanism and
            # `--from-log` replay are untouched — they key on the `at {location}`
            # point string printed above, which still appears verbatim. The
            # control flow below (stop-or-recover, the error count that makes the
            # build fail) is unchanged.
            if stop_compilation:
                self._count_and_stop_or_recover(code, file, line, col)
            # Non-fatal (stop_compilation=False): register the error so the build
            # still fails, but do NOT raise RecoverableError — parsing/analysis
            # continues, so EVERY such violation surfaces in one compile. This
            # matches the interactive path, which already falls through here
            # without raising. (Previously this branch always raised, ignoring
            # stop_compilation — so only a skip-ahead subset of non-fatal errors
            # surfaced per compile.)
            self.error_count += 1
            return None

        # Interactive prompt
        if error.prompt and self.is_interactive:
            resp = self._prompt(error.prompt)
            self._log_answer(code, file, line, col, resp, "user")
            return resp

        if stop_compilation:
            self._count_and_stop_or_recover(code, file, line, col)
        return None

    def _count_and_stop_or_recover(self, code: int, file: str, line: int, col: int) -> NoReturn:
        """Does:    counts one error, then exits at the `--max-errors` cap or recovers below it.
        When:    report_error, for an error that stops compilation; report_fatal, when
                 report_error returned instead of stopping.
        Expects: code: the error number. file, line, col: its location, carried on the
                 exception.
        Returns: never returns.
        Mutates: self.error_count, raised by one.
        Fails:   never.
        Errors:  SystemExit(1) when the count reaches max_errors, after a one-line
                 `[stopping — reached --max-errors cap of N]` on stderr; otherwise
                 RecoverableError, so the nearest parser / analyzer catch boundary skips ahead
                 and surfaces the next error.

        `max_errors == 1` reproduces the legacy stop-on-first-error behaviour exactly: the first
        call here exits the process.
        """
        self.error_count += 1
        if self.error_count >= self.max_errors:
            print(f"\n[stopping — reached --max-errors cap of {self.max_errors}]", file=sys.stderr)
            sys.exit(1)
        raise RecoverableError(code, file, line, col)

    def _json_collect(
        self,
        code,
        entry,
        kind,
        file,
        line,
        col,
        message,
        situation,
        detail,
        at=None,
        severity: Optional[str] = None,
        fix=None,
    ) -> None:
        """Does:    records one diagnostic for `--diagnostics=json`.
        When:    report_error and report_warning, beside their text render; _lint_collect, for
                 each lint finding it keeps.
        Expects: code: the number. entry: its catalog ErrorMessage. kind: "E" or "W". file,
                 line, col: the location. message: the selected message text. situation,
                 detail: as the reporter received them. at: the node, for its end coordinates,
                 or None. severity: the effective severity, or None to resolve it from the
                 entry. fix: a FixIt, or None.
        Returns: nothing.
        Mutates: appends one record to self.json_findings.
        Fails:   does nothing unless `self.diagnostics` is "json"; any exception while building
                 the record drops it silently — never fail while reporting a failure.
        Errors:  never.

        Collected BESIDE the text render, never instead of it: golden, the battery and negatives
        all read the text stream, so the JSON path must not change a single character of it.
        """
        if self.diagnostics != "json":
            return
        try:
            from compiler.common.diagnostic_json import record

            el, ec = 0, 0
            if at is not None:
                _l, _c, el, ec = span_of(at)
            self.json_findings.append(
                record(
                    code=code,
                    kind=kind,
                    severity=severity
                    or self._effective_severity(code, getattr(entry, "severity", "error")),
                    path=file,
                    line=line,
                    col=col,
                    end_line=el,
                    end_col=ec,
                    message=message,
                    entry=entry,
                    situation=situation,
                    detail=detail,
                    fix=fix,
                )
            )
        except Exception:
            pass  # never fail while reporting a failure

    def dump_json_diagnostics(self, out) -> None:
        """Does:    writes every collected JSON diagnostic to `out` as one document.
        When:    the `evc` entry script at exit under `--diagnostics=json`, to the
                 `--diagnostics-out` file or to stderr.
        Expects: out: a writable text stream.
        Returns: nothing.
        Mutates: writes to `out`.
        Fails:   never.
        Errors:  none of its own; an error from diagnostic_json.dump propagates (the entry
                 script swallows it).
        """
        from compiler.common.diagnostic_json import dump

        dump(self.json_findings, out)

    # ── source frame + range-aware display location ──────────────────────────
    def _frame_rows(self, file: str, line: int, col: int, at=None) -> list:
        """Does:    draws the rustc-style source frame under a diagnostic.
        When:    report_error and report_warning, just above the location line.
        Expects: file, line, col: the location. at: the node, for its end coordinates, or None.
        Returns: the frame's rows; [] when `rich_diagnostics` is off, the column is 0, or the
                 frame cannot be drawn.
        Mutates: nothing.
        Fails:   any exception drawing the frame returns [] — a diagnostic must never fail while
                 reporting.
        Errors:  never.

        Gated on `self.rich_diagnostics`, which __init__ sets ON and
        `--no-source-frame` turns off. Golden, the battery and negatives all read this stream,
        so a reskin is not something to switch on silently.
        """
        if not getattr(self, "rich_diagnostics", False) or not col:
            return []
        try:
            from compiler.common.diagnostic_render import frame

            el, ec = 0, 0
            if at is not None:
                _l, _c, el, ec = span_of(at)
            return frame(file, line, col, el, ec)
        except Exception:
            return []  # a diagnostic must never fail while reporting

    def _location_line(self, file: str, line: int, col: int, at=None, scope: str = "source") -> str:
        """Does:    builds the location line under a diagnostic, in one of TWO formats.
        When:    report_error, report_warning and _print_finding.
        Expects: file, line, col: the location. at: the node, for a range, or None. scope: the
                 code's declared `ErrorMessage.scope`, "source" or "resource".
        Returns: `  in <file>` for a "resource" scope; otherwise `  at <location>`, where
                 _display_location supplies the location (a range when one is known).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        There are two classes of diagnostic and they do not want the same shape. A SOURCE
        diagnostic is about a token: it has a line, a column, usually a range, and spans exist
        to draw a caret under it. A RESOURCE diagnostic is about a file, folder or tool that
        is ABSENT or unreadable — no manifest in this folder, no `clang++` on PATH — and there is
        no token to point at because there is no text.

        Rendering the second class in the first's format produced `at /path/to/folder:0:0`: a
        line and column that do not exist, stated with the same confidence as a real one, and `0`
        is not even a valid position in a 1-based scheme. So a missing position now renders as
        `in <path>`, which claims exactly what is known and no more.

        The class is DECLARED on the code (`ErrorMessage.scope`), not inferred from the
        coordinates. Inferring it from `line == 0` was the first cut and was wrong: ~84 fire sites
        pass a hardcoded 0 today and most are ordinary SOURCE diagnostics that merely owe a span,
        so the `in <path>` format would have spread across the whole spans debt and made it
        read as intentional. A source code with no span still renders `:0:0` — which looks
        broken, because it is.
        """
        if scope == "resource":
            return f"  in {file}"
        return f"  at {self._display_location(file, line, col, at)}"

    def _display_location(self, file: str, line: int, col: int, at=None) -> str:
        """Does:    formats the human-facing location — a RANGE when one is known.
        When:    _location_line, for a "source" diagnostic.
        Expects: file, line, col: the location. at: the node, for its end coordinates, or None.
        Returns: diagnostic_render.display_location's text for the start and the node's end;
                 the plain `file:line:col` when that raises.
        Mutates: nothing.
        Fails:   falls back to `file:line:col` on any exception.
        Errors:  never.

        Separate from `location` by design: that string is the KEY for replay and
        `.evrc` answers, and widening it would invalidate every stored answer. This one is
        display only.
        """
        try:
            from compiler.common.diagnostic_render import display_location

            el, ec = 0, 0
            if at is not None:
                _l, _c, el, ec = span_of(at)
            return display_location(file, line, col, el, ec)
        except Exception:
            return f"{file}:{line}:{col}"

    def _render_remedy(self, entry, file, fix=None) -> None:
        """Does:    prints a diagnostic's remedy: a numbered `Corrected:` list or the single
                 `Corrected:` fix, then the concrete `help:` edit when one is given.
        When:    report_error (to stderr), report_warning and _print_finding (to stdout).
        Expects: entry: the catalog ErrorMessage. file: the stream to print to. fix: a FixIt,
                 read duck-typed (`title`, `replacement`), or None.
        Returns: nothing.
        Mutates: writes to `file`.
        Fails:   prints no `Corrected:` line when the entry has neither `options` nor
                 `corrected`.
        Errors:  never.

        One render for errors AND warnings, which kills the historical `Corrected:` /
        `Suggested:` drift — one contract.
        """
        if getattr(entry, "options", ()):
            print("  Corrected:", file=file)
            for i, opt in enumerate(entry.options, 1):
                print(f"    {i}. {opt}", file=file)
        elif entry.corrected:
            print(f"  Corrected:  {entry.corrected}", file=file)
        # The CONCRETE edit, beneath the prose exemplar. `Corrected:`
        # teaches the shape; `help:` is the literal text to apply at this site.
        # Duck-typed rather than importing FixIt: `ces` is imported by nearly every
        # module and `evir.nodes` must not become a dependency of it.
        if fix is not None:
            what = getattr(fix, "title", "") or "replace with"
            rep = getattr(fix, "replacement", "")
            print(f"  help: {what} `{rep}`" if rep else f"  help: {what}", file=file)

    # ── lint sink (active only when self.lint_mode) ─────────────────────────────

    def _effective_severity(self, code: int, base_severity: str) -> str:
        """Does:    resolves the user-facing severity of a code after manifest overrides and
                 `--strict`.
        When:    _lint_collect; _json_collect, when no severity is given.
        Expects: code: the number. base_severity: the catalog entry's severity string.
        Returns: "off", "info", "warn" or "error": the base mapped by normalize_severity, an
                 override among those four replacing it; "off" stays "off"; under `strict`
                 "warn" and "info" become "error".
        Mutates: nothing.
        Fails:   an override outside the four values is ignored.
        Errors:  never.

        `--strict` never resurrects an `off` code: config wins.
        """
        eff = normalize_severity(base_severity)
        override = self.severity_overrides.get(code)
        if override in ("off", "info", "warn", "error"):
            eff = override
        if eff == "off":
            return "off"
        if self.strict and eff in ("warn", "info"):
            eff = "error"
        return eff

    def _lint_collect(
        self,
        code: int,
        entry: ErrorMessage,
        kind: str,
        file: str,
        line: int,
        col: int,
        situation: Optional[str],
        detail: Optional[str],
        at=None,
        fix=None,
    ) -> None:
        """Does:    collects one diagnostic as a lint Finding and prints its compact block.
        When:    report_error and report_warning, in lint mode.
        Expects: code, kind ("E" or "W"), file, line, col, situation, detail, at, fix: as the
                 reporter received them. entry: the code's catalog ErrorMessage.
        Returns: nothing.
        Mutates: appends to self.findings; raises self.issue_count by one; sets
                 self.lint_truncated at the cap; json_findings under `--diagnostics=json`.
                 Prints to stdout.
        Fails:   does nothing for a code whose effective severity is "off".
        Errors:  LintBudgetExceeded once issue_count reaches max_issues, after the finding that
                 reached the cap is recorded and printed.
        """
        eff = self._effective_severity(code, entry.severity)
        if eff == "off":
            return
        sel_msg = entry.situations.get(situation, entry.message) if situation else entry.message
        self.findings.append(Finding(code, eff, kind, file, line, col, sel_msg))
        # Lint mode is the OTHER path into the JSON channel, and
        # it bypasses both reporters' render blocks entirely. Collecting here
        # rather than at the two call sites keeps the budget semantics: a
        # finding that is suppressed (`off`) or beyond `--max-issues` is absent
        # from the JSON exactly as it is absent from the text.
        self._json_collect(
            code,
            entry,
            kind,
            file,
            line,
            col,
            sel_msg,
            situation,
            detail,
            at,
            severity=eff,
            fix=fix,
        )
        self._print_finding(
            eff, kind, code, entry, file, line, col, sel_msg, situation, detail, fix
        )
        self.issue_count += 1
        if self.issue_count >= self.max_issues:
            self.lint_truncated = True
            raise LintBudgetExceeded()

    def _print_finding(
        self,
        eff: str,
        kind: str,
        code: int,
        entry: ErrorMessage,
        file: str,
        line: int,
        col: int,
        sel_msg: str,
        situation: Optional[str],
        detail: Optional[str],
        fix=None,
    ) -> None:
        """Does:    prints one lint finding to stdout, compact: label, code, message,
                 location, detail, remedy, `See:`.
        When:    _lint_collect, for each finding it keeps.
        Expects: eff: the effective severity, "error", "warn" or "info". kind: "E" or "W".
                 code, entry, file, line, col: the finding. sel_msg: the selected message.
                 situation: accepted, not printed. detail: printed on its own line when set.
                 fix: a FixIt, or None.
        Returns: nothing.
        Mutates: writes to stdout.
        Fails:   never.
        Errors:  KeyError when `eff` is "off" or unknown; _lint_collect never passes one.
        """
        label = {"error": "error", "warn": "warning", "info": "info"}[eff]
        print(f"\n{label} [{kind}{code}] {entry.category}: {sel_msg}")
        print(self._location_line(file, line, col, scope=getattr(entry, "scope", "source")))
        if detail:
            print(f"  {detail}")
        self._render_remedy(entry, file=sys.stdout, fix=fix)
        if entry.constitution:
            print(f"  See: {_format_see(entry.constitution)}")

    def print_lint_summary(self) -> int:
        """Does:    prints the lint run's summary and chooses the process exit code.
        When:    analyze/driver, at the end of a lint analysis; the `evc` entry script, when
                 LintBudgetExceeded escapes before that.
        Expects: nothing.
        Returns: 0 when no finding is error-severity, else 1 — so `--strict`, which makes
                 warnings error-severity, gates on every finding.
        Mutates: writes to stdout.
        Fails:   never.
        Errors:  never.
        """
        n = len(self.findings)
        errs = sum(1 for f in self.findings if f.severity == "error")
        warns = sum(1 for f in self.findings if f.severity == "warn")
        infos = sum(1 for f in self.findings if f.severity == "info")
        if n == 0:
            print("\nlint: no issues found")
            return 0
        if self.lint_truncated:
            print(
                f"\nlint: stopped at --max-issues cap of {self.max_issues} "
                f"— more issues may exist (raise --max-issues to see them)"
            )
        print(
            f"\nlint summary: {n} issue{'' if n == 1 else 's'} "
            f"— {errs} error, {warns} warning, {infos} info"
        )
        return 1 if errs > 0 else 0

    def report_fatal(
        self,
        code: int,
        file: str,
        line: int,
        col: int = 0,
        detail: Optional[str] = None,
        situation: Optional[str] = None,
        at=None,
        fix=None,
    ) -> NoReturn:
        """Does:    reports a non-ambiguity error and never returns.
        When:    the dominant fire-site form: most diagnostics in parse/, analyze/, verify/ and
                 driver/, through `ces._ces` or `ces.active()`.
        Expects: code, file, line, col, detail, situation, at, fix: as for report_error, which
                 receives them all with stop_compilation set.
        Returns: never returns.
        Mutates: as report_error does.
        Fails:   never quietly: when report_error returns (an unknown code, or a `.evrc`,
                 `--from-log` or prompted answer), it prints `fatal compiler stop at ...` and a
                 note to stderr, then still counts and stops or recovers.
        Errors:  RecoverableError below the error cap (in lint mode, at any count);
                 SystemExit(1) at the cap and on a `--from-log` miss; LintBudgetExceeded in
                 lint mode at `--max-issues`.

        Use it for hard errors whose catalog entry has no `prompt` field (the dominant case).
        For ambiguities (codes with a prompt) — or any code a user may skip via `.evrc` — call
        report_error directly and branch on the response, since `.evrc` answers do NOT bypass a
        fatal call. `detail` is printed beneath the location line; `situation` selects the
        teaching situation-message from the code's `situations` family.
        """
        # Lint mode: a fatal is just an error finding. Collect via report_error
        # (which recovers below the cap) and never hard-exit; if its lint path
        # returned (code suppressed/downgraded by config) recover anyway, since
        # the site is still malformed. Keeps this method non-returning.
        if self.lint_mode:
            self.report_error(
                code,
                file,
                line,
                col,
                stop_compilation=True,
                detail=detail,
                situation=situation,
                at=at,
                fix=fix,
            )
            raise RecoverableError(code, file, line, col)
        # Forward `at=` so a fatal keeps the node's column: report_fatal is 79% of
        # all reporter calls, so dropping `at` here would silently turn every
        # fatal back into a point.
        self.report_error(
            code,
            file,
            line,
            col,
            stop_compilation=True,
            detail=detail,
            situation=situation,
            at=at,
            fix=fix,
        )
        # report_error counts and either raises RecoverableError (when
        # under the max-errors cap) or sys.exits. If we reach here,
        # either the code is missing from the catalog OR a pre-supplied
        # answer (`.evrc` / `--from-log`) silenced the print. Either way
        # a fatal call means stop — but never silently. Print why, then
        # route through the same count-and-recover gate so the multi-
        # error flow still applies.
        print(f"\nerror [E{code}]: fatal compiler stop at {file}:{line}:{col}", file=sys.stderr)
        print(
            "  (this code was routed through report_fatal; .evrc answers "
            "are logged but do not bypass fatal codes — either remove the "
            ".evrc entry or fix the source)",
            file=sys.stderr,
        )
        self._count_and_stop_or_recover(code, file, line, col)

    # ── warning reporting ──────────────────────────────────────────────────────

    def report_warning(
        self,
        code: int,
        file: str,
        line: int,
        col: int = 0,
        situation: Optional[str] = None,
        at=None,
        fix=None,
        detail: Optional[str] = None,
    ) -> None:
        """Does:    reports warning W<code> at a location, once per place: prints it, answers
                 its prompt from replay, `.evrc` or the terminal, and logs the response.
        When:    every warning fire site in parse/, analyze/, verify/ and driver/, through
                 `ces._ces` or `ces.active()`.
        Expects: code: a warning number without its W. file, line, col: the location; `at`
                 fills a missing column (and line and file). situation: a key in the code's
                 `situations` family, or None. at: the node, or None. fix: a FixIt, or None.
                 detail: the per-site context naming the thing warned about, or None.
        Returns: nothing.
        Mutates: self._reported_warnings, created on first use; the lint findings in lint mode;
                 json_findings under `--diagnostics=json`; appends a WarningEntry to the build
                 log. Prints to stdout unless `--quiet`.
        Fails:   does nothing for an unknown code, a repeat of a reported (code, place,
                 detail), a lint-only code outside lint mode, or a strict-tier code without
                 `--lint-strict` or a manifest severity for it. An `info` warning prints one
                 line, never prompts, and logs "Y".
        Errors:  SystemExit(1) when the response is N (stopped at user request) or X (exit at
                 user request); LintBudgetExceeded in lint mode at `--max-issues`.

        Prompted warnings honour replay / `.evrc` / interactive / non-interactive resolution;
        non-interactive always answers Y. Once per place: a template's body is
        analyzed in every instance of it, and each instance reads the template's own lines, so
        the same finding arrives once per instance at the same file:line:col.

        `detail` names the THING a warning is about, beside its code, location and remedy:
        without it W10002 says "Local variable declared but never used" without saying which
        variable, in a method that may declare a dozen.
        """
        warning = self.warning_catalog.get(code)
        if not warning:
            return

        # Once per place. A template's body is analyzed in every instance
        # of it, and each instance reads the template's own lines, so the same
        # finding arrives once per instance at the same file:line:col — it is ONE
        # finding, reported once. Two different findings never share a key.
        # The place is resolved from `at=` exactly as the report below resolves
        # it, so two sites passing line 0 never share a key.
        key = (code, *_located(file, line, col, at), detail)
        seen = self.__dict__.setdefault("_reported_warnings", set())
        if key in seen:
            return
        seen.add(key)

        # Lint-only advisory warnings (a build reports errors only):
        # produced by core passes but suppressed in a normal build and surfaced
        # only under `envzn lint`. In lint mode the collect-branch below handles
        # them (honouring severity_overrides). Keeps normal builds quiet without
        # splitting the multi-code passes that also emit load-bearing warnings.
        if not self.lint_mode and code in LINT_ONLY_WARNINGS:
            return

        # Strict-tier advisories: house-style opinions, not defects. Off unless
        # `--lint-strict` asks for them. An explicit manifest severity for the
        # code opts back in regardless (config wins in both directions, the same
        # precedence `_effective_severity` gives `off`).
        if (
            code in STRICT_ONLY_WARNINGS
            and not self.lint_strict
            and code not in self.severity_overrides
        ):
            return

        # Lint mode: collect rather than print. Warnings never raise — analysis
        # continues in place (the program is legal).
        if self.lint_mode:
            self._lint_collect(code, warning, "W", file, line, col, situation, detail, at, fix)
            return

        sel_msg = (
            warning.situations.get(situation, warning.message) if situation else warning.message
        )

        # `info`-severity warnings print a single short line and skip the
        # interactive prompt entirely. Used for low-signal style nudges
        # the dev wants to see-but-not-be-blocked-by. Still recorded in the
        # build log.
        if warning.severity == "info":
            self._json_collect(
                code, warning, "W", file, line, col, sel_msg, situation, detail, at, fix=fix
            )
            if not self.quiet_warnings:
                # The detail names the thing the line is about; without it two
                # sites on one line print identically.
                about = f" ({detail})" if detail else ""
                print(f"info [W{code}] {warning.category}: {sel_msg}{about} at {file}:{line}:{col}")
            self._log_warning(code, file, line, col, "Y")
            return

        # Warnings get the same treatment as errors, in the frame and in the JSON
        # channel: otherwise a build emitting only warnings would produce
        # `"diagnostics": []`, indistinguishable from a clean build.
        self._json_collect(
            code, warning, "W", file, line, col, sel_msg, situation, detail, at, fix=fix
        )
        if not self.quiet_warnings:
            print(f"\nwarning [W{code}] {warning.category}: {sel_msg}")
            for _row in self._frame_rows(file, line, col, at):
                print(_row)
            print(self._location_line(file, line, col, at, getattr(warning, "scope", "source")))
            if situation:
                print(f"  situation: {situation}")
            if detail:
                print(f"  {detail}")
            if warning.example:
                print(f"\n  Example:    {warning.example}")
            self._render_remedy(warning, file=sys.stdout, fix=fix)
            if warning.constitution:
                print(f"  See: {_format_see(warning.constitution)}")

        # Honour `.evrc` / --from-log answers for warnings, same as
        # errors. Lets the iterative kernel-compile workflow pre-answer
        # warnings without typing through every prompt.
        # Same `at=` resolution as report_error.
        if at is not None and not col:
            _l, _c, _el, _ec = span_of(at)
            line = line or _l
            col = _c
            file = file or file_of(at)  # see file_of
        location = f"{file}:{line}:{col}"
        resp = "Y"
        if warning.prompt:
            if self.from_log and location in self.log_answers:
                resp = self.log_answers[location]
            elif location in self.config_answers:
                resp = self.config_answers[location]
            elif self.is_interactive:
                resp = self._prompt(warning.prompt, valid=("Y", "N", "X"))
            elif self.is_non_interactive:
                # Non-interactive mode: warnings always proceed with "Y"
                # (compilation continues).
                resp = "Y"

        self._log_warning(code, file, line, col, resp)

        # Honour the documented response semantics. `Y` continues;
        # `N` stops at user request (clean exit, no traceback); `X` exits.
        if resp == "N":
            print(f"\nstopped at user request (W{code} at {location})", file=sys.stderr)
            sys.exit(1)
        if resp == "X":
            print(f"\nexit at user request (W{code} at {location})", file=sys.stderr)
            sys.exit(1)
        # Y (or any non-blocking response) — compilation continues.
        if not self.quiet_warnings:
            print("  (compilation continues)\n")

    # ── internals ─────────────────────────────────────────────────────────────

    def _prompt(self, prompt_text: str, valid: tuple = ("A", "B", "C", "X")) -> str:
        """Does:    asks a CES question on the terminal until the answer is valid.
        When:    report_error, for an error with a `prompt` in interactive mode; report_warning,
                 for a prompted warning in interactive mode (valid Y / N / X).
        Expects: prompt_text: the catalog prompt. valid: the accepted letters, uppercase.
        Returns: the chosen letter, uppercased.
        Mutates: writes to stdout; reads stdin.
        Fails:   an answer outside `valid` prints a hint and asks again, recursively.
        Errors:  EOFError when stdin closes before a valid answer.
        """
        print(f"\n{prompt_text}", end="")
        print("Your choice? ", end="", flush=True)
        resp = input().strip().upper()
        if resp not in valid:
            print(f"  Invalid — please enter one of {'/'.join(valid)}")
            return self._prompt(prompt_text, valid)
        return resp

    def _log_answer(
        self, code: int, file: str, line: int, col: int, answer: str, source: str
    ) -> None:
        """Does:    appends a LogEntry recording the answer to an error and its source.
        When:    report_error, after using a `--from-log`, `.evrc` or prompted answer.
        Expects: code: the error number. file, line, col: the location. answer: the answer.
                 source: "log", "config" or "user".
        Returns: nothing.
        Mutates: self.logger's entries and the build-log file.
        Fails:   does nothing for a code not in the error catalog.
        Errors:  none of its own; an OSError writing the log propagates.

        The entry's question-id is the first 8 hex digits of the SHA-256 of the catalog message;
        its decision reads `User chose option <answer>` whatever the source.
        """
        error = self.error_catalog.get(code)
        if not error:
            return
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        qid = hashlib.sha256(error.message.encode()).hexdigest()[:8]
        self.logger.log(
            LogEntry(
                timestamp=ts,
                compiler_version=self.VERSION,
                file=file,
                line=line,
                col=col,
                error_code=code,
                category=error.category,
                question_id=qid,
                user_answer=answer,
                decision=f"User chose option {answer}",
                code_path=f"(CES: {source})",
            )
        )

    def _log_warning(self, code: int, file: str, line: int, col: int, resp: str) -> None:
        """Does:    appends a WarningEntry recording the response to a warning.
        When:    report_warning, for each warning it reports outside lint mode (an `info` one
                 logs "Y").
        Expects: code: the warning number. file, line, col: the location. resp: the response,
                 "Y", "N", "X" or a replayed answer.
        Returns: nothing.
        Mutates: self.logger's warnings and the build-log file.
        Fails:   does nothing for a code not in the warning catalog.
        Errors:  none of its own; an OSError writing the log propagates.
        """
        warning = self.warning_catalog.get(code)
        if not warning:
            return
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        self.logger.log_warning(
            WarningEntry(
                timestamp=ts,
                compiler_version=self.VERSION,
                file=file,
                line=line,
                col=col,
                warning_code=code,
                category=warning.category,
                message=warning.message,
                user_response=resp,
                code_path="(CES: style check)",
            )
        )


# ── CES module-level instance (set in main before compilation) ─────────────────


class DiagnosticCollector(Compiler):
    """A CES engine that RECORDS diagnostics instead of reporting them.

    Run 2 of the template-instantiation round analyzes a COPY of the
    program with the instantiated classes added. Its diagnostics are findings
    about that copy, not about the build: reported through the build's own engine
    they would print beside run 1's, count toward the build's error total, and an
    error both runs saw would be reported twice. While run 2 runs, `ces._ces` is this
    collector instead.

    It filters as a build does — an unknown code and a lint-only warning are
    dropped — and records each diagnostic as `E1234 file:line:col` /
    `W10001 file:line:col` in `collected`. Nothing prints, nothing prompts, and the
    process never exits: an error that would stop compilation raises
    `RecoverableError`, which the pipeline's per-pass recovery absorbs."""

    def __init__(self) -> None:
        """Does:    builds a silent engine: non-interactive, capped at 99 errors, with empty
                 records.
        When:    analyze/templates/shadow, before it swaps the collector in as `ces._ces` for
                 run 2 of the template round; tests.
        Expects: nothing.
        Returns: nothing.
        Mutates: self: everything Compiler.__init__ sets, plus empty `collected`, `details`
                 (the detail line of each `collected` entry, by index) and `_seen_warnings`.
        Fails:   never.
        Errors:  none of its own; Compiler.__init__ reads a `.evrc` in the working directory
                 when one exists, and an OSError there propagates.
        """
        super().__init__(interactive=False, non_interactive=True, max_errors=99)
        self.collected: list[str] = []
        # The detail line of each entry in `collected`, by index — what a reader
        # of the shadow record needs to triage a finding without re-running it.
        self.details: list[str] = []
        self._seen_warnings: set = set()

    def report_error(
        self,
        code: int,
        file: str,
        line: int,
        col: int = 0,
        stop_compilation: bool = True,
        detail: Optional[str] = None,
        situation: Optional[str] = None,
        at=None,
        fix=None,
    ) -> Optional[str]:
        """Does:    records error E<code> as `E<code> file:line:col` instead of reporting it.
        When:    in place of Compiler.report_error while this collector is `ces._ces` (run 2
                 of the template round); the inherited report_fatal routes through it.
        Expects: as Compiler.report_error; `situation` and `fix` are accepted and ignored.
        Returns: None.
        Mutates: appends to self.collected and self.details; raises self.error_count by one.
        Fails:   an unknown code is ignored here exactly as the build's engine ignores it.
        Errors:  RecoverableError when stop_compilation is set, at any count: the build would
                 stop this pass here, and the pipeline's per-pass recovery goes on.
        """
        # An unknown code is ignored here exactly as the build's engine ignores it.
        if not self.error_catalog.get(code):
            return None
        file, line, col = _located(file, line, col, at)
        self.collected.append(f"E{code} {file}:{line}:{col}")
        self.details.append(detail or "")
        self.error_count += 1
        # The build would stop this pass here; the pipeline recovers and goes on.
        if stop_compilation:
            raise RecoverableError(code, file, line, col)
        return None

    def report_warning(
        self,
        code: int,
        file: str,
        line: int,
        col: int = 0,
        situation: Optional[str] = None,
        at=None,
        fix=None,
        detail: Optional[str] = None,
    ) -> None:
        """Does:    records warning W<code> as `W<code> file:line:col` instead of reporting
                 it, once per place.
        When:    in place of Compiler.report_warning while this collector is `ces._ces`.
        Expects: as Compiler.report_warning; `situation` and `fix` are accepted and ignored.
        Returns: nothing.
        Mutates: self._seen_warnings, self.collected and self.details.
        Fails:   drops an unknown code, a lint-only advisory, and a repeat of the same (code,
                 place, detail), as a build does. A strict-tier code is recorded, not
                 dropped.
        Errors:  never.
        """
        # Unknown codes and lint-only advisories are dropped, as in a build.
        if not self.warning_catalog.get(code) or code in LINT_ONLY_WARNINGS:
            return
        file, line, col = _located(file, line, col, at)
        # Once per place, as in a build (`Compiler.report_warning`).
        key = (code, file, line, col, detail)
        if key in self._seen_warnings:
            return
        self._seen_warnings.add(key)
        self.collected.append(f"W{code} {file}:{line}:{col}")
        self.details.append(detail or "")


def _located(file: str, line: int, col: int, at) -> "tuple[str, int, int]":
    """Does:    resolves the position a diagnostic is reported at: explicit values win, and
             a node passed as `at=` fills in what is missing — as Compiler.report_error does.
    When:    Compiler.report_warning, building its once-per-place key;
             DiagnosticCollector.report_error and report_warning.
    Expects: file, line, col: the caller's location, "" or 0 where unknown. at: a node, or
             None.
    Returns: `(file, line, col)`. Only when `col` is 0 and `at` is given does the node
             supply the column, and the line and file when those are missing too.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    # A caller that supplied a column has already located the diagnostic; only a
    # missing column is taken from the node, with its line and file as fallbacks.
    if at is not None and not col:
        at_line, at_col, _end_line, _end_col = span_of(at)
        line = line or at_line
        col = at_col
        file = file or file_of(at)
    return file, line, col


_ces: "Compiler | None" = None


def active() -> "Compiler":
    """Does:    returns the process-wide CES engine, typed as set.
    When:    diagnostic passes that report through `ces.active().report_fatal` and its
             siblings, instead of narrowing `ces._ces` at every call.
    Expects: nothing; `ces._ces` must already be set.
    Returns: the engine in `_ces`: the build's Compiler, or a DiagnosticCollector while
             one is swapped in.
    Mutates: nothing.
    Fails:   under `python -O` the assert is gone, and None is returned when `_ces` is unset.
    Errors:  AssertionError "CES engine not initialized" when `_ces` is None: a compiler
             bug, never a user error.

    Diagnostic passes run only after `_ces` is initialized (their `run()` guards on
    `ces._ces is None`), so the assert documents the always-set invariant.
    """
    assert _ces is not None, "CES engine not initialized"
    return _ces
