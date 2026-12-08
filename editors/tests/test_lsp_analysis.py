#!/usr/bin/env python3
"""The compiler→editor contract, and the shaping the server does on top of it.

The server maps `--diagnostics=json`; it never re-derives a diagnostic. That
makes the record shape a CONTRACT, and a contract with no test is a rumour —
so the first class here runs the real compiler over the real battery case and
asserts the fields the editor consumes. A change to `analyze/diagnostic_json.py`
should fail HERE, loudly, rather than in someone's editor as a missing squiggle.

    python3 editors/tests/test_lsp_analysis.py     # or: pytest
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "editors" / "lsp"))

import analysis    # noqa: E402

# A module that fails on purpose, one diagnostic, shipped with the compiler.
CASE = ROOT / "compiler-battery" / "e1032_grammarEscape"


class TestDiagnosticContract(unittest.TestCase):
    """Against the live compiler. Skips if the toolchain is not built."""

    @classmethod
    def setUpClass(cls):
        if not analysis.evc_path().exists():
            raise unittest.SkipTest("bin/evc not present")
        if not (analysis.libs_dir() / "ENVZN.headers").exists():
            raise unittest.SkipTest("kernel not staged — run `make install`")
        cls.tmp = tempfile.TemporaryDirectory(prefix="envzn-lsp-test-")
        cls.records = analysis.run_lint(
            CASE, Path(cls.tmp.name) / "d.json")

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def target(self) -> dict:
        hits = [r for r in self.records if r.get("code") == "E1032"]
        self.assertTrue(hits, f"E1032 absent; got {[r.get('code') for r in self.records]}")
        return hits[0]

    def test_record_carries_the_lsp_core_keys(self):
        r = self.target()
        for key in ("range", "severity", "code", "source", "message"):
            self.assertIn(key, r, f"missing LSP key {key!r}")
        self.assertEqual(r["source"], "evc")
        self.assertEqual(r["severity"], 1, "an error must be severity 1")

    def test_range_is_zero_based_and_well_formed(self):
        rng = self.target()["range"]
        for pos in (rng["start"], rng["end"]):
            self.assertIsInstance(pos["line"], int)
            self.assertIsInstance(pos["character"], int)
            self.assertGreaterEqual(pos["line"], 0)
            self.assertGreaterEqual(pos["character"], 0)

    def test_envzn_extensions_are_namespaced_under_data(self):
        """Hover (Phase 3) is built entirely from these — if they move, the
        next phase is silently empty rather than broken."""
        data = self.target().get("data") or {}
        for key in ("evzn.uri", "evzn.autoFixable", "evzn.corrected",
                    "evzn.constitution", "evzn.example"):
            self.assertIn(key, data, f"missing extension {key!r}")
        self.assertTrue(str(data["evzn.uri"]).endswith(".ev"))

    def test_code_description_points_at_the_constitution(self):
        self.assertIn("codeDescription", self.target())

    def test_uri_extension_locates_a_real_file(self):
        self.assertTrue(Path(self.target()["data"]["evzn.uri"]).exists())


class TestPreconditions(unittest.TestCase):
    def test_a_file_outside_a_module_is_unanalyzable(self):
        stray = Path(tempfile.mkdtemp(prefix="envzn-lsp-stray-")) / "X.ev"
        stray.write_text("MODULE X\n")
        with self.assertRaises(analysis.Unanalyzable) as ctx:
            analysis.resolve_module(stray)
        self.assertIn("no Envzn module manifest", str(ctx.exception))

    def test_the_kernel_resolves_despite_its_manifest_name(self):
        """The kernel's manifest is ENVZN.json, not kernel.json. A
        hand-rolled `<Folder>/<Folder>.json` rule declares the kernel
        unanalyzable — which is why this imports the compiler's own loader."""
        kernel = ROOT / "kernel"
        if not (kernel / "String.ev").exists():
            self.skipTest("kernel sources absent")
        if not (analysis.libs_dir() / "ENVZN.headers").exists():
            self.skipTest("kernel not staged")
        self.assertEqual(analysis.resolve_module(kernel / "String.ev"), kernel)

    def test_unanalyzable_is_a_warning_never_an_error(self):
        d = analysis.unanalyzable_diagnostic("because")
        self.assertEqual(d["severity"], 2)
        self.assertEqual(d["source"], "envzn-lsp")


class TestInterpreterGuard(unittest.TestCase):
    """A wrong Python must not read as a wrong file.

    macOS ships 3.9.6 at /usr/bin/python3 and a GUI-launched editor finds
    exactly that. The compiler needs 3.10+, and the import error used to be
    swallowed into "no module manifest found" — a correct file reported as a
    misconfigured one, which is precisely the false answer the
    report-unanalyzable policy exists to prevent.
    """

    def test_the_guard_names_the_version_and_the_fix(self):
        real = analysis.sys.version_info
        try:
            analysis.sys.version_info = (3, 9, 6, "final", 0)
            with self.assertRaises(analysis.Unanalyzable) as ctx:
                analysis.check_interpreter()
            msg = str(ctx.exception)
            self.assertIn("3.9.6", msg)
            self.assertIn("3.10+", msg)
            self.assertIn("envzn.python", msg)
        finally:
            analysis.sys.version_info = real

    def test_a_supported_interpreter_passes_silently(self):
        analysis.check_interpreter()          # this test runs on one

    def test_resolve_module_checks_the_interpreter_first(self):
        real = analysis.sys.version_info
        try:
            analysis.sys.version_info = (3, 9, 6, "final", 0)
            with self.assertRaises(analysis.Unanalyzable) as ctx:
                analysis.resolve_module(ROOT / "Json" / "src" / "JsonWriter.ev")
            self.assertIn("Python 3.9.6", str(ctx.exception))
        finally:
            analysis.sys.version_info = real


class TestShaping(unittest.TestCase):
    @staticmethod
    def rec(code, line, char, end_char=None):
        end = {"line": line, "character": end_char if end_char is not None else char}
        return {"code": code, "severity": 1,
                "range": {"start": {"line": line, "character": char}, "end": end}}

    def test_dedupe_collapses_the_same_code_at_the_same_place(self):
        got = analysis.dedupe([self.rec("E1008", 3, 4)] * 500)
        self.assertEqual(len(got), 1)

    def test_dedupe_keeps_distinct_positions_and_codes(self):
        got = analysis.dedupe([self.rec("E1008", 3, 4), self.rec("E1008", 9, 4),
                               self.rec("E1012", 3, 4)])
        self.assertEqual(len(got), 3)

    def test_dedupe_is_order_preserving(self):
        got = analysis.dedupe([self.rec("E2", 1, 1), self.rec("E1", 0, 0),
                               self.rec("E2", 1, 1)])
        self.assertEqual([r["code"] for r in got], ["E2", "E1"])

    def test_truncation_is_admitted_not_silent(self):
        note = analysis.truncation_notice(hidden=40, total=240)
        self.assertIn("40 more suppressed", note["message"])

    def test_group_by_uri_splits_a_module_run_per_file(self):
        a = self.rec("E1", 0, 0) | {"data": {"evzn.uri": "/m/A.ev"}}
        b = self.rec("E2", 0, 0) | {"data": {"evzn.uri": "/m/B.ev"}}
        got = analysis.group_by_uri([a, b, a])
        self.assertEqual(sorted(got), ["/m/A.ev", "/m/B.ev"])
        self.assertEqual(len(got["/m/A.ev"]), 2)

    def test_group_by_uri_drops_records_with_no_file(self):
        self.assertEqual(analysis.group_by_uri([self.rec("E1", 0, 0)]), {})


class TestWidening(unittest.TestCase):
    """Zero-width → the extent of the token, derived from the NEXT token start.

    Never `col + len(value)`: #15 spike 2 measured that wrong for 2.99% of
    tokens (string and hex literals).
    """

    LINE = "    METHOD run(int32 x RETURNS (int32 code) {"

    def starts(self):
        # 1-based token starts for LINE, as the compiler's lexer reports them:
        # METHOD 5 · run 12 · ( 15 · int32 16 · x 22 · RETURNS 24 · ( 32 ·
        # int32 33 · code 39 · ) 43 · { 45.  Asserted below against the real
        # lexer, because a hand-counted table is exactly the kind of thing that
        # is off by one (this one was, and blamed the widener).
        return {1: [5, 12, 15, 16, 22, 24, 32, 33, 39, 43, 45]}

    def test_the_hand_table_matches_the_real_lexer(self):
        if not analysis.evc_path().exists():
            self.skipTest("bin/evc not present")
        import tempfile as _tf
        d = Path(_tf.mkdtemp(prefix="envzn-lsp-tok-"))
        (d / "Main.ev").write_text(
            "MODULE Probe\n\nCLASS Main {\n" + self.LINE + "\n    }\n}\n")
        got = analysis.token_starts(d / "Main.ev")
        self.assertEqual(got.get(4), self.starts()[1])

    def widen_at(self, char0):
        d = {"range": {"start": {"line": 0, "character": char0},
                       "end": {"line": 0, "character": char0}}}
        return analysis.widen(d, [self.LINE], self.starts())

    def test_a_caret_becomes_the_token(self):
        out = self.widen_at(4)                      # col 5 → "METHOD"
        self.assertEqual(out["range"]["end"]["character"], 4 + len("METHOD"))

    def test_the_widened_extent_excludes_trailing_space(self):
        out = self.widen_at(11)                     # col 12 → "run", not "run("
        self.assertEqual(out["range"]["end"]["character"], 11 + len("run"))

    def test_the_last_token_on_a_line_stops_at_end_of_line(self):
        out = self.widen_at(44)                     # col 45 → "{"
        self.assertEqual(out["range"]["end"]["character"], 45)

    def test_a_closing_paren_widens_to_one_character(self):
        out = self.widen_at(42)                     # col 43 → ")", not ") "
        self.assertEqual(out["range"]["end"]["character"], 43)

    def test_an_existing_range_is_left_alone(self):
        d = {"range": {"start": {"line": 0, "character": 4},
                       "end": {"line": 0, "character": 9}}}
        self.assertEqual(analysis.widen(d, [self.LINE], self.starts()), d)

    def test_a_position_that_is_not_a_token_start_stays_a_caret(self):
        out = self.widen_at(6)                      # mid-"METHOD"
        self.assertEqual(out["range"]["end"]["character"], 6)

    def test_an_unknown_column_underlines_the_statement(self):
        """Most fire sites still pass col=0 (#15 `at=` is 84 of 637 sites), and
        that arrives as character 0 — the indent, not a token. Underline the
        line's content rather than pointing a caret at whitespace."""
        out = self.widen_at(0)
        self.assertEqual(out["range"]["start"]["character"], 4)      # past indent
        self.assertEqual(out["range"]["end"]["character"], len(self.LINE))

    def test_a_genuine_column_one_still_takes_the_token_path(self):
        line = "CLASS Main {"
        out = analysis.widen(
            {"range": {"start": {"line": 0, "character": 0},
                       "end": {"line": 0, "character": 0}}},
            [line], {1: [1, 7, 12]})
        self.assertEqual(out["range"]["start"]["character"], 0)
        self.assertEqual(out["range"]["end"]["character"], len("CLASS"))

    def test_a_blank_line_with_no_column_stays_a_caret(self):
        d = {"range": {"start": {"line": 0, "character": 0},
                       "end": {"line": 0, "character": 0}}}
        self.assertEqual(analysis.widen(d, ["    "], {1: [5]}), d)

    def test_a_line_out_of_range_is_survivable(self):
        d = {"range": {"start": {"line": 99, "character": 0},
                       "end": {"line": 99, "character": 0}}}
        self.assertEqual(analysis.widen(d, [self.LINE], self.starts()), d)


class TestTokenDump(unittest.TestCase):
    def test_token_starts_come_from_the_compilers_own_lexer(self):
        src = ROOT / "compiler-battery" / "e1032_grammarEscape" / "Main.ev"
        if not analysis.evc_path().exists() or not src.exists():
            self.skipTest("toolchain or case absent")
        starts = analysis.token_starts(src)
        self.assertTrue(starts, "no tokens dumped")
        for line, cols in starts.items():
            self.assertEqual(cols, sorted(cols))
            self.assertTrue(all(c >= 1 for c in cols), "cols are 1-based")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestCatalogToolIsOptional(unittest.TestCase):
    """A missing or broken C-catalog tool never stops analysis: evc reports the rest."""

    def test_a_missing_tool_is_not_an_error(self):
        empty_root = Path(tempfile.mkdtemp(prefix="envzn-lsp-notool-"))
        # No epm/tools/c_catalog.py under this root: the call must simply return.
        self.assertIsNone(analysis.ensure_c_catalog(CASE, empty_root))

    def test_a_failing_tool_reports_its_message(self):
        root = Path(tempfile.mkdtemp(prefix="envzn-lsp-badtool-"))
        tool = root / "epm" / "tools" / "c_catalog.py"
        tool.parent.mkdir(parents=True)
        tool.write_text("import sys\nsys.stderr.write('catalog exploded')\nsys.exit(3)\n")
        seen: list[str] = []
        analysis.ensure_c_catalog(CASE, root, seen.append)
        self.assertEqual(len(seen), 1)
        self.assertIn("exit 3", seen[0])
        self.assertIn("catalog exploded", seen[0])

    def test_run_lint_survives_a_missing_tool(self):
        if not analysis.evc_path().exists():
            self.skipTest("bin/evc not present")
        real = analysis.ensure_c_catalog
        empty_root = Path(tempfile.mkdtemp(prefix="envzn-lsp-notool-"))
        analysis.ensure_c_catalog = lambda folder, root=None, log=None: real(folder, empty_root, log)
        try:
            out = Path(tempfile.mkdtemp(prefix="envzn-lsp-notool-out-")) / "d.json"
            records = analysis.run_lint(CASE, out)
        finally:
            analysis.ensure_c_catalog = real
        self.assertIsInstance(records, list)
        self.assertTrue(records, "evc still reports on the module")
