#!/usr/bin/env python3
"""Hover and code actions — DESIGN_QUEUE #30 Phase 3.

Both are answered from records the server already holds, so most of this is
pure function testing. The end-to-end class earns its keep differently: it
applies the quick fix the server offered and recompiles, because a fix that
produces a file the compiler still rejects is worse than no fix at all.

    python3 editors/tests/test_lsp_hover_actions.py     # or: pytest
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LSP = ROOT / "editors" / "lsp"
sys.path.insert(0, str(LSP))

import analysis                    # noqa: E402
from protocol import Connection    # noqa: E402

# The battery case for E1031 ('?' is not valid in a declaration) — one of the
# six codes carrying a machine-applicable fix today.
FIXABLE_CASE = ROOT / "compiler-battery" / "e1031_optionalSuffix"


def diag(code="E1031", line=6, char=14, end_char=None, **data):
    end = {"line": line, "character": end_char if end_char is not None else char}
    payload = {"evzn.category": "parse:optional-suffix",
               "evzn.constitution": "I.D",
               "evzn.example": "String? name = EMPTY",
               "evzn.corrected": "String name = EMPTY"}
    payload.update(data)
    return {"code": code, "severity": 1, "message": "'?' is not valid in a declaration",
            "range": {"start": {"line": line, "character": char}, "end": end},
            "data": payload}


FIX = {"title": "remove the '?' suffix",
       "edit": {"range": {"start": {"line": 6, "character": 14},
                          "end": {"line": 6, "character": 15}},
                "newText": ""}}


class TestHoverMarkdown(unittest.TestCase):
    def test_it_carries_the_four_parts(self):
        md = analysis.hover_markdown(diag())
        self.assertIn("E1031", md)
        self.assertIn("'?' is not valid", md)          # what is wrong
        self.assertIn("String? name = EMPTY", md)      # the mistake
        self.assertIn("String name = EMPTY", md)       # the fix
        self.assertIn("I.D", md)                       # why

    def test_options_render_as_a_numbered_list(self):
        md = analysis.hover_markdown(
            diag(**{"evzn.options": ("Remove the declaration", "Use the value"),
                    "evzn.corrected": None}))
        self.assertIn("1. `Remove the declaration`", md)
        self.assertIn("2. `Use the value`", md)

    def test_a_detail_is_shown_when_present(self):
        md = analysis.hover_markdown(
            diag(**{"evzn.detail": "expected IDENT but got KEYWORD"}))
        self.assertIn("expected IDENT but got KEYWORD", md)

    def test_an_available_fix_is_announced(self):
        md = analysis.hover_markdown(diag(**{"evzn.fix": FIX}))
        self.assertIn("Quick fix available", md)
        self.assertIn("remove the '?' suffix", md)

    def test_our_own_notices_have_no_entry_to_show(self):
        """The unanalyzable warning is ours, not the catalog's — hovering it
        should say nothing rather than render an empty skeleton."""
        note = analysis.unanalyzable_diagnostic("kernel not staged")
        self.assertIsNone(analysis.hover_markdown(note))


class TestHoverAt(unittest.TestCase):
    def test_hover_inside_a_widened_range(self):
        d = diag(char=8, end_char=22)
        hit = analysis.hover_at([d], {"line": 6, "character": 15})
        self.assertIsNotNone(hit)
        self.assertEqual(hit["contents"]["kind"], "markdown")
        self.assertEqual(hit["range"], d["range"])

    def test_hover_outside_the_range_is_none(self):
        d = diag(char=8, end_char=22)
        self.assertIsNone(analysis.hover_at([d], {"line": 6, "character": 40}))
        self.assertIsNone(analysis.hover_at([d], {"line": 9, "character": 10}))

    def test_a_zero_width_diagnostic_is_still_hoverable_at_its_point(self):
        d = diag(char=14)
        self.assertIsNotNone(analysis.hover_at([d], {"line": 6, "character": 14}))

    def test_the_innermost_diagnostic_wins(self):
        wide = diag(code="E9999", char=0, end_char=40)
        narrow = diag(code="E1031", char=14, end_char=15)
        hit = analysis.hover_at([wide, narrow], {"line": 6, "character": 14})
        self.assertIn("E1031", hit["contents"]["value"])

    def test_no_diagnostics_means_no_hover(self):
        self.assertIsNone(analysis.hover_at([], {"line": 0, "character": 0}))


class TestCodeActions(unittest.TestCase):
    URI = "file:///m/Main.ev"

    def test_a_fixable_diagnostic_yields_a_quickfix(self):
        acts = analysis.code_actions([diag(**{"evzn.fix": FIX})],
                                     {"start": {"line": 6, "character": 14},
                                      "end": {"line": 6, "character": 14}},
                                     self.URI)
        self.assertEqual(len(acts), 1)
        self.assertEqual(acts[0]["kind"], "quickfix")
        self.assertIn("remove the '?' suffix", acts[0]["title"])
        self.assertIn("E1031", acts[0]["title"])

    def test_the_edit_is_the_compilers_own_range_not_the_diagnostics(self):
        """`x = 5` reported at `x` may be fixed by replacing the `5`. Rewriting
        the fix range here would invent an edit the roundtrip gate never proved."""
        acts = analysis.code_actions([diag(char=14, **{"evzn.fix": FIX})],
                                     {"start": {"line": 6, "character": 14},
                                      "end": {"line": 6, "character": 14}},
                                     self.URI)
        edit = acts[0]["edit"]["changes"][self.URI][0]
        self.assertEqual(edit["range"], FIX["edit"]["range"])
        self.assertEqual(edit["newText"], "")

    def test_a_diagnostic_with_no_fix_yields_nothing(self):
        acts = analysis.code_actions([diag()], {"start": {"line": 6, "character": 14},
                                                "end": {"line": 6, "character": 14}},
                                     self.URI)
        self.assertEqual(acts, [])

    def test_a_selection_elsewhere_yields_nothing(self):
        acts = analysis.code_actions([diag(**{"evzn.fix": FIX})],
                                     {"start": {"line": 20, "character": 0},
                                      "end": {"line": 20, "character": 5}},
                                     self.URI)
        self.assertEqual(acts, [])

    def test_the_only_filter_is_honoured(self):
        self.assertTrue(analysis.wants_quickfix(None))
        self.assertTrue(analysis.wants_quickfix({}))
        self.assertTrue(analysis.wants_quickfix({"only": ["quickfix"]}))
        self.assertTrue(analysis.wants_quickfix({"only": ["quickfix.envzn"]}))
        self.assertFalse(analysis.wants_quickfix({"only": ["refactor"]}))
        self.assertFalse(
            analysis.wants_quickfix({"only": ["source.organizeImports"]}))

    def test_a_sweep_across_several_diagnostics_offers_each(self):
        a = diag(line=6, char=14, **{"evzn.fix": FIX})
        b = diag(line=8, char=2, **{"evzn.fix": FIX})
        acts = analysis.code_actions([a, b], {"start": {"line": 5, "character": 0},
                                              "end": {"line": 9, "character": 0}},
                                     self.URI)
        self.assertEqual(len(acts), 2)


class TestAppliedFixCompiles(unittest.TestCase):
    """The claim that matters: the offered fix actually fixes the file."""

    def setUp(self):
        if not analysis.evc_path().exists():
            self.skipTest("bin/evc not present")
        if not (analysis.libs_dir() / "ENVZN.headers").exists():
            self.skipTest("kernel not staged — run `make install`")
        if not FIXABLE_CASE.exists():
            self.skipTest("battery case absent")
        self.tmp = Path(tempfile.mkdtemp(prefix="envzn-lsp-fix-"))
        self.work = self.tmp / FIXABLE_CASE.name
        shutil.copytree(FIXABLE_CASE, self.work)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def records(self):
        return analysis.run_lint(self.work, self.tmp / "d.json")

    def test_applying_the_offered_edit_removes_the_error(self):
        before = self.records()
        fixable = [r for r in before
                   if (r.get("data") or {}).get("evzn.fix")]
        self.assertTrue(fixable, "expected at least one fixable diagnostic")
        target = fixable[0]

        path = Path(target["data"]["evzn.uri"])
        uri = path.as_uri()
        acts = analysis.code_actions([target], target["range"], uri)
        self.assertEqual(len(acts), 1)
        edit = acts[0]["edit"]["changes"][uri][0]

        # Apply it exactly as an editor would: LSP positions are 0-based, and
        # characters are utf-16 units (ASCII here, so index arithmetic holds).
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        s, e = edit["range"]["start"], edit["range"]["end"]
        self.assertEqual(s["line"], e["line"], "single-line fix expected here")
        line = lines[s["line"]]
        lines[s["line"]] = (line[:s["character"]] + edit["newText"]
                            + line[e["character"]:])
        path.write_text("".join(lines), encoding="utf-8")

        after = self.records()
        self.assertNotIn(target["code"], [r.get("code") for r in after],
                         f"{target['code']} survived its own fix")


class TestPublishMerging(unittest.TestCase):
    """One publish per uri, carrying EVERYTHING reported for that file.

    Regression: the compiler reports resolved paths while a module-scope record
    is keyed by the module name and rides along with the buffer under its own
    spelling. Both land on one uri, and `publish` overwrites — so the second
    call silently erased the first, and E1031 lost its squiggle even though the
    compiler had reported it.

    The module-scope record used to be E9015 (no entry class), which this case
    produced for free; the manifest now names the entry, E9015 is retired, and no
    current code reports against the module NAME alongside a file-scope one. So
    the module-scope record is added to the compiler's real answer here, in the
    shape the compiler writes (E9032's `data['evzn.uri']` is the module FOLDER):
    what is under test is the server's merge, not which code produces it.
    """

    def setUp(self):
        if not analysis.evc_path().exists() or not FIXABLE_CASE.exists():
            self.skipTest("toolchain or case absent")
        if not (analysis.libs_dir() / "ENVZN.headers").exists():
            self.skipTest("kernel not staged")
        self.tmp = Path(tempfile.mkdtemp(prefix="envzn-lsp-merge-"))
        self.work = self.tmp / FIXABLE_CASE.name
        shutil.copytree(FIXABLE_CASE, self.work)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def analyzed(self):
        import io
        import server as srv
        real_run_lint = analysis.run_lint

        def with_module_scope_record(*args, **kwargs):
            records = real_run_lint(*args, **kwargs)
            module_scope = {
                "range": {"start": {"line": 0, "character": 0},
                          "end": {"line": 0, "character": 0}},
                "severity": 1, "code": "E9032", "source": "evc",
                "message": "executable module requires an entry point",
                "relatedInformation": [],
                "data": {"evzn.uri": str(self.work.resolve())},
            }
            return [*records, module_scope]

        analysis.run_lint = with_module_scope_record
        self.addCleanup(setattr, analysis, "run_lint", real_run_lint)
        s = srv.Server(Connection(io.BytesIO(), io.BytesIO()))
        uri = (self.work / "Main.ev").as_uri()
        s.dispatch("textDocument/didOpen", None, {"textDocument": {
            "uri": uri, "languageId": "envzn", "version": 1, "text": ""}})
        return s, uri

    def test_file_and_module_scope_diagnostics_both_survive(self):
        s, uri = self.analyzed()
        codes = [d["code"] for d in s.published.get(uri, [])]
        self.assertIn("E1031", codes, f"file-scope diagnostic lost; got {codes}")
        self.assertIn("E9032", codes, f"module-scope diagnostic lost; got {codes}")

    def test_hover_works_on_the_surviving_diagnostic(self):
        s, uri = self.analyzed()
        target = next(d for d in s.published[uri] if d["code"] == "E1031")
        hit = s.hover({"textDocument": {"uri": uri},
                       "position": target["range"]["start"]})
        self.assertIsNotNone(hit)
        self.assertIn("E1031", hit["contents"]["value"])

    def test_the_quick_fix_is_offered_through_the_server(self):
        s, uri = self.analyzed()
        target = next(d for d in s.published[uri] if d["code"] == "E1031")
        acts = s.code_actions({"textDocument": {"uri": uri},
                               "range": target["range"]})
        self.assertEqual(len(acts), 1)
        self.assertEqual(acts[0]["kind"], "quickfix")


class TestCapabilities(unittest.TestCase):
    def test_the_server_advertises_hover_and_quickfix(self):
        proc = subprocess.Popen([sys.executable, str(LSP / "server.py")],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            conn = Connection(proc.stdout, proc.stdin)
            conn.write({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {}})
            caps = conn.read()["result"]["capabilities"]
            self.assertTrue(caps["hoverProvider"])
            self.assertEqual(caps["codeActionProvider"]["codeActionKinds"],
                             ["quickfix"])
            # Requests must be answered even with nothing published yet.
            conn.write({"jsonrpc": "2.0", "id": 2, "method": "textDocument/hover",
                        "params": {"textDocument": {"uri": "file:///nope.ev"},
                                   "position": {"line": 0, "character": 0}}})
            reply = conn.read()
            self.assertEqual(reply["id"], 2)
            self.assertIsNone(reply["result"])
            conn.write({"jsonrpc": "2.0", "id": 3,
                        "method": "textDocument/codeAction",
                        "params": {"textDocument": {"uri": "file:///nope.ev"},
                                   "range": {"start": {"line": 0, "character": 0},
                                             "end": {"line": 0, "character": 0}}}})
            self.assertEqual(conn.read()["result"], [])
        finally:
            proc.kill()
            proc.wait(timeout=5)
            for pipe in (proc.stdin, proc.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
