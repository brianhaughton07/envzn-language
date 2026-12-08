#!/usr/bin/env python3
"""Outline and navigation — DESIGN_QUEUE #30 Phase 4.

The compiler exports declarations (`--symbols-out`); this maps them to LSP.
The interesting tests are the honest limits: navigation is NAME-based because
there is no reference index, dep declarations resolve into the staged
`.headers` rather than the original `.ev`, and an outline range is the
declaration LINE because the front end does not record where a body ends.

    python3 editors/tests/test_lsp_symbols.py     # or: pytest
"""
from __future__ import annotations

import io
import json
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

DEV_EVC = ROOT / "compiler-development" / "evc"


def doc(**over) -> dict:
    base = {
        "version": 1,
        "module": "Json",
        "declarations": [
            {"name": "JsonWriter", "kind": "class", "file": "/m/JsonWriter.ev",
             "position": {"line": 24, "character": 0}, "module": "Json",
             "members": [
                 {"name": "out", "kind": "field", "type": "DynamicString",
                  "position": {"line": 26, "character": 0}},
                 {"name": "putNull", "kind": "method", "type": "STATUS",
                  "position": {"line": 52, "character": 4}},
             ]},
            {"name": "DynamicString", "kind": "class", "file": "/lib/ENVZN.headers",
             "position": {"line": 2397, "character": 0}, "module": "ENVZN",
             "members": []},
        ],
    }
    base.update(over)
    return base


class TestWordAt(unittest.TestCase):
    LINE = "    INTERNAL DynamicString out"

    def test_cursor_inside_an_identifier(self):
        self.assertEqual(analysis.word_at(self.LINE, 15), "DynamicString")

    def test_cursor_at_either_boundary(self):
        self.assertEqual(analysis.word_at(self.LINE, 13), "DynamicString")
        self.assertEqual(analysis.word_at(self.LINE, 26), "DynamicString")

    def test_cursor_on_whitespace_yields_nothing(self):
        self.assertEqual(analysis.word_at(self.LINE, 0), "")

    def test_underscores_and_digits_are_part_of_the_name(self):
        self.assertEqual(analysis.word_at("  my_var2 = 1", 4), "my_var2")

    def test_out_of_range_is_survivable(self):
        self.assertEqual(analysis.word_at("abc", 99), "")


class TestDefinitions(unittest.TestCase):
    def test_a_type_resolves_to_its_declaration(self):
        hits = analysis.definitions(doc(), "JsonWriter")
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["uri"].endswith("JsonWriter.ev"))
        self.assertEqual(hits[0]["range"]["start"]["line"], 24)

    def test_a_dep_type_resolves_into_the_staged_headers(self):
        """Honest limit: the compiler records a dep decl's line relative to the
        `.headers` it parsed, not the original `.ev`. That is where we land."""
        hits = analysis.definitions(doc(), "DynamicString")
        self.assertTrue(hits[0]["uri"].endswith("ENVZN.headers"))
        self.assertEqual(hits[0]["range"]["start"]["line"], 2397)

    def test_a_member_resolves_when_no_type_shares_its_name(self):
        hits = analysis.definitions(doc(), "putNull")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["range"]["start"]["line"], 52)

    def test_a_type_wins_over_a_same_named_member(self):
        d = doc()
        d["declarations"][0]["members"].append(
            {"name": "DynamicString", "kind": "method",
             "position": {"line": 99, "character": 0}})
        hits = analysis.definitions(d, "DynamicString")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["range"]["start"]["line"], 2397)

    def test_an_unknown_name_yields_nothing(self):
        self.assertEqual(analysis.definitions(doc(), "Nope"), [])
        self.assertEqual(analysis.definitions(None, "JsonWriter"), [])
        self.assertEqual(analysis.definitions(doc(), ""), [])


class TestTypeDefinitions(unittest.TestCase):
    def test_a_field_resolves_through_its_declared_type(self):
        hits = analysis.type_definitions(doc(), "out")
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["uri"].endswith("ENVZN.headers"))

    def test_a_type_name_resolves_to_itself(self):
        self.assertEqual(analysis.type_definitions(doc(), "JsonWriter"),
                         analysis.definitions(doc(), "JsonWriter"))

    def test_a_local_variable_yields_nothing_rather_than_a_guess(self):
        """Locals are not in the symbol tables. Silence beats a plausible
        wrong jump."""
        self.assertEqual(analysis.type_definitions(doc(), "tmpCounter"), [])


class TestDocumentSymbols(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="envzn-lsp-sym-"))
        self.file = self.tmp / "JsonWriter.ev"
        lines = ["// header"] * 24 + [
            "FINAL CLASS JsonWriter IMPLEMENTS Serializer {",
            "",
            "    INTERNAL DynamicString out",
        ] + ["    // filler"] * 25 + [
            "    MODIFY METHOD putNull() RETURNS STATUS {",
        ]
        self.file.write_text("\n".join(lines) + "\n")
        self.doc = doc()
        self.doc["declarations"][0]["file"] = str(self.file)

    def test_the_file_declaration_and_its_members_appear(self):
        syms = analysis.document_symbols(self.doc, self.file)
        self.assertEqual(len(syms), 1)
        self.assertEqual(syms[0]["name"], "JsonWriter")
        self.assertEqual(syms[0]["kind"], 5)                 # SymbolKind.Class
        self.assertEqual([c["name"] for c in syms[0]["children"]],
                         ["out", "putNull"])

    def test_a_members_declared_type_is_its_detail(self):
        syms = analysis.document_symbols(self.doc, self.file)
        out = syms[0]["children"][0]
        self.assertEqual(out["detail"], "DynamicString")
        self.assertEqual(out["kind"], 8)                     # SymbolKind.Field

    def test_the_selection_range_covers_the_NAME_not_the_keyword(self):
        """The exported position points at `FINAL`, not at `JsonWriter`; the
        selection range is read out of the source so an editor highlights the
        name it is showing you."""
        syms = analysis.document_symbols(self.doc, self.file)
        sel = syms[0]["selectionRange"]
        line = self.file.read_text().splitlines()[sel["start"]["line"]]
        self.assertEqual(line[sel["start"]["character"]:sel["end"]["character"]],
                         "JsonWriter")

    def test_the_range_is_the_declaration_line_not_an_invented_body(self):
        syms = analysis.document_symbols(self.doc, self.file)
        rng = syms[0]["range"]
        self.assertEqual(rng["start"]["line"], rng["end"]["line"])

    def test_declarations_from_other_files_are_excluded(self):
        syms = analysis.document_symbols(self.doc, self.file)
        self.assertNotIn("DynamicString", [s["name"] for s in syms])

    def test_no_document_means_no_outline(self):
        self.assertEqual(analysis.document_symbols(None, self.file), [])


class TestSymbolContract(unittest.TestCase):
    """Against the DEV compiler, which is where `--symbols-out` lives until it
    is promoted. Skips cleanly when DEV is absent."""

    @classmethod
    def setUpClass(cls):
        if not DEV_EVC.exists():
            raise unittest.SkipTest("compiler-development/evc not present")
        if not (analysis.libs_dir() / "ENVZN.headers").exists():
            raise unittest.SkipTest("kernel not staged")
        cls.tmp = tempfile.TemporaryDirectory(prefix="envzn-lsp-symcontract-")
        out = Path(cls.tmp.name)
        real_evc = analysis.evc_path
        analysis.evc_path = lambda root=None: DEV_EVC
        try:
            analysis.run_lint(ROOT / "Json", out / "d.json",
                              symbols_out=out / "s.json")
        finally:
            analysis.evc_path = real_evc
        cls.doc = analysis.load_symbols(out / "s.json")

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_the_document_is_version_1_and_names_its_module(self):
        self.assertIsNotNone(self.doc, "--symbols-out produced nothing")
        self.assertEqual(self.doc["version"], 1)
        self.assertEqual(self.doc["module"], "Json")

    def test_local_and_dep_declarations_both_travel(self):
        modules = {d["module"] for d in self.doc["declarations"]}
        self.assertIn("Json", modules)
        self.assertIn("ENVZN", modules, "kernel declarations were dropped")

    def test_every_declaration_is_locatable(self):
        for d in self.doc["declarations"]:
            self.assertTrue(d.get("file"), f"{d['name']} has no file")
            self.assertIn("line", d.get("position", {}))
            self.assertGreaterEqual(d["position"]["line"], 0)

    def test_positions_are_zero_based_lsp(self):
        w = next(d for d in self.doc["declarations"] if d["name"] == "JsonWriter")
        source = Path(w["file"]).read_text().splitlines()
        self.assertIn("JsonWriter", source[w["position"]["line"]])

    def test_members_carry_their_declared_type(self):
        w = next(d for d in self.doc["declarations"] if d["name"] == "JsonWriter")
        # `INTERNAL binary[] out` (since the serde redesign) and `INTERNAL int64[]
        # frames`: each member carries its own declared type, by name only — the
        # export keeps the head and leaves the full rendering to the emitter.
        members = {m["name"]: m for m in w["members"]}
        self.assertEqual(members["out"]["type"], "binary")
        self.assertEqual(members["frames"]["type"], "int64")


class TestGracefulWithoutTheFlag(unittest.TestCase):
    """PROD `evc` predates `--symbols-out`. It must not break Phases 2-3.

    `evc` parses argv with `parse_known_args`, so an unknown flag is ignored
    rather than fatal — diagnostics keep working and the symbol document simply
    never appears. This test exists so that stays true rather than staying lucky.
    """

    def test_an_absent_symbols_file_is_survivable(self):
        missing = Path(tempfile.mkdtemp(prefix="envzn-lsp-none-")) / "s.json"
        self.assertIsNone(analysis.load_symbols(missing))
        self.assertEqual(analysis.definitions(None, "X"), [])
        self.assertEqual(analysis.document_symbols(None, Path("/x.ev")), [])

    def test_a_future_schema_version_is_refused_not_misread(self):
        p = Path(tempfile.mkdtemp(prefix="envzn-lsp-v2-")) / "s.json"
        p.write_text(json.dumps({"version": 2, "declarations": []}))
        self.assertIsNone(analysis.load_symbols(p))

    def test_the_prod_compiler_still_produces_diagnostics(self):
        if not analysis.evc_path().exists():
            self.skipTest("bin/evc not present")
        if not (analysis.libs_dir() / "ENVZN.headers").exists():
            self.skipTest("kernel not staged")
        tmp = Path(tempfile.mkdtemp(prefix="envzn-lsp-prod-"))
        records = analysis.run_lint(ROOT / "Json", tmp / "d.json",
                                    symbols_out=tmp / "s.json")
        self.assertIsInstance(records, list)


class TestCapabilities(unittest.TestCase):
    def test_the_server_advertises_outline_and_navigation(self):
        proc = subprocess.Popen([sys.executable, str(LSP / "server.py")],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            conn = Connection(proc.stdout, proc.stdin)
            conn.write({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {}})
            caps = conn.read()["result"]["capabilities"]
            self.assertTrue(caps["documentSymbolProvider"])
            self.assertTrue(caps["definitionProvider"])
            self.assertTrue(caps["typeDefinitionProvider"])
            for i, method in enumerate(("textDocument/documentSymbol",
                                        "textDocument/definition",
                                        "textDocument/typeDefinition"), start=2):
                params = {"textDocument": {"uri": "file:///none.ev"}}
                if method != "textDocument/documentSymbol":
                    params["position"] = {"line": 0, "character": 0}
                conn.write({"jsonrpc": "2.0", "id": i, "method": method,
                            "params": params})
                reply = conn.read()
                self.assertEqual(reply["id"], i)
                self.assertEqual(reply["result"], [])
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
