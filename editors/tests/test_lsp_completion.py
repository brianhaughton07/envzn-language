#!/usr/bin/env python3
"""Completion — DESIGN_QUEUE #30 Phase 5.

The interesting cases are the ones where completion DECLINES: a receiver it
cannot resolve, a name the compiler synthesised, an overload it cannot tell
apart. A confidently wrong list is worse than an empty one, so each of those
has a test naming the reason.

    python3 editors/tests/test_lsp_completion.py     # or: pytest
"""
from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LSP = ROOT / "editors" / "lsp"
sys.path.insert(0, str(LSP))

import analysis                    # noqa: E402
import completion                  # noqa: E402
from protocol import Connection    # noqa: E402


def doc(file="/m/JsonWriter.ev") -> dict:
    return {
        "version": 1, "module": "Json",
        "declarations": [
            {"name": "JsonWriter", "kind": "class", "file": file, "module": "Json",
             "position": {"line": 24, "character": 0},
             "members": [
                 {"name": "out", "kind": "field", "type": "DynamicString",
                  "position": {"line": 26, "character": 0}},
                 {"name": "putNull", "kind": "method", "type": "STATUS",
                  "position": {"line": 52, "character": 4}},
                 {"name": "__op_index__", "kind": "method", "type": "char32",
                  "position": {"line": 60, "character": 4}},
             ]},
            {"name": "DynamicString", "kind": "class", "file": "/lib/ENVZN.headers",
             "module": "ENVZN", "position": {"line": 2397, "character": 0},
             "members": [
                 {"name": "append", "kind": "method", "type": "STATUS",
                  "position": {"line": 2400, "character": 4}},
                 {"name": "equals", "kind": "method", "type": "boolean",
                  "position": {"line": 2401, "character": 4}},
                 {"name": "equals", "kind": "method", "type": "boolean",
                  "position": {"line": 2402, "character": 4}},
             ]},
        ],
    }


PATH = Path("/m/JsonWriter.ev")


class TestKeywordSource(unittest.TestCase):
    """The catalog is DERIVED, never hand-kept — that is the whole point."""

    def test_it_comes_from_the_same_extraction_as_the_grammars(self):
        gen = completion._generate_module()
        by_cat, type_names, _o, _s = gen._derive()
        labels = {i["label"] for i in completion.keyword_items()}
        for words in by_cat.values():
            self.assertTrue(set(words) <= labels, "a keyword bucket went missing")
        self.assertTrue(set(type_names) <= labels, "a type name went missing")

    def test_core_keywords_and_primitives_are_offered(self):
        labels = {i["label"] for i in completion.keyword_items()}
        for word in ("CLASS", "METHOD", "IF", "RETURN", "int32", "String", "boolean"):
            self.assertIn(word, labels)

    def test_keywords_carry_a_readable_category(self):
        items = {i["label"]: i for i in completion.keyword_items()}
        self.assertEqual(items["IF"]["detail"], "control flow")
        self.assertEqual(items["int32"]["detail"], "type")


class TestIdentifierContext(unittest.TestCase):
    def items(self, line="        DYN", char=None):
        return completion.complete(doc(), PATH, line,
                                   len(line) if char is None else char, 30)

    def test_keywords_and_declarations_are_both_offered(self):
        labels = {i["label"] for i in self.items()}
        self.assertIn("CLASS", labels)
        self.assertIn("JsonWriter", labels)
        self.assertIn("DynamicString", labels)

    def test_no_duplicate_labels(self):
        """A kernel type arrives twice — a curated KERNEL_TYPES entry and a
        declaration — and a doubled row looks like a broken editor."""
        labels = [i["label"] for i in self.items()]
        self.assertEqual(len(labels), len(set(labels)))

    def test_the_declaration_entry_wins_over_the_bare_type_name(self):
        entry = next(i for i in self.items() if i["label"] == "DynamicString")
        self.assertIn("ENVZN", entry["detail"])

    def test_it_works_with_no_symbol_document(self):
        items = completion.complete(None, PATH, "    CLA", 7, 3)
        self.assertIn("CLASS", {i["label"] for i in items})


class TestMemberContext(unittest.TestCase):
    def items(self, line, line_no=60):
        return completion.complete(doc(), PATH, line, len(line), line_no)

    def test_a_bare_dot_offers_the_enclosing_classs_members(self):
        labels = [i["label"] for i in self.items("        .")]
        self.assertIn("out", labels)
        self.assertIn("putNull", labels)
        self.assertNotIn("CLASS", labels, "keywords must not pollute a member list")

    def test_a_field_arrow_resolves_through_the_declared_type(self):
        labels = [i["label"] for i in self.items("        .out->")]
        self.assertIn("append", labels)
        self.assertNotIn("out", labels, "these are DynamicString's members, not JsonWriter's")

    def test_a_named_type_offers_its_members(self):
        self.assertIn("append",
                      [i["label"] for i in self.items("        DynamicString.")])

    def test_members_carry_their_declared_type_as_detail(self):
        out = next(i for i in self.items("        .") if i["label"] == "out")
        self.assertEqual(out["detail"], "DynamicString")

    def test_members_sort_above_everything_else(self):
        for item in self.items("        ."):
            self.assertTrue(item["sortText"].startswith("0"))

    def test_a_mangled_operator_name_is_never_offered(self):
        """`METHOD operator [](…)` is stored as `__op_index__`. Offering that
        would be offering a name the developer cannot type."""
        self.assertNotIn("__op_index__",
                         [i["label"] for i in self.items("        .")])

    def test_overloads_collapse_to_one_entry(self):
        """The export has no parameter lists, so two `equals` render as the same
        line twice — noise, not a choice."""
        labels = [i["label"] for i in self.items("        DynamicString.")]
        self.assertEqual(labels.count("equals"), 1)

    def test_an_unresolvable_receiver_offers_nothing(self):
        """A local's type is not in the symbol tables. Silence beats a
        confidently wrong member list."""
        self.assertEqual(self.items("        someLocal->"), [])

    def test_an_unknown_type_name_offers_nothing(self):
        self.assertEqual(self.items("        NoSuchType."), [])


class TestReceiverParsing(unittest.TestCase):
    def resolve(self, line):
        return completion.resolve_receiver(doc(), PATH, line, len(line), 60)

    def test_plain_text_is_not_a_member_context(self):
        _decl, is_member = self.resolve("        int32 x = 5")
        self.assertFalse(is_member)

    def test_dot_arrow_and_bare_dot_are_member_contexts(self):
        for line in ("        .", "        .out->", "        String."):
            _decl, is_member = self.resolve(line)
            self.assertTrue(is_member, f"{line!r} should be a member context")

    def test_a_partial_member_name_still_resolves_the_receiver(self):
        # `.out->app|` — the client filters by prefix; we still owe the list.
        decl, is_member = completion.resolve_receiver(
            doc(), PATH, "        .out->app", 14, 60)
        self.assertTrue(is_member)
        self.assertEqual(decl["name"], "DynamicString")


class TestEnclosingDeclaration(unittest.TestCase):
    def test_the_cursor_inside_a_class_finds_it(self):
        d = completion.enclosing_declaration(doc(str(PATH)), PATH, 60)
        self.assertEqual(d["name"], "JsonWriter")

    def test_above_every_declaration_finds_nothing(self):
        self.assertIsNone(
            completion.enclosing_declaration(doc(str(PATH)), PATH, 2))

    def test_declarations_in_other_files_are_ignored(self):
        self.assertIsNone(
            completion.enclosing_declaration(doc(), Path("/m/Other.ev"), 60))


class TestThroughTheServer(unittest.TestCase):
    def test_capability_is_advertised_with_trigger_characters(self):
        proc = subprocess.Popen([sys.executable, str(LSP / "server.py")],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            conn = Connection(proc.stdout, proc.stdin)
            conn.write({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {}})
            caps = conn.read()["result"]["capabilities"]["completionProvider"]
            self.assertEqual(sorted(caps["triggerCharacters"]), [".", ">"])
            conn.write({"jsonrpc": "2.0", "id": 2, "method": "textDocument/completion",
                        "params": {"textDocument": {"uri": "file:///none.ev"},
                                   "position": {"line": 0, "character": 0}}})
            reply = conn.read()
            self.assertEqual(reply["id"], 2)
            self.assertEqual(reply["result"], {"isIncomplete": False, "items": []})
        finally:
            proc.kill()
            proc.wait(timeout=5)
            for pipe in (proc.stdin, proc.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass

    def test_a_real_buffer_completes_its_own_fields(self):
        if not analysis.evc_path().exists():
            self.skipTest("bin/evc not present")
        if not (analysis.libs_dir() / "ENVZN.headers").exists():
            self.skipTest("kernel not staged")
        import server as srv
        s = srv.Server(Connection(io.BytesIO(), io.BytesIO()))
        f = ROOT / "Json" / "src" / "JsonWriter.ev"
        uri = f.as_uri()
        s.dispatch("textDocument/didOpen", None, {"textDocument": {
            "uri": uri, "languageId": "envzn", "version": 1, "text": ""}})
        line_no = next(i for i, l in enumerate(f.read_text().splitlines())
                       if "MODIFY METHOD" in l) + 1
        got = s.completion({"textDocument": {"uri": uri},
                            "position": {"line": line_no, "character": 9}})
        # the buffer's own line is real code; ask on a `.` we synthesise instead
        items = completion.complete(s.symbols_for(uri), f, "        .", 9, line_no)
        self.assertIn("out", [i["label"] for i in items])
        self.assertIsInstance(got["items"], list)


if __name__ == "__main__":
    unittest.main(verbosity=2)
