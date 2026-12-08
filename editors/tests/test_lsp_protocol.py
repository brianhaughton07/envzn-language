#!/usr/bin/env python3
"""Protocol + lifecycle tests for the Envzn language server (#30 Phase 2).

These drive the real server over a pipe, exactly as an editor does. No compiler
is needed for most of them — that separation is why the transport is its own
module.

    python3 editors/tests/test_lsp_protocol.py     # or: pytest
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LSP = ROOT / "editors" / "lsp"
sys.path.insert(0, str(LSP))

import analysis                    # noqa: E402
from protocol import Connection    # noqa: E402


def framed(payload: dict) -> bytes:
    body = json.dumps(payload).encode("utf-8")
    return b"Content-Length: %d\r\n\r\n" % len(body) + body


class TestFraming(unittest.TestCase):
    def roundtrip(self, payload: dict):
        out = io.BytesIO()
        Connection(io.BytesIO(framed(payload)), out).write(payload)
        return Connection(io.BytesIO(out.getvalue()), io.BytesIO()).read()

    def test_write_then_read_is_identity(self):
        msg = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        self.assertEqual(self.roundtrip(msg), msg)

    def test_utf8_body_length_is_bytes_not_characters(self):
        # A 2-byte character must not truncate the body by one byte.
        msg = {"jsonrpc": "2.0", "method": "x", "params": {"s": "héllo ✓"}}
        self.assertEqual(self.roundtrip(msg), msg)

    def test_headers_are_case_insensitive(self):
        raw = b'content-length: 2\r\n\r\n{}'
        self.assertEqual(Connection(io.BytesIO(raw), io.BytesIO()).read(), {})

    def test_extra_headers_are_ignored(self):
        body = b'{"jsonrpc":"2.0"}'
        raw = (b"Content-Length: %d\r\n" % len(body) +
               b"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n\r\n"
               + body)
        self.assertEqual(Connection(io.BytesIO(raw), io.BytesIO()).read(),
                         {"jsonrpc": "2.0"})

    def test_eof_reads_none_but_junk_reads_empty(self):
        # The distinction matters: None means the client is gone (stop), {}
        # means one bad frame (carry on).
        self.assertIsNone(Connection(io.BytesIO(b""), io.BytesIO()).read())
        raw = b"Content-Length: 7\r\n\r\nnotjson"
        self.assertEqual(Connection(io.BytesIO(raw), io.BytesIO()).read(), {})

    def test_truncated_body_is_eof_not_a_hang(self):
        raw = b"Content-Length: 100\r\n\r\n{}"
        self.assertIsNone(Connection(io.BytesIO(raw), io.BytesIO()).read())


class TestLifecycle(unittest.TestCase):
    """Drive the actual server process over stdio."""

    def setUp(self):
        self.proc = subprocess.Popen(
            [sys.executable, str(LSP / "server.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.conn = Connection(self.proc.stdout, self.proc.stdin)

    def tearDown(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        for pipe in (self.proc.stdin, self.proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass

    def send(self, payload):
        self.conn.write(payload)

    def test_initialize_shutdown_exit(self):
        self.send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {"processId": None, "capabilities": {}}})
        init = self.conn.read()
        caps = init["result"]["capabilities"]
        self.assertEqual(init["id"], 1)
        self.assertTrue(caps["textDocumentSync"]["openClose"])
        self.assertEqual(caps["textDocumentSync"]["change"], 0)
        self.assertEqual(caps["positionEncoding"], "utf-16")

        self.send({"jsonrpc": "2.0", "id": 2, "method": "shutdown"})
        self.assertEqual(self.conn.read()["id"], 2)
        self.send({"jsonrpc": "2.0", "method": "exit"})
        self.assertEqual(self.proc.wait(timeout=10), 0)

    def test_unknown_request_is_answered_not_ignored(self):
        # An unanswered request hangs the client forever. `rename` is not in V1
        # at all — this used to use `hover`, which Phase 3 then implemented, and
        # the test caught the change rather than quietly passing.
        self.send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {}})
        self.conn.read()
        self.send({"jsonrpc": "2.0", "id": 7, "method": "textDocument/rename",
                   "params": {}})
        reply = self.conn.read()
        self.assertEqual(reply["id"], 7)
        self.assertIn("error", reply)

    def test_hover_and_code_action_answer_even_with_nothing_analysed(self):
        """Phase 3 methods are always answered — null and [] are valid replies,
        and an editor that gets neither hangs."""
        self.send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {}})
        self.conn.read()
        self.send({"jsonrpc": "2.0", "id": 8, "method": "textDocument/hover",
                   "params": {"textDocument": {"uri": "file:///none.ev"},
                              "position": {"line": 0, "character": 0}}})
        self.assertIsNone(self.conn.read()["result"])

    def test_unknown_notification_is_silently_tolerated(self):
        self.send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {}})
        self.conn.read()
        self.send({"jsonrpc": "2.0", "method": "$/setTrace",
                   "params": {"value": "off"}})
        self.send({"jsonrpc": "2.0", "id": 2, "method": "shutdown"})
        self.assertEqual(self.conn.read()["id"], 2)

    def test_a_file_outside_a_module_reports_unanalyzable_not_an_error(self):
        """The locked policy: say why, never guess. A guess here would be a
        single-file analysis, which invents E9026 on correct code."""
        self.send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {}})
        self.conn.read()
        stray = Path("/tmp/envzn-lsp-not-a-module/Main.ev")
        stray.parent.mkdir(parents=True, exist_ok=True)
        stray.write_text("MODULE Stray\n")
        self.send({"jsonrpc": "2.0", "method": "textDocument/didOpen",
                   "params": {"textDocument": {
                       "uri": stray.resolve().as_uri(), "languageId": "envzn",
                       "version": 1, "text": "MODULE Stray\n"}}})
        note = self.conn.read()
        self.assertEqual(note["method"], "textDocument/publishDiagnostics")
        diags = note["params"]["diagnostics"]
        self.assertEqual(len(diags), 1)
        self.assertEqual(diags[0]["severity"], 2, "must be a warning, not an error")
        self.assertIn("no Envzn module manifest", diags[0]["message"])


class TestEndToEnd(unittest.TestCase):
    """The Phase 2 acceptance criterion, driven exactly as an editor drives it."""

    # The entry point is named in the manifest and its class IMPLEMENTS TaskStarter;
    # the old `entrypoint.json` beside it now stops the build at E9032 before the
    # type error this test is about.
    SRC = ('MODULE acc\n\nCLASS Main IMPLEMENTS TaskStarter {\n'
           '    METHOD start() RETURNS STATUS {\n'
           '        int32 x = "hi"\n        RETURN (SUCCESS)\n    }\n}\n')

    def setUp(self):
        sys.path.insert(0, str(LSP))
        if not analysis.evc_path().exists():
            self.skipTest("bin/evc not present")
        if not (analysis.libs_dir() / "ENVZN.headers").exists():
            self.skipTest("kernel not staged — run `make install`")
        import shutil
        import tempfile
        self.work = Path(tempfile.mkdtemp(prefix="envzn-lsp-e2e-")) / "acc"
        self.work.mkdir(parents=True)
        (self.work / "Main.ev").write_text(self.SRC)
        (self.work / "acc.json").write_text(json.dumps(
            {"name": "acc", "version": "0.1.0", "target": "executable",
             "language_version": "2.0", "entrypoint": "acc::Main::start"}))
        self._shutil = shutil
        self.proc = subprocess.Popen(
            [sys.executable, str(LSP / "server.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.conn = Connection(self.proc.stdout, self.proc.stdin)
        self.conn.write({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                         "params": {}})
        self.conn.read()

    def tearDown(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        for pipe in (self.proc.stdin, self.proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass
        self._shutil.rmtree(self.work.parent, ignore_errors=True)

    def publishes_for(self, uri: str, limit: int = 12) -> dict:
        """One analysis publishes for EVERY file the module reported on — the
        buffer, its siblings, and the manifest (module-scope codes are anchored
        there). So a client reads until it sees its own uri; assuming ours
        arrives first is ordering luck, not a contract."""
        for _ in range(limit):
            msg = self.conn.read()
            self.assertIsNotNone(msg, "server closed the stream")
            if msg.get("method") == "textDocument/publishDiagnostics" \
                    and msg["params"]["uri"] == uri:
                return msg
        self.fail(f"no publishDiagnostics for {uri} within {limit} messages")

    def open(self):
        uri = (self.work / "Main.ev").as_uri()
        self.conn.write({"jsonrpc": "2.0", "method": "textDocument/didOpen",
                         "params": {"textDocument": {
                             "uri": uri, "languageId": "envzn", "version": 1,
                             "text": self.SRC}}})
        return uri, self.publishes_for(uri)

    def test_a_type_error_is_published_against_the_clients_uri(self):
        uri, note = self.open()
        self.assertEqual(note["method"], "textDocument/publishDiagnostics")
        self.assertEqual(note["params"]["uri"], uri)
        codes = [d["code"] for d in note["params"]["diagnostics"]]
        self.assertIn("E2002", codes, f"expected the type error; got {codes}")

    def test_the_published_diagnostic_has_something_to_underline(self):
        _, note = self.open()
        err = next(d for d in note["params"]["diagnostics"]
                   if d["code"] == "E2002")
        self.assertNotEqual(err["range"]["start"], err["range"]["end"],
                            "a zero-width range gives the editor no squiggle")

    def test_fixing_the_error_and_saving_clears_it(self):
        uri, _ = self.open()
        (self.work / "Main.ev").write_text(
            self.SRC.replace('int32 x = "hi"', 'int32 x = 5'))
        self.conn.write({"jsonrpc": "2.0", "method": "textDocument/didSave",
                         "params": {"textDocument": {"uri": uri}}})
        note = self.publishes_for(uri)
        codes = [d["code"] for d in note["params"]["diagnostics"]]
        self.assertNotIn("E2002", codes, "a stale squiggle is a lie")


class TestUriRoundTrip(unittest.TestCase):
    def test_uri_round_trip_survives_spaces(self):
        p = Path("/tmp/a b/c.ev")
        # `to_uri` resolves, and on macOS `/tmp` is a symlink to `/private/tmp`,
        # so the round trip preserves the REAL path, not the spelling. That gap
        # is exactly why the server republishes under the client's own uri
        # (`Server.client_uri`) instead of its own.
        self.assertEqual(analysis.from_uri(analysis.to_uri(p)), p.resolve())

    def test_server_prefers_the_clients_spelling_of_a_uri(self):
        sys.path.insert(0, str(LSP))
        import server as srv
        s = srv.Server(Connection(io.BytesIO(), io.BytesIO()))
        client_uri = "file:///tmp/envzn-lsp-symlink-probe/Main.ev"
        real = Path("/tmp/envzn-lsp-symlink-probe/Main.ev")
        real.parent.mkdir(parents=True, exist_ok=True)
        real.write_text("MODULE P\n")
        s.open_docs[str(real.resolve())] = client_uri
        # The compiler will report the RESOLVED path; we must publish under the
        # unresolved uri the editor gave us, or the squiggle never appears.
        self.assertEqual(s.client_uri(str(real.resolve())), client_uri)
        self.assertNotEqual(analysis.to_uri(real), client_uri)


if __name__ == "__main__":
    unittest.main(verbosity=2)
