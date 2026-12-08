#!/usr/bin/env python3
"""The Envzn language server — DESIGN_QUEUE #30 Phase 2 (diagnostics).

    python3 editors/lsp/server.py            # stdio, as an editor launches it

Scope, deliberately: diagnostics on open and save. Hover, navigation,
completion and code actions are Phases 3–5; formatting is not in V1 at all (the
formatter moved to V3). What this server does, it does from the compiler's own
`--diagnostics=json` stream — it maps, it never re-derives.

Two behaviours are worth knowing before reading the code:

  * ANALYSIS IS PER MODULE, because Envzn is. One save analyses the whole module
    and publishes for every file in it, so an error you introduced in A.ev
    appears while you are looking at B.ev. Files that had diagnostics and no
    longer do are explicitly cleared — a stale squiggle is a lie.
  * WHEN IT CANNOT ANSWER, IT SAYS SO. No manifest, an unbuilt dependency, no
    staged kernel: one warning naming the missing precondition. Never a guess,
    because the guess (single-file analysis) invents errors in correct code.
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analysis                                            # noqa: E402
import completion                                          # noqa: E402
from protocol import Connection, METHOD_NOT_FOUND          # noqa: E402

SERVER_NAME = "envzn-lsp"
SERVER_VERSION = "0.1.0"

CAPABILITIES = {
    "capabilities": {
        # openClose + save only. On-type is Phase 3 territory at the earliest:
        # a half-typed buffer usually fails in the parser, and until #15's `at=`
        # coverage grows it produces one diagnostic, not a useful set.
        "textDocumentSync": {
            "openClose": True,
            "change": 0,                       # None — we never analyse a delta
            "save": {"includeText": False},
        },
        "positionEncoding": "utf-16",          # what diagnostic_json already emits
        # Phase 3. Both answer from records already in hand — no compiler call,
        # so they are instant and work with the editor's own cursor traffic.
        "hoverProvider": True,
        "codeActionProvider": {"codeActionKinds": ["quickfix"]},
        # Phase 4. Symbols ride the analysis run (+22 ms), so these are also
        # answered from cache — navigation never costs a compiler invocation.
        "documentSymbolProvider": True,
        "definitionProvider": True,
        "typeDefinitionProvider": True,
        # Phase 5. `.` and `>` (the tail of `->`) are Envzn's two member-access
        # openers; otherwise the client asks as the developer types identifiers.
        "completionProvider": {"triggerCharacters": [".", ">"],
                               "resolveProvider": False},
    },
    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
}


class Server:
    def __init__(self, conn: Connection, root: Path | None = None):
        self.conn = conn
        self.root = root or analysis.repo_root()
        # The client's OWN uri per open document, keyed by resolved real path.
        # The compiler reports resolved absolute paths; an editor may hold an
        # unresolved one (on macOS `/tmp` is a symlink to `/private/tmp`), and
        # diagnostics published under a uri the client does not recognise are
        # silently dropped. Publish under the client's spelling when we know it.
        self.open_docs: dict[str, str] = {}
        # What we last published, per uri. Hover and code actions are answered
        # from this rather than by re-running the compiler: the records already
        # carry the whole catalog entry and the fix, and a cursor move must not
        # cost a subprocess.
        self.published: dict[str, list[dict]] = {}
        # Phase 4: the symbol document per MODULE folder, and which module each
        # file belongs to. Keyed by module because that is the unit the compiler
        # exports — every file in it shares one document.
        self.module_symbols: dict[str, dict] = {}
        self.file_module: dict[str, str] = {}
        self.shutdown_requested = False

    # ── lifecycle ──────────────────────────────────────────────────────────
    def serve(self) -> int:
        while True:
            msg = self.conn.read()
            if msg is None:
                return 0
            if not msg:
                continue                       # junk frame; the client lives on
            method = msg.get("method")
            req_id = msg.get("id")
            try:
                done = self.dispatch(method, req_id, msg.get("params") or {})
            except Exception:                  # a handler must never kill the server
                self.log(f"internal error in {method}:\n{traceback.format_exc()}")
                if req_id is not None:
                    self.conn.respond(req_id, None)
                continue
            if done:
                return 0

    def dispatch(self, method: str | None, req_id, params: dict) -> bool:
        if method == "initialize":
            self.conn.respond(req_id, CAPABILITIES)
        elif method == "initialized":
            pass
        elif method == "shutdown":
            self.shutdown_requested = True
            self.conn.respond(req_id, None)
        elif method == "exit":
            return True
        elif method == "textDocument/didOpen":
            uri = (params.get("textDocument") or {}).get("uri")
            if uri:
                self.open_docs[str(analysis.from_uri(uri).resolve())] = uri
                self.analyze(uri)
        elif method == "textDocument/didSave":
            uri = (params.get("textDocument") or {}).get("uri")
            if uri:
                self.analyze(uri)
        elif method == "textDocument/hover":
            self.conn.respond(req_id, self.hover(params))
        elif method == "textDocument/codeAction":
            self.conn.respond(req_id, self.code_actions(params))
        elif method == "textDocument/completion":
            self.conn.respond(req_id, self.completion(params))
        elif method == "textDocument/documentSymbol":
            self.conn.respond(req_id, self.document_symbols(params))
        elif method == "textDocument/definition":
            self.conn.respond(req_id, self.goto(params, type_of=False))
        elif method == "textDocument/typeDefinition":
            self.conn.respond(req_id, self.goto(params, type_of=True))
        elif method == "textDocument/didClose":
            uri = (params.get("textDocument") or {}).get("uri")
            if uri:
                self.open_docs.pop(str(analysis.from_uri(uri).resolve()), None)
            # Leave published diagnostics alone: the file's problems did not
            # stop existing because the developer closed the tab.
        elif req_id is not None:
            # Unknown REQUESTS must be answered or the client waits forever.
            self.conn.error(req_id, METHOD_NOT_FOUND, f"unhandled: {method}")
        return False

    # ── analysis ───────────────────────────────────────────────────────────
    def analyze(self, uri: str) -> None:
        path = analysis.from_uri(uri)
        if path.suffix != ".ev":
            return
        try:
            folder = analysis.resolve_module(path, self.root)
            with tempfile.TemporaryDirectory(prefix="envzn-lsp-") as tmp:
                symbols_path = Path(tmp) / "symbols.json"
                records = analysis.run_lint(
                    folder, Path(tmp) / "diagnostics.json", self.root,
                    symbols_out=symbols_path, log=self.log)
                symbols = analysis.load_symbols(symbols_path)
            if symbols is not None:
                # Keep the previous document if this run produced none: a file
                # that stopped parsing should not also lose its outline.
                self.module_symbols[str(folder)] = symbols
            self.file_module[str(path.resolve())] = str(folder)
        except analysis.Unanalyzable as exc:
            self.publish(uri, [analysis.unanalyzable_diagnostic(str(exc))])
            return

        by_path = analysis.group_by_uri(records)

        # Not every record names a FILE. A module-scope diagnostic (E9032
        # "executable module requires an entry point") is reported against the
        # module — `data['evzn.uri']` is the module FOLDER — and publishing that
        # to a uri no document has means the developer never sees it. Anything
        # that is not a real file rides along with the buffer that triggered the run.
        orphans: list[dict] = []
        for key in [k for k in by_path if not Path(k).is_file()]:
            orphans.extend(by_path.pop(key))

        # Regroup by the uri we will PUBLISH under, merging as we go. Several
        # keys can land on one uri — the compiler reports resolved paths while
        # the orphan bucket is keyed by the buffer's own spelling — and
        # `publish` overwrites, so a second call for the same uri would drop the
        # first one's diagnostics entirely. That cost E1031 its squiggle: a
        # module-scope record published second and erased it.
        by_uri: dict[str, list[dict]] = {}
        source: dict[str, Path] = {}
        for file_path, diags in by_path.items():
            file_uri = self.client_uri(file_path)
            by_uri.setdefault(file_uri, []).extend(diags)
            source.setdefault(file_uri, Path(file_path))
        if orphans:
            own = self.client_uri(path)
            by_uri.setdefault(own, []).extend(orphans)
            source.setdefault(own, path)

        fresh: set[str] = set(by_uri)
        for file_uri, diags in by_uri.items():
            self.publish(file_uri, self.shape(source[file_uri], diags))

        # The module analysed cleanly for everything else it used to complain
        # about — clear those, including the buffer that triggered this run.
        # A NEW set, not a view: `publish` mutates `self.published` as we go.
        for stale in (set(self.published) | {uri}) - fresh:
            self.publish(stale, [])

    def shape(self, path: Path, diags: list[dict]) -> list[dict]:
        """Dedupe, widen zero-width ranges, cap, and admit the cap."""
        diags = analysis.dedupe(diags)
        try:
            source_lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            source_lines = []
        if source_lines and any(
                (d.get("range") or {}).get("start") ==
                (d.get("range") or {}).get("end") for d in diags):
            starts = analysis.token_starts(path, self.root)
            if starts:
                diags = [analysis.widen(d, source_lines, starts) for d in diags]

        total = len(diags)
        if total > analysis.MAX_PUBLISHED:
            kept = diags[:analysis.MAX_PUBLISHED]
            kept.append(analysis.truncation_notice(total - len(kept), total))
            return kept
        return diags

    # ── hover + code actions (Phase 3) ─────────────────────────────────────
    def hover(self, params: dict) -> dict | None:
        """The catalog entry behind the diagnostic under the cursor.

        Deliberately NOT a type-inspector: showing the inferred type of an
        arbitrary expression needs the symbol export Phase 4 opens, and a hover
        that answers sometimes-right is worse than one that answers narrowly.
        """
        uri = (params.get("textDocument") or {}).get("uri")
        pos = params.get("position") or {}
        return analysis.hover_at(self.published.get(uri, []), pos)

    def code_actions(self, params: dict) -> list[dict]:
        """Quick fixes for the selection — the compiler's own edits, forwarded.

        Thin today by construction: 7 of 593 codes carry a fix
        (`docs/FIX_TRIAGE_LEDGER.md`), and the ledger grows under DESIGN_QUEUE
        #60. Everything wired here gets more useful as that sweep lands, with no
        further change to this server.
        """
        uri = (params.get("textDocument") or {}).get("uri")
        rng = params.get("range") or {}
        if not uri:
            return []
        if not analysis.wants_quickfix(params.get("context")):
            return []          # the client asked for some other kind of action
        return analysis.code_actions(self.published.get(uri, []), rng, uri)

    # ── completion (Phase 5) ───────────────────────────────────────────────
    def completion(self, params: dict) -> dict:
        """Keywords and types always; members when the receiver is resolvable.

        Returned as an `isIncomplete: false` list — the set does not grow as the
        developer types, so the client may filter it locally instead of asking
        again on every keystroke.
        """
        uri = (params.get("textDocument") or {}).get("uri")
        pos = params.get("position") or {}
        empty = {"isIncomplete": False, "items": []}
        if not uri:
            return empty
        path = analysis.from_uri(uri)
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return empty
        line_no = pos.get("line", 0)
        line_text = lines[line_no] if line_no < len(lines) else ""
        items = completion.complete(self.symbols_for(uri), path, line_text,
                                    pos.get("character", 0), line_no)
        return {"isIncomplete": False, "items": items}

    # ── outline + navigation (Phase 4) ─────────────────────────────────────
    def symbols_for(self, uri: str | None) -> dict | None:
        """The symbol document covering `uri`, if its module has been analysed."""
        if not uri:
            return None
        folder = self.file_module.get(str(analysis.from_uri(uri).resolve()))
        return self.module_symbols.get(folder) if folder else None

    def document_symbols(self, params: dict) -> list[dict]:
        uri = (params.get("textDocument") or {}).get("uri")
        if not uri:
            return []
        return analysis.document_symbols(self.symbols_for(uri),
                                         analysis.from_uri(uri))

    def goto(self, params: dict, type_of: bool) -> list[dict]:
        """`definition` / `typeDefinition` for the identifier under the cursor.

        Name-based: the export carries declarations, not a reference index. All
        matches are returned rather than one guessed — the editor shows a picker
        and the developer, who can see the scope, chooses.
        """
        uri = (params.get("textDocument") or {}).get("uri")
        pos = params.get("position") or {}
        doc = self.symbols_for(uri)
        if not doc:
            return []
        try:
            lines = analysis.from_uri(uri).read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        line_no = pos.get("line", 0)
        if line_no >= len(lines):
            return []
        word = analysis.word_at(lines[line_no], pos.get("character", 0))
        return (analysis.type_definitions(doc, word) if type_of
                else analysis.definitions(doc, word))

    # ── output ─────────────────────────────────────────────────────────────
    def client_uri(self, path: str | Path) -> str:
        """The uri the CLIENT uses for `path`, falling back to ours.

        See `open_docs`: the compiler resolves symlinks and the editor may not,
        and a mismatch means the editor quietly ignores the publish.
        """
        # Only real files reach here (a non-file key is an orphan, published under the
        # buffer), so a missing module location falls back to the path's own uri.
        try:
            resolved = str(Path(path).resolve())
        except OSError:
            return analysis.to_uri(path) or Path(path).as_uri()
        return (self.open_docs.get(resolved) or analysis.to_uri(path)
                or Path(resolved).as_uri())

    def publish(self, uri: str, diagnostics: list[dict]) -> None:
        self.conn.notify("textDocument/publishDiagnostics",
                         {"uri": uri, "diagnostics": diagnostics})
        if diagnostics:
            self.published[uri] = diagnostics
        else:
            self.published.pop(uri, None)

    def log(self, message: str) -> None:
        """window/logMessage type 1 = Error; visible in the editor's LSP log."""
        self.conn.notify("window/logMessage", {"type": 1, "message": message})


def main() -> int:
    conn = Connection(sys.stdin.buffer, sys.stdout.buffer)
    return Server(conn).serve()


if __name__ == "__main__":
    sys.exit(main())
