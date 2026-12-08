"""LSP base protocol — Content-Length framing over JSON-RPC 2.0.

Pure stdlib, by decision (DESIGN_QUEUE #30, 2026-08-09): the whole of the
framing is what you see below, so a `pygls` dependency in the `curl|sh`
toolchain installer would buy nothing. Measured in the Phase 1 spike at 94
lines end to end, 22 ms round trip.

The transport is deliberately separate from every Envzn concept — it knows
about bytes, headers and JSON, and nothing about diagnostics, so the protocol
tests can drive it with no compiler present.
"""
from __future__ import annotations

import json
from typing import Any, BinaryIO


class Connection:
    """One stdio LSP connection."""

    def __init__(self, stdin: BinaryIO, stdout: BinaryIO):
        self._in = stdin
        self._out = stdout

    # ── reading ────────────────────────────────────────────────────────────
    def read(self) -> dict | None:
        """The next message, or None at EOF.

        Headers are ASCII and case-insensitive per the spec; only
        Content-Length is load-bearing (Content-Type has one legal value).
        """
        headers: dict[str, str] = {}
        while True:
            line = self._in.readline()
            if not line:
                return None
            line = line.strip()
            if not line:                        # blank line ends the headers
                break
            key, _, val = line.decode("ascii", "replace").partition(":")
            headers[key.strip().lower()] = val.strip()

        try:
            length = int(headers.get("content-length", 0))
        except ValueError:
            return None
        if length <= 0:
            # A header block with no body is not a message. Returning a
            # sentinel rather than None keeps EOF ("client is gone") distinct
            # from junk ("skip it and carry on").
            return {}
        body = self._in.read(length)
        if body is None or len(body) < length:  # truncated: treat as EOF
            return None
        try:
            msg = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {}
        return msg if isinstance(msg, dict) else {}

    # ── writing ────────────────────────────────────────────────────────────
    def write(self, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._out.write(b"Content-Length: %d\r\n\r\n" % len(body))
        self._out.write(body)
        self._out.flush()

    def respond(self, req_id: Any, result: Any) -> None:
        self.write({"jsonrpc": "2.0", "id": req_id, "result": result})

    def error(self, req_id: Any, code: int, message: str) -> None:
        self.write({"jsonrpc": "2.0", "id": req_id,
                    "error": {"code": code, "message": message}})

    def notify(self, method: str, params: dict) -> None:
        self.write({"jsonrpc": "2.0", "method": method, "params": params})


# JSON-RPC error codes used by this server (LSP reserves -32800..-32899).
METHOD_NOT_FOUND = -32601
INVALID_REQUEST = -32600
