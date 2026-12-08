# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/spec_trace.py — envzn-spec trace
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A flag and a printline. The `# spec:<slug>` emitter markers are mechanically
# rewritten into `_spec_trace("<slug>", <expr>)` calls (a comment can't print).
# Tracing OFF (env unset) → `return value`, byte-identical normal builds.
# Tracing ON (EV_SPEC_TRACE=<path>) → write one TSV line per emit:
#     <marker> \t <cpp> \t <ast-node> \t <file:line>
# then return value unchanged. The IrEmitter records each line's node + source
# span through `trace_ir` at its emit_expr/emit_stmt dispatch (no-op when off).
# ─────────────────────────────────────────────────────────────────────────────
import os
import threading

_PATH = os.environ.get("EV_SPEC_TRACE")
_F = open(_PATH, "a") if _PATH else None
_cur = threading.local()


def _spec_trace(slug, value):
    """Does:    writes one spec-trace TSV line for an emitted fragment and returns the
             fragment unchanged.
    When:    cxx_emit/kernel_headers, at each `# spec:<slug>` marker; trace_ir.
    Expects: slug: the marker name. value: the emitted C++ text, or a tuple whose first
             element is that text.
    Returns: `value`, unchanged.
    Mutates: appends one tab-separated `<slug> <cpp> <node> <file:line>` line to the
             EV_SPEC_TRACE file; node and location are the last ones trace_ir recorded on
             this thread, or empty.
    Fails:   does nothing but return `value` when EV_SPEC_TRACE is unset.
    Errors:  none of its own; an error writing the trace file propagates.
    """
    if _F is not None:
        cpp = (
            value[0] if isinstance(value, tuple) and value and isinstance(value[0], str) else value
        )
        _F.write(f"{slug}\t{cpp!r}\t{getattr(_cur, 'node', '')}\t{getattr(_cur, 'loc', '')}\n")
    return value


def trace_ir(node, value):
    """Does:    records the lowered C++ of one IR node under slug `ir-<IrNodeType>`, with
             the node's source location.
    When:    IrEmitter.emit_expr and emit_stmt in cxx_emit/emitter/shell.py, on each
             dispatch result.
    Expects: node: the IR node just emitted. value: its emitted C++ text.
    Returns: `value`, unchanged.
    Mutates: this thread's current node name and `file:line`, then the trace file, through
             _spec_trace.
    Fails:   identity when tracing is off — zero impact on an ordinary build.
    Errors:  none of its own; an error writing the trace file propagates.

    Second-gen (IrEmitter) trace point: col 14 (second-gen) joins to col 10 (first-gen)
    by file:line.
    """
    if _F is None:
        return value
    sp = getattr(node, "span", None)
    f = getattr(sp, "file", "") or ""
    ln = getattr(sp, "line", 0) or 0
    _cur.node = type(node).__name__
    _cur.loc = f"{f}:{ln}" if f else f":{ln}"
    return _spec_trace(f"ir-{type(node).__name__}", value)
