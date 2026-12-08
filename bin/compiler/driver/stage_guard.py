# compiler/driver/stage_guard.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""THE generic catch-all (E9039): the one place an exception escaping lowering,
verification or emission becomes a located diagnostic instead of a Python
traceback. It lives outside `cxx_emit/` because none of it is about C++: the
LLVM emitter will sit under the same guard. It is now the one diagnostic site
outside analyze/ and verify/; `cxx_emit/` and `evir/` hold none.

It is deliberately construct-agnostic: it knows nothing about WHAT failed, only
WHERE, when the failure carries a node. A genuine CES diagnostic
(RecoverableError) raised upstream passes through untouched — never masked."""

import dataclasses
from contextlib import contextmanager

# How far below the failing node the location search descends before giving up.
_MAXIMUM_SEARCH_DEPTH = 6


def _child_nodes(node):
    """Does:    yields the dataclass nodes held directly in `node`'s fields, in field order.
    When:    _first_descendant_with_line_and_column and _first_descendant_line, one level at
             a time.
    Expects: node: a dataclass instance.
    Returns: a generator of child nodes. Strings, bytes and numbers are leaves, not nodes; a
             list or tuple field contributes each dataclass element it holds; None is skipped.
    Mutates: nothing.
    Fails:   never; a node with no dataclass children yields nothing.
    Errors:  TypeError from dataclasses.fields when `node` is not a dataclass; both callers
             check first.
    """
    for field in dataclasses.fields(node):
        value = getattr(node, field.name, None)
        if value is None or isinstance(value, (str, bytes, int, float, bool)):
            continue
        for item in value if isinstance(value, (list, tuple)) else (value,):
            if dataclasses.is_dataclass(item):
                yield item


def _first_descendant_with_line_and_column(node, _depth: int = 0):
    """Does:    finds the first node at or below `node` that carries BOTH a line and a column,
             searched breadth-first and depth-capped.
    When:    _report_as_unlowerable_construct, to give E9039 a caret and an extent (`at=`) and
             a file when the failing node has none.
    Expects: node: the failing AST or IR node, or None, or anything else. _depth: the
             recursion depth; callers leave it at 0.
    Returns: the located node; None when there is none, when `node` is None or not a
             dataclass, or past _MAXIMUM_SEARCH_DEPTH.
    Mutates: nothing.
    Fails:   returns None when nothing below carries both.
    Errors:  never.

    `_first_descendant_line` recovers a line and throws the column
    away, so E9039 — the case that motivated this whole workstream — reported
    `file.ev:144:0` where every other migrated diagnostic reports a range.
    Returning the NODE instead of the number lets the reporter take `at=`, which
    is what supplies the caret and the extent.

    A node with a line but no column is deliberately not accepted here: the
    caller still falls back to `_first_descendant_line` for those, so this can
    only ever ADD precision.
    """
    # Past the depth cap, or not a node at all: nothing to search.
    if node is None or _depth > _MAXIMUM_SEARCH_DEPTH:
        return None
    if not dataclasses.is_dataclass(node):
        return None
    if (getattr(node, "line", 0) or 0) and (getattr(node, "col", 0) or 0):
        return node
    children = []
    for child in _child_nodes(node):
        # Breadth-first: a child that is located itself beats anything deeper.
        if (getattr(child, "line", 0) or 0) and (getattr(child, "col", 0) or 0):
            return child
        children.append(child)
    # Only once this level has no located node does the search go one level down.
    for child in children:
        found = _first_descendant_with_line_and_column(child, _depth + 1)
        if found is not None:
            return found
    return None


def _first_descendant_line(node, _depth: int = 0) -> int:
    """Does:    finds the first nonzero `line` BELOW `node`, breadth-first, depth-capped.
    When:    _report_as_unlowerable_construct, when neither the failing node nor its span
             carries a line; tests/test_e9039_line_recovery.py.
    Expects: node: the failing node, or None, or anything else. _depth: the recursion depth;
             callers leave it at 0.
    Returns: the line as an int; 0 when there is none, when `node` is None or not a
             dataclass, or past _MAXIMUM_SEARCH_DEPTH. The node's own line is the caller's
             first choice, so this looks only at its descendants.
    Mutates: nothing.
    Fails:   returns 0 when no descendant has a line.
    Errors:  never.

    `_NodeMeta` (ast_nodes.py) declares only `source_file` and
    `was_parenthesized`, so `line` exists only on the nodes whose parser branch
    bothered to set it — 49 of 103 AST dataclasses have none, `MethodCallExpr`
    among them. The E9039 catch-all therefore reported `file.ev:0:0` for an
    ordinary typo, **while the real line sat one level down**: the failing node
    was `MethodCallExpr(obj=VarRef(name='unit', line=7), ...)`.

    This does not make E9039 a good message — it still says "report the case to
    the Envzn team" for a stale method name — but a real line beats line 0, and
    it improves every future E9039. Giving every node a span removes the need;
    until then this is the cheap recovery. Retire it when
    `test_spans.py` requires a span on every diagnostic-bearing node.
    """
    # Past the depth cap, or not a node at all: no line to recover.
    if node is None or _depth > _MAXIMUM_SEARCH_DEPTH:
        return 0
    if not dataclasses.is_dataclass(node):
        return 0
    children = []
    for child in _child_nodes(node):
        child_line = getattr(child, "line", 0) or 0
        # Breadth-first: the nearest child with a line wins.
        if child_line:
            return int(child_line)
        children.append(child)
    # Only once this level is dry does the search go one level down.
    for child in children:
        descendant_line = _first_descendant_line(child, _depth + 1)
        if descendant_line:
            return descendant_line
    return 0


def _report_as_unlowerable_construct(program, target, exception):
    """Does:    turns a non-CES exception that escaped lowering, verification or emission into
             the located E9039 catch-all.
    When:    lowering_guard, on any exception raised inside its block.
    Expects: program: the Program being built, for its `source_file`. target: the emit
             target, for its `source_file`. exception: the exception that escaped.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E9039, fatal, so the build fails, located from the failing node's span, its
             own line and file, or its nearest located descendant. A RecoverableError (a
             clean CES diagnostic) and a FallbackFired (the census instrument, whose message
             names the site) are re-raised untouched. With no CES engine (a test, a tool)
             the original exception is re-raised.
    """
    from compiler.common import ces
    from compiler.common.ces import RecoverableError, file_of
    from compiler.cxx_emit.fallback_census import FallbackFired

    # Already a clean, located diagnostic: pass it on untouched, never masked.
    if isinstance(exception, RecoverableError):
        raise exception
    # FallbackFired is an INSTRUMENT, not a lowering failure. Laundering it into
    # E9039 replaces its message — which names the site — with a generic string,
    # so `run_fallback_census.sh`'s strict phase greps for a name that is never
    # there and reports PASS no matter what fires. That is the vacuous-pass trap
    # the census exists to close, reproduced inside the census itself. Let it out
    # unchanged; strict mode is opt-in, so no ordinary build can reach this.
    if isinstance(exception, FallbackFired):
        raise exception
    failing_node = getattr(exception, "node", None)  # IrBuildError carries the AST node;
    failing_span = getattr(failing_node, "span", None)  # a ShapeMismatchError carries an IR node
    # An IR span states `start_line` / `start_col`; an AST node, `line` / `col`.
    line = (
        getattr(failing_span, "start_line", 0)
        or getattr(failing_span, "line", 0)
        or getattr(failing_node, "line", 0)
        or _first_descendant_line(failing_node)
        or 0
    )
    # THE NODE'S OWN FILE FIRST. `program.source_file` is EMPTY for the merged
    # multi-file program (driver/module_build.py merges one Program from many `.ev`), so
    # relying on it printed `at :173:28` — a line and column against no file at
    # all, precise and unnavigable. `ces.file_of` reads the node's own
    # `source_file` (or its IR span's `file`) and exists for exactly this.
    located_descendant = _first_descendant_with_line_and_column(failing_node)
    source_file = (
        getattr(failing_span, "file", "")
        or file_of(failing_node)
        or (file_of(located_descendant) if located_descendant else "")
        or getattr(program, "source_file", "")
        or getattr(target, "source_file", "")
        or ""
    )
    detail = getattr(exception, "detail", None)  # ShapeMismatchError supplies the shapes
    # Recover a COLUMN and an extent too, not just a line. This is
    # the acceptance case for spans: it used to report
    # `Main.ev:0:0` for an ordinary typo, and reporting `:144:0` was only half
    # the fix. `at=` supplies the caret and the range; when no descendant
    # carries a column the reporter degrades to the point form as before.
    column = getattr(failing_span, "start_col", 0) or (
        (getattr(located_descendant, "col", 0) or 0) if located_descendant is not None else 0
    )
    # A normal build has a CES engine, which turns this into E9039 and raises.
    if ces._ces is not None:
        ces._ces.report_fatal(
            9039, source_file, line, column, at=located_descendant, detail=detail
        )  # raises RecoverableError
    # No CES engine (a test, a tool): surface the original exception.
    raise exception


@contextmanager
def lowering_guard(program, target):
    """Does:    runs its block so that an exception escaping lowering becomes a located E9039
             diagnostic instead of a Python traceback.
    When:    driver/lowering_sequence.lower_and_verify around lower, verify and sidecar; the
             pipeline's module and single-file builds around the dispatch plan and each
             unit's render_text.
    Expects: program: the Program being built. target: the emit target in play.
    Returns: a context manager; it yields nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  E9039, fatal, so the build fails, for any non-CES exception in the block
             (_report_as_unlowerable_construct); a RecoverableError and a FallbackFired pass
             through untouched.

    EXTRACTED, and the extraction is the point. The guard used to be
    two hand-written `try/except` blocks on the module path only; the kernel
    called `build_ir` directly, had no guard at all, and every raw traceback
    seen that day landed on a kernel build. The paths legitimately differ in
    what they EMIT; they never had reason to differ in how they FAIL. One helper,
    so a future entry point inherits the behaviour by construction rather than
    by memory.
    """
    try:
        yield
    except Exception as exception:  # noqa: BLE001 — the sanctioned generic catch-all
        _report_as_unlowerable_construct(program, target, exception)
