# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/over_retention_diagnostics.py — ARC over-retention advisory
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Best-effort, advisory liveness check (ENVZN_CONSTITUTION.md I.I.i):
#
#       W10091  memory:over-retention
#
#   A reference (`=@`-bound) local that is held but whose referent is pinned
#   longer than it needs to be — narrowing the binding frees the referent (or
#   drops the borrow) sooner. ARC makes this matter: an over-retained strong
#   handle keeps a refcounted object alive past its last use.
#
#   V1 scope (deliberately conservative — zero false positives): warn when a
#   `=@` reference local is *never read* after binding (bound-but-unused). That
#   is the unambiguous extreme of "held past its last use" (the last use is
#   never), and is position-independent, so block-scope shadowing cannot produce
#   a spurious warning. The broader "narrowable to an inner block" case — held
#   past a last use that DOES exist — is a future, more precise refinement; this
#   pass intentionally under-reports rather than risk noise on a warning.
#
#   Advisory only: W10091 never blocks compilation.
# ─────────────────────────────────────────────────────────────────────────────
"""ARC over-retention advisory — W10091 (best-effort, non-blocking)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.analyze.control_flow_scope import executable_bodies, index_for
from compiler.common import ces
from compiler.analyze.support import _iter_vardecls, _iter_var_refs

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _warn(code: int, src: str, line: int, msg: str) -> None:
    """Does:    reports an advisory warning and lets compilation continue.
    When:    _check_body, for each `=@` reference local never read.
    Expects: code: the warning number. src, line: its location. msg: the message used when no CES
             engine is active.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  W<code> through CES, a warning, then it returns. With no CES engine (the pass-unit
             harness) it raises a ValueError carrying msg and the code, so `run_pass` can capture
             it.
    """
    if ces._ces:
        ces._ces.report_warning(code, src, line, 0)
        return
    raise ValueError(f"line {line}: {msg} (W{code})")


def _check_body(body, src: str, also_read=frozenset()) -> None:
    """Does:    warns on every `=@`-bound reference local in a body that is never read.
    When:    diagnose_over_retention, once per executable body.
    Expects: body: a statement list, or None. src: the file to report against. also_read: names the
             dropped arm of a compile-time `WHEN T IS` reads, which count as read.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when the body binds no `=@` local. A rebind of the local is not a read:
             only VarRef nodes count.
    Errors:  W10091 for each unread reference local, through _warn; a warning. With no CES engine
             the first one raises ValueError.
    """
    body = body or []
    # Every `=@`-bound reference local declared anywhere in this body.
    ref_decls = [
        (s.name, getattr(s, "line", 0))
        for s in _iter_vardecls(body)
        if getattr(s, "op", "=") == "=@"
    ]
    if not ref_decls:
        return
    # Names read anywhere in the body. A `=@`/`=`/`:=` LHS is a bare string on
    # the decl/assign node, not a VarRef, so a rebind of the local does NOT
    # count as a read — only genuine reads (receivers, args, conditions,
    # RHS uses) surface as VarRef nodes here.
    read_names = {vr.name for vr in _iter_var_refs(body)}
    # A template instance keeps one arm of each compile-time `WHEN T IS`; a name
    # the dropped arm reads is still read in the source, and this advisory is
    # about the source (an instance is checked in full, but against its text).
    read_names |= set(also_read)
    for name, line in ref_decls:
        if name not in read_names:
            _warn(
                10091,
                src,
                line,
                f"reference '{name}' is bound with `=@` but never read — "
                f"the referent is retained for nothing; remove the binding "
                f"or narrow it to where it is used",
            )


def diagnose_over_retention(program: "Program", src: str = "", index=None) -> None:
    """Does:    walks every executable body (METHOD, INIT, extra INIT, CONVERSIONS operator,
             CLEANUP) for `=@` reference locals that are never read.
    When:    the analyzer pipeline, through the pass pipeline_definition registers with
             ctx.node_index; tests/test_over_retention.py, tests/test_templates_style_filter.py.
    Expects: program: the analyzed Program. src: the fallback source path, used when a class carries
             none. index: the node index, or None to build one through index_for.
    Returns: nothing.
    Mutates: nothing.
    Fails:   skips archetype classes, which are stand-ins, not code. An instance is checked in full;
             CES reports a finding once per place.
    Errors:  W10091 for each unread reference local; a warning, never blocking. With no CES engine
             the first one raises ValueError.

    Every executable body is walked — METHOD, INIT, CONVERSIONS operator and CLEANUP — and
    every warning names its class's file, not the program's.
    """
    index = index_for(program, index, src)
    for _owner, cls, body in executable_bodies(index):
        # An instance is checked in full; CES reports a finding
        # once per place. An archetype is a stand-in, not code.
        if getattr(cls, "is_archetype", False):
            continue
        also_read = getattr(cls, "dropped_arm_reads", frozenset()) | getattr(
            _owner, "dropped_arm_reads", frozenset()
        )
        _check_body(body, getattr(cls, "source_file", "") or src, also_read)
