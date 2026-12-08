# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/over_retention_diagnostics.py — ARC over-retention advisory
# (V1 ARC, 2026-05-29)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Best-effort, advisory liveness check (ENVZN_CONSTITUTION.md §9.1 / §9.5):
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
    """Dual-mode advisory: report through CES when live (non-blocking, then
    RETURN so compilation continues), and raise ValueError only in the
    pass-unit harness (ces._ces is None) so `run_pass` can capture the code."""
    if ces._ces:
        ces._ces.report_warning(code, src, line, 0)
        return
    raise ValueError(f"line {line}: {msg} (W{code})")


def _check_body(body, src: str, also_read=frozenset()) -> None:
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
    """Walk every executable body — METHOD, INIT, extra INIT, CONVERSIONS
    operator, CLEANUP — flagging `=@` reference locals that are never read
    (W10091, advisory). CLEANUP was read as `cleanup.body` on what is a
    statement list, so it was never checked; operators were never walked; and
    every warning named the program's file, not the class's (Phase 7 of 11,
    step 11)."""
    index = index_for(program, index, src)
    for _owner, cls, body in executable_bodies(index):
        # An instance is checked in full (Brian, 2026-10-15); CES reports a finding
        # once per place. An archetype is a stand-in, not code.
        if getattr(cls, "is_archetype", False):
            continue
        also_read = getattr(cls, "dropped_arm_reads", frozenset()) | getattr(
            _owner, "dropped_arm_reads", frozenset()
        )
        _check_body(body, getattr(cls, "source_file", "") or src, also_read)


# DEAD-CANDIDATE 2026-10-08 — the class-by-class loop replaced above.
#     for c in program.classes:
#         # BIND then test. `getattr(c, "init", None) is not None` does not
#         # narrow `c.init` for mypy — it narrows the temporary the getattr
#         # produced, which is then thrown away.
#         _init = getattr(c, "init", None)
#         if _init is not None:
#             _check_body(_init.body, src)
#         for ii in (getattr(c, "extra_inits", None) or []):
#             _check_body(getattr(ii, "body", None), src)
#         for m in (getattr(c, "methods", None) or []):
#             _check_body(getattr(m, "body", None), src)
#         cleanup = getattr(c, "cleanup", None)
#         if cleanup is not None:
#             _check_body(getattr(cleanup, "body", None), src)
