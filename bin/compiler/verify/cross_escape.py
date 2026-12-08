# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/cross_escape.py — discharging a DEPENDENCY's retention
# obligation at the call site (Phase 5, dependent (a) across a module seam).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.cross_escape
#
# `escape_flow._classify` answers PARAM for a field store whose source is a
# parameter, and declines it as "inter-procedural". That is not a gap in the
# classifier — it is the honest limit of a single-method view: the callee can say
# "I retain argument i", and only the CALLER knows what was passed. The reference
# walk records the same fact as a CONDITIONAL obligation.
#
# WHAT WAS MISSING WAS THE OTHER HALF. Until the `.evir` overlay made a dependency's
# bodies visible, a consumer could not know a dep method retained anything at all:
# `.headers` publishes signatures, and `.source =@ src` is a BODY fact. So this is the
# first check in the workstream that could not have been written before the sidecar,
# which makes it the one that tests whether the sidecar was worth building.
#
# THE SHAPE, from the corpus rather than from imagination:
#
#     binary[] kb := groupKeyBytes(keyIdx, i)              # a `Data` local, owned
#     BinaryWord kw = CREATE BinaryWord(kb, 0, kb.length)  # ENVZN: `.source =@ src`
#
# Six sites, all in `Data`, all into `ENVZN::BinaryWord.INIT`. ALL SIX ARE SAFE, and
# that is the point: `kb` is declared before `kw`, so reverse-declaration drop order
# kills the holder first. A check that fired on the PATTERN — "a local was handed into
# a retained position" — would have produced six false positives on its first run.
# This compares LIFETIMES instead, which is the same H4 question `lifetime.outlives`
# already answers for a `=@`: is a USE of the borrow reachable from a DROP of its
# owner. The borrow here was created by an ARGUMENT rather than by a `=@` statement,
# which is exactly the shape `loan_flow` structurally cannot see (gh #191).
#
# MEASURE-ONLY, and deliberately. `escape_flow` Part A proved 0 METHOD_LOCAL across the
# corpus BEFORE E3040 was wired, which is why enabling it was safe. The same order
# applies here and the number is already known: 6 sites, 0 unsafe.
# ─────────────────────────────────────────────────────────────────────────────
"""Compare a cross-module retained borrow against the lifetime of what it borrows."""

from __future__ import annotations

from .lifetime import outlives

_UNDECIDED = "CANNOT_DECIDE"


def _source_name(site) -> "str | None":
    """Does:    names the local a retain site borrows from, when it is a plain local.
    When:    verdict, before it compares the source's lifetime with the holder's.
    Expects: site: a retain site whose `source_key` is in loan_flow's vocabulary
             (`var:kb`, `self.f`, an element).
    Returns: the local's name (`var:kb` -> `kb`), or None for a field, an element or a
             missing key: their storage belongs to the aggregate and has no IrDrop of its
             own, so a lifetime comparison by name cannot answer them.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    key = getattr(site, "source_key", None) or ""
    return key[4:] if key.startswith("var:") and key.count(".") == 0 else None


def verdict(cfg, site) -> str:
    """Does:    decides whether a cross-module retained borrow outlives the local it borrows.
    When:    refwalk_shadow, measuring each site where a dependency's method retains an
             argument (measure-only: the verdict fires no diagnostic yet).
    Expects: cfg: the calling method's IR control-flow graph, or None. site: one retain
             site, with `holder` and `source_key`.
    Returns: "UNSAFE" when the holder is used after the source is dropped, so its retained
             `=@` points at freed storage; "SAFE" when it never is; "CANNOT_DECIDE" for an
             unbound holder, a non-local source, a source with no drop, or no CFG.
    Mutates: nothing.
    Fails:   answers CANNOT_DECIDE, never SAFE, when an input is missing: under THE RULING
             a missing input is a refusal, and "I could not tell" must never read as
             "I checked and it was fine".
    Errors:  never.
    """
    holder = getattr(site, "holder", None)
    source = _source_name(site)
    if not holder or not source or cfg is None:
        return _UNDECIDED

    got = outlives(cfg, owner=source, borrow=holder)
    if got != "UNSAFE":
        return got

    # SAME-BLOCK ORDERING, which `outlives` cannot express. Its reachability is
    # BLOCK-granular, so a drop and a use sharing one block always read as
    # "reachable" — and the corpus shape puts both in the same block:
    #
    #     kb := groupKeyBytes(...)      kw = CREATE BinaryWord(kb, ...)
    #     ... use kw ...                drop kw                drop kb
    #
    # Reverse-declaration order kills the HOLDER first, so no use of it follows the
    # source's drop. Accepting the block-level UNSAFE would make every correctly
    # ordered site a false positive — all six of the real ones — the moment the
    # drops those sites are missing today actually arrive.
    #
    # Only the same-block case is refined here. A use in a LATER block genuinely is
    # reachable after the drop, and a loop back-edge can carry a use back around to
    # precede it, which is why H4 is stated as REACHABILITY rather than as ordering.
    if _unsafe_across_blocks(cfg, source, holder):
        return "UNSAFE"
    return "SAFE" if _holder_dies_first_in_every_block(cfg, source, holder) else "UNSAFE"


def _unsafe_across_blocks(cfg, source: str, holder: str) -> bool:
    """Does:    tests whether the holder is used in a block reachable from a block that
             drops the source.
    When:    verdict, after `outlives` answers UNSAFE at block granularity.
    Expects: cfg: the IR control-flow graph. source, holder: local names.
    Returns: True when such a use exists. The dropping block itself is left out: ordering
             within it is _holder_dies_first_in_every_block's question.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from .lifetime import drops_of, reachable_from, uses_of

    uses = uses_of(cfg, holder)
    for d in drops_of(cfg, source):
        if (reachable_from(cfg, d) & uses) - {d}:
            return True
    return False


def _holder_dies_first_in_every_block(cfg, source: str, holder: str) -> bool:
    """Does:    checks that wherever the source is dropped, the holder was dropped earlier in
             the same block.
    When:    verdict, refining a same-block UNSAFE that block-granular reachability cannot
             order.
    Expects: cfg: the IR control-flow graph. source, holder: local names.
    Returns: True only when every block that drops the source also drops the holder before
             it; False when any such block lacks either drop or drops the holder after.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from .lifetime import drops_of
    import compiler.evir.nodes as ir

    for bid in drops_of(cfg, source):
        stmts = cfg.blocks[bid].stmts
        src_at = next(
            (i for i, s in enumerate(stmts) if isinstance(s, ir.IrDrop) and s.var == source), None
        )
        hold_at = next(
            (i for i, s in enumerate(stmts) if isinstance(s, ir.IrDrop) and s.var == holder), None
        )
        if src_at is None or hold_at is None or hold_at > src_at:
            return False
    return True
