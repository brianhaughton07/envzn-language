# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/escape_summary.py — per-method escape facts, computed from BODIES.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.escape_summary
#
# WHY THIS EXISTS AND THE CACHE DOES NOT REPLACE IT. `facts.contracts` is defined as
# "A CACHE and never an authority: it is derived from a body that ships in the same
# sealed file, so it can always be recomputed and compared. That is what makes it
# safe to consult first." Every word of that safety argument rests on something
# actually recomputing. Until this file, nothing did — and a cache nobody checks is
# an authority wearing a cache's name.
#
# BOTTOM-UP OVER THE SCC CONDENSATION. A method's escape facts depend on the facts
# of what it calls, so callees are summarised first. Recursion is condensed into a
# group and iterated to a fixpoint rather than treated as an error: mutual recursion
# is ordinary Envzn, and a walk that refused it would reject working programs for a
# property of the analysis rather than of the code.
#
# MONOTONE, so the fixpoint terminates: a verdict only ever moves False -> True
# within a round, never back, so each group converges in at most (size + 1) passes.
# ─────────────────────────────────────────────────────────────────────────────
"""Bottom-up per-method escape summaries, recomputed from method bodies."""

from __future__ import annotations

from ..evir.facts import MethodContract
from ..evir import nodes as ir
from compiler.common.resolved_type import TypeKind
from .escape_flow import _peel


def _returns_a_ref_value(cfg, mid=None) -> bool:
    """Does:    tests whether any RETURN in a body hands out a reference.
    When:    compute_summaries, for each method of a group.
    Expects: cfg: the method's IrCfg. mid: its MethodId (for the signature's `returns`), or
             None to judge by the expressions alone.
    Returns: True when a returned expression is typed REFERENCE, or when the signature
             returns a REFERENCE and a returned expression is not a STATUS; False otherwise,
             and for a body with no valued RETURN.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    NEITHER TEST ALONE IS RIGHT, and both failure directions were measured.

    The EXPRESSION's type catches the ordinary case and correctly rejects the 58 `STATUS`
    halves of the kernel's multi-returns — `Array.subscript` returns the pair `(REFERENCE T,
    STATUS)`, and selecting on the signature swept those in.

    But the expression is not always stamped REFERENCE when the method returns one. Four
    kernel methods hand out a reference whose returned expression carries the CONTENT type
    instead: `Array.__op_index__` and `Box.value` (a type param), `ByteBuffer.data` and
    `DynamicByteBuffer.data` (an array). A pure expression test reported False for all four
    while the site index said True.

    So: the expression decides when it says REFERENCE; otherwise the SIGNATURE decides, with
    `STATUS` expressions excluded because that is the half the signature cannot distinguish.
    """
    sig_ref = any(
        getattr(rt, "kind", None) is TypeKind.REFERENCE
        for rt in (getattr(mid, "returns", None) or ())
    )
    for block in cfg.blocks.values():
        for stmt in block.stmts:
            if not isinstance(stmt, ir.IrReturn):
                continue
            v = getattr(stmt, "value", None)
            if v is None:
                continue
            rt = getattr(_peel(v), "type", None) or getattr(v, "type", None)
            kind = getattr(rt, "kind", None)
            if kind is TypeKind.REFERENCE:
                return True
            if sig_ref and kind is not TypeKind.STATUS:
                return True
    return False


def _propagates_a_callee_ref(cfg, summaries) -> bool:
    """Does:    tests whether a body RETURNs the result of a call that itself returns a
             reference.
    When:    compute_summaries, for each method of a group, after _returns_a_ref_value.
    Expects: cfg: the method's IrCfg. summaries: the `{MethodId: MethodContract}` built so
             far (callees first).
    Returns: True when a returned expression, peeled of shape transitions, is a call whose
             callee's summary has `return_escapes`; False otherwise.
    Mutates: nothing.
    Fails:   a callee with no summary yet counts as not escaping.
    Errors:  never.

    The transitive case, and the reason this is a bottom-up walk rather than a per-method
    scan: `a()` returning `b()`'s reference escapes just as surely as returning `self.field`
    directly, and only the callee's summary knows that.
    """
    for block in cfg.blocks.values():
        for stmt in block.stmts:
            if not isinstance(stmt, ir.IrReturn):
                continue
            v = getattr(stmt, "value", None)
            if v is None:
                continue
            # THE RETURNED EXPRESSION ITSELF, not any call inside the statement.
            # Scanning the whole statement propagated through ARGUMENTS:
            # `RETURN hashOf(key->data())` was read as returning `data()`'s
            # reference, and marked `SipHasher.hash` — declared `RETURNS uint64` —
            # as handing out a reference. A borrowed value consumed to compute a
            # primitive does not escape; only the value actually returned does.
            inner = _peel(v)
            if isinstance(inner, ir.IrCall):
                s = summaries.get(getattr(inner, "callee", None))
                if s is not None and s.return_escapes:
                    return True
    return False


def compute_summaries(graph) -> dict:
    """Does:    computes a MethodContract (`return_escapes`) for every body the graph can
             reach, bottom-up over the SCC condensation.
    When:    whole_program.build, once per verify run; refwalk_shadow._contract_cache, for the
             contract cache cross-check; tests/test_escape_summary.py.
    Expects: graph: a CallGraph.
    Returns: `{MethodId: MethodContract}`; a method with no body has no entry.
    Mutates: nothing outside its result; the graph fills its memos as it is walked.
    Fails:   never: each group converges in at most (size + 1) passes.
    Errors:  none of its own; an error from the graph's postorder or cfg propagates.

    Bottom-up: `graph.postorder()` yields SCC groups with callees before callers, so a
    summary is built only once everything it depends on already has one.
    """
    summaries: dict = {}
    for group in graph.postorder():
        # A singleton with no self-edge converges in one pass; anything cyclic
        # iterates until nothing changes. Monotone, so this terminates.
        for _round in range(len(group) + 1):
            changed = False
            for mid in group:
                cfg = graph.cfg(mid)
                if cfg is None:
                    continue
                prev = summaries.get(mid)
                ret = _returns_a_ref_value(cfg, mid) or _propagates_a_callee_ref(cfg, summaries)
                if prev is None or prev.return_escapes != ret:
                    summaries[mid] = MethodContract(return_escapes=ret)
                    changed = True
            if not changed:
                break
    return summaries


# ── the CACHE cross-check ────────────────────────────────────────────────────
#
# `facts.contracts` is a CONSULTED CACHE and never an authority. There is no library
# open world — epm ships source — so a dependency's body is always reachable, and
# a cached contract can therefore only ever be a fast path over facts derivable from
# that body. Nothing enforced that; the field shipped with a producer and no reader,
# which is the same position the transport was in for three phases.
#
# A cross-check is the one wiring that cannot quietly promote it. It derives from the
# bodies, compares, and reports where the CACHE differs — the cache is the suspect and
# the body is the truth, which is the direction that matters: a cache MISS costs time,
# a wrong cache HIT costs correctness.
#
# Measured on the kernel the first time it ran: 1,054 agree, 0 disagree, 307 derived
# entries absent from the cache.


def _escaping(t) -> frozenset:
    """Does:    reads WHICH parameters escape, by index.
    When:    contracts_disagree, for each side.
    Expects: t: a `param_escapes` tuple of booleans, or None.
    Returns: a frozenset of the indices whose flag is set; empty for () or None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    NOT the raw tuple. `()` and `(False, False)` both say "no parameter escapes", and
    comparing tuples reported 665 disagreements on the first run — every one of them that
    shape, with the cache correct in all of them. Arity is a representation detail; the
    escaping SET is the contract.
    """
    return frozenset(i for i, v in enumerate(t or ()) if v)


def contracts_disagree(a, b, *, compare_params: bool = True) -> bool:
    """Does:    tests whether two contracts differ in MEANING rather than in representation.
    When:    cross_check_contracts, for each key both sides hold; tests/test_contract_cache.py.
    Expects: a, b: MethodContracts, or anything with `param_escapes` and `return_escapes`.
             compare_params: False when one side never derives `param_escapes`, so only
             `return_escapes` is compared.
    Returns: True when the `return_escapes` flags differ, or (with compare_params) the
             escaping parameter sets differ; False otherwise. A missing field reads as no
             escape.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if bool(getattr(a, "return_escapes", False)) != bool(getattr(b, "return_escapes", False)):
        return True
    if not compare_params:
        return False
    return _escaping(getattr(a, "param_escapes", ())) != _escaping(getattr(b, "param_escapes", ()))


def cross_check_contracts(derived: dict, cached: dict, *, compare_params: bool = True) -> tuple:
    """Does:    compares the contracts derived from bodies with the cached ones.
    When:    refwalk_shadow._contract_cache, measuring the `facts.contracts` cache against
             compute_summaries; tests/test_contract_cache.py.
    Expects: derived: `{key: MethodContract}` from the bodies, the truth. cached: the
             `{key: MethodContract}` cache, the suspect. compare_params: False when the
             derived side carries no `param_escapes` (compute_summaries derives only
             `return_escapes`), so a cached escaping parameter is not read as a mismatch.
    Returns: `(bad, missing_count)`: bad is `[(key, derived, cached), ...]` for each key
             present in both and disagreeing; missing_count is how many derived keys the
             cache lacks.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A key absent from the cache is counted, not reported: a miss means "derive it", which is
    what a cache is allowed to make you do. A key PRESENT and wrong is the finding — it is the
    only way a cache can make a walk reach a different answer than the code would.
    """
    bad = [
        (k, d, cached[k])
        for k, d in derived.items()
        if k in cached and contracts_disagree(d, cached[k], compare_params=compare_params)
    ]
    missing = sum(1 for k in derived if k not in cached)
    return bad, missing
