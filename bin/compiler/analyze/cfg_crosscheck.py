# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/cfg_crosscheck.py — CFG conservative-refinement cross-check
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.cfg_crosscheck
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Cross-check the shadow CFG (analyze/cfg.py) against the shipping
#   flow oracle it must eventually carry: definite-return (E1119,
#   definite_return_diagnostics._block_returns). The relation is a
#   CONSERVATIVE REFINEMENT, not parity:
#
#       oracle_diagnostics  ⊆  cfg_diagnostics      (per method)
#
#   The oracle is a SYNTACTIC "does the last statement of the block return"
#   recursion; the CFG answer is structural reachability of the implicit
#   fall-through edge. Every place they disagree is routed to a classification
#   LEDGER and triaged — NOT gated on parity (the point of the exercise is to
#   discover, with evidence, where each model is imprecise):
#
#       agree_clean  — both say the method returns on every path (the bulk).
#       agree_flag   — both say it can fall through.
#       cfg_only     — CFG flags, oracle clean. Either the CFG over-approximated
#                      (conservative noise — e.g. a loop/try the CFG can't prove
#                      always returns) OR the oracle is UNSOUND here and missed a
#                      real fall-through (→ file a bug). The expected `cfg − oracle`
#                      delta.
#       oracle_only  — oracle flags, CFG clean. A subset VIOLATION: the oracle
#                      fired where the CFG (more precise) did not — typically the
#                      oracle's last-statement heuristic over-flagging (e.g. dead
#                      code after a RETURN). Recorded for triage.
#
#   On a cleanly-compiling corpus every definite-return method already satisfies
#   the oracle (else E1119 would have stopped the build), so `oracle_flag` is
#   uniformly False there and the only deltas we expect are `cfg_only`
#   over-approximations — the measurement that tells us how faithful the CFG's
#   definite-return is to the shipping pass.
#
#   SHADOW pass: env-gated (EV_CFG_CROSSCHECK), records only, never raises,
#   never mutates the program. A no-op when the env var is unset, so emit and
#   `run_golden.sh` are unaffected.
#
#   SCOPE: this pass cross-checks definite-return only. Move facts are not
#   cross-checked: moves are keyed by nid, not by `(block_id, var)`, and the CFG
#   does not carry an nid-keyed lattice.
# ─────────────────────────────────────────────────────────────────────────────
"""Definite-return cross-check: shadow CFG vs the E1119 oracle."""

from __future__ import annotations

import json
import os

from compiler.analyze.cfg import build_cfg
from compiler.analyze.support import is_injected_codec
from compiler.analyze.definite_return_diagnostics import (
    _block_returns,
    _needs_definite_return,
)


def _oracle_can_fall_through(method) -> bool:
    """Does:    gives the E1119 oracle's verdict on a method as a fall-through boolean: the
             oracle fires when the body does NOT return on every path.
    When:    crosscheck_program, for each method that needs definite-return;
             tests/test_cfg_crosscheck.py.
    Expects: method: a method AST node; a missing or None `body` reads as empty.
    Returns: True when definite_return_diagnostics._block_returns says the body does not
             return on every path.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; whatever _block_returns raises propagates.
    """
    return not _block_returns(getattr(method, "body", None) or [])


def _cfg_can_fall_through(method) -> bool:
    """Does:    gives the shadow CFG's structural verdict on the same method body: can the
             implicit fall-through edge be reached.
    When:    crosscheck_program, beside _oracle_can_fall_through;
             tests/test_cfg_crosscheck.py.
    Expects: method: a method AST node; a missing `body` reads as empty and a missing
             `name` as "<anon>".
    Returns: the throwaway CFG's can_fall_through() answer.
    Mutates: nothing; the CFG it builds is discarded.
    Fails:   never.
    Errors:  none of its own; whatever build_cfg raises propagates.
    """
    return build_cfg(
        getattr(method, "body", None) or [], method_name=getattr(method, "name", "<anon>")
    ).can_fall_through()


def _classify(oracle_flag: bool, cfg_flag: bool) -> str:
    """Does:    names the ledger bucket for one method from the two verdicts.
    When:    crosscheck_program, for each record; tests/test_cfg_crosscheck.py.
    Expects: oracle_flag: the oracle says the method can fall through. cfg_flag: the CFG
             says so.
    Returns: "agree_flag" (both flag), "agree_clean" (neither), "cfg_only" (only the CFG
             flags) or "oracle_only" (only the oracle flags, a subset violation).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if oracle_flag and cfg_flag:
        return "agree_flag"
    if not oracle_flag and not cfg_flag:
        return "agree_clean"
    if cfg_flag and not oracle_flag:
        return "cfg_only"
    return "oracle_only"


def crosscheck_program(program, module_name: str = "") -> list:
    """Does:    compares the oracle's and the CFG's definite-return verdict for every method
             that needs one, and lists a record per method.
    When:    maybe_record; tests/test_cfg_crosscheck.py.
    Expects: program: the analyzed Program. module_name: the label stamped on each record;
             "" falls back to the program's `source_file`.
    Returns: a list of dicts with keys module, cls, method, line, oracle_flag, cfg_flag and
             verdict; empty when no method needs definite-return. Serde-injected codec
             methods are skipped: they are still `body=[]` signatures here, and an empty
             body trivially falls through.
    Mutates: nothing; it builds throwaway CFGs and reads only the AST.
    Fails:   never.
    Errors:  none of its own; whatever the oracle or build_cfg raises propagates.
    """
    records = []
    mod = module_name or getattr(program, "source_file", "") or ""
    for c in getattr(program, "classes", None) or []:
        for m in getattr(c, "methods", None) or []:
            if not _needs_definite_return(m):
                continue
            # A serde-injected method is a SIGNATURE at this point: it carries `body=[]`
            # until its codec body is supplied. Measuring it here asks whether
            # an EMPTY body can fall through, which it trivially can, so all 15
            # serde smokes reported `agree_flag` for a `toJson` that ends in a
            # RETURN by the time anything emits it. Counting stubs dilutes the very
            # signal this instrument exists to carry.
            if is_injected_codec(m):
                continue
            oracle_flag = _oracle_can_fall_through(m)
            cfg_flag = _cfg_can_fall_through(m)
            records.append(
                {
                    "module": mod,
                    "cls": c.name,
                    "method": m.name,
                    "line": getattr(m, "line", getattr(c, "line", 0)),
                    "oracle_flag": oracle_flag,
                    "cfg_flag": cfg_flag,
                    "verdict": _classify(oracle_flag, cfg_flag),
                }
            )
    return records


# ── env-gated corpus recorder ────────────────────────────────────────────────


def enabled() -> bool:
    """Does:    tells whether the EV_CFG_CROSSCHECK environment variable is set and non-empty.
    When:    no caller in the compiler or its tests; maybe_record reads the variable itself.
    Expects: nothing.
    Returns: True when EV_CFG_CROSSCHECK is set to a non-empty value.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(os.environ.get("EV_CFG_CROSSCHECK"))


def maybe_record(program, module_name: str = "") -> None:
    """Does:    appends this program's cross-check records, one JSON object per line, to the
             file EV_CFG_CROSSCHECK names; a value of "1" means
             /tmp/cfg_crosscheck_corpus.jsonl.
    When:    no live caller: its hook in analyze/driver.py is commented out, so
             run_cfg_crosscheck.sh records nothing until that hook returns.
    Expects: program: the analyzed Program. module_name: passed on to crosscheck_program.
    Returns: nothing.
    Mutates: appends to the file named by EV_CFG_CROSSCHECK.
    Fails:   does nothing when EV_CFG_CROSSCHECK is unset or empty; swallows every
             exception from the cross-check or the write, since measurement must never
             break a build.
    Errors:  never.
    """
    path = os.environ.get("EV_CFG_CROSSCHECK")
    if not path:
        return
    if path == "1":
        path = "/tmp/cfg_crosscheck_corpus.jsonl"
    try:
        records = crosscheck_program(program, module_name=module_name)
        with open(path, "a", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")
    except Exception:  # noqa: BLE001 — a shadow recorder never breaks a compile
        pass
