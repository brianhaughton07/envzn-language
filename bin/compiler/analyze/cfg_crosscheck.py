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
#   Cross-check the shadow CFG (analyze/cfg.py, step 27) against the shipping
#   flow oracle it must eventually carry: definite-return (E1119,
#   definite_return_diagnostics._block_returns). Per docs/STEP1_ANALYZER_UPGRADES
#   §C1, the relation is a CONSERVATIVE REFINEMENT, not parity:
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
#                      delta of §C1.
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
#   SCOPE: this step cross-checks definite-return only. The move-analysis
#   cross-check (move facts on the CFG) is deferred to step 32, which re-keys
#   moves onto `(block_id, var)` — cross-checking moves now would duplicate that
#   work against an nid-keyed lattice the CFG does not yet carry.
# ─────────────────────────────────────────────────────────────────────────────
"""Definite-return cross-check: shadow CFG vs the E1119 oracle (step 28)."""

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
    """The E1119 oracle's verdict, as a fall-through boolean (it fires when the
    body does NOT return on every path)."""
    return not _block_returns(getattr(method, "body", None) or [])


def _cfg_can_fall_through(method) -> bool:
    """The CFG's structural verdict for the same method body."""
    return build_cfg(
        getattr(method, "body", None) or [], method_name=getattr(method, "name", "<anon>")
    ).can_fall_through()


def _classify(oracle_flag: bool, cfg_flag: bool) -> str:
    if oracle_flag and cfg_flag:
        return "agree_flag"
    if not oracle_flag and not cfg_flag:
        return "agree_clean"
    if cfg_flag and not oracle_flag:
        return "cfg_only"
    return "oracle_only"


def crosscheck_program(program, module_name: str = "") -> list:
    """For every method that needs definite-return, compare the oracle and the
    CFG verdict. Returns a list of record dicts (one per checked method).

    Pure: builds throwaway CFGs, reads only the AST, never mutates `program`."""
    records = []
    mod = module_name or getattr(program, "source_file", "") or ""
    for c in getattr(program, "classes", None) or []:
        for m in getattr(c, "methods", None) or []:
            if not _needs_definite_return(m):
                continue
            # A serde-injected method is a SIGNATURE at this point — the analyzer
            # appends it with `body=[]` and `build_ir/codec_synthesis` supplies the
            # body later (serde_diagnostics.py:235). Measuring it here asks whether
            # an EMPTY body can fall through, which it trivially can, so all 15
            # serde smokes reported `agree_flag` for a `toJson` that ends in a
            # RETURN by the time anything emits it. Counting stubs dilutes the very
            # signal this instrument exists to carry. (2026-08-24.)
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
    return bool(os.environ.get("EV_CFG_CROSSCHECK"))


def maybe_record(program, module_name: str = "") -> None:
    """Hook for the analysis driver (analyze/driver.py): when EV_CFG_CROSSCHECK names a path, append
    this program's cross-check records (one JSON object per line) to it. A
    no-op — and a cheap early return — when the env var is unset, so normal
    compiles are completely unaffected. Never raises (measurement must not
    perturb a build)."""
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
