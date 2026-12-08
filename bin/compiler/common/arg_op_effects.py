# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/arg_op_effects.py — what each argument ownership op does to the
# argument's ownership: the meaning of the strings in `IrCall.arg_ops` /
# `IrCreate.arg_ops`, stated once.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# NOT in compiler/evir/nodes.py, deliberately: `serialize.schema_hash` covers every
# enum in the EvIR node modules, and this is the ops' MEANING, not data a node
# holds — so defining it there invalidated every staged .evir for no change in
# what is written. Standard library only, so any stage may read it.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from enum import Enum, auto


class ArgOpEffect(Enum):
    """What an argument ownership op (`IrCall.arg_ops` / `IrCreate.arg_ops`) does to
    the argument's OWNERSHIP. The op names the operation; this names its meaning,
    once, so a reader asks "does ownership leave?" instead of keeping its own list
    of op strings (or reading "stamped" as "moved")."""

    LEND = auto()  # ownership stays with the caller; the callee borrows
    TRANSFER = auto()  # ownership leaves the caller
    COPY = auto()  # the callee gets a copy; the source stays owned
    AS_IS = auto()  # the op adds nothing: the parameter's own mode decides


ARG_OP_EFFECT = {
    "BORROW": ArgOpEffect.LEND,
    "BORROW_OF": ArgOpEffect.LEND,
    "MUT_BORROW_OF": ArgOpEffect.LEND,
    "MUT_BORROW_OF_DEREF": ArgOpEffect.LEND,
    "ADDRESS_OF": ArgOpEffect.LEND,
    "PASS_EXPR": ArgOpEffect.LEND,  # already a pointer, passed through
    "PASS_CALLARG": ArgOpEffect.LEND,  # a concrete-class INIT param binds by const-ref
    "MOVE": ArgOpEffect.TRANSFER,
    "MOVE_EXPR": ArgOpEffect.TRANSFER,
    "ADOPT": ArgOpEffect.TRANSFER,  # a fresh clone, adopted by the slot
    "DUPLICATE": ArgOpEffect.COPY,
    "CLONE_BORROWED": ArgOpEffect.COPY,
    "CLONE_REF": ArgOpEffect.COPY,
    "PASS": ArgOpEffect.AS_IS,
    "DEREF_REF": ArgOpEffect.AS_IS,
    "DEREF_SLOT": ArgOpEffect.AS_IS,
}


def arg_op_effect(op: str | None) -> ArgOpEffect | None:
    """Does:    looks up the ownership effect of a stamped argument op.
    When:    verify/drop_audit and verify/ref_lifecycle, asking whether ownership left
             the caller; evir/shape_queries.
    Expects: op: an op string from `IrCall.arg_ops` / `IrCreate.arg_ops`, "" or None.
    Returns: the op's ArgOpEffect; None for an unstamped argument ("" or None).
    Mutates: nothing.
    Fails:   never.
    Errors:  KeyError for a non-empty op not listed in ARG_OP_EFFECT.
    """
    return ARG_OP_EFFECT[op] if op else None
