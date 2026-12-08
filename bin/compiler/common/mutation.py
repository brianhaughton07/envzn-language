# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/mutation.py — the STRUCTURAL-MUTATION method-name floor.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.mutation
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   "Does this call structurally mutate its receiver?" — asked by the borrow
#   model in two phases, and answerable two ways.
#
#   THE SHAPE ANSWER, used wherever it is available: the method is declared
#   `MODIFY`. `analyze/reference_checker.py` gets it from
#   `program.modify_method_names` (module + deps + kernel, gathered in Phase E);
#   `verify/` reads `IrMethod.is_modify` straight off the IR. That is a fact the
#   developer wrote, and it is always preferred.
#
#   THE NAME FLOOR, below, for the calls the shape answer cannot reach. A
#   value-array method has no `IrMethod` to ask: `a->clear()` on an `int32[]`
#   lowers to `IrCall(callee=MethodId(owner=int32, name="clear"))` — the owner is
#   the ELEMENT type and the callee is a builtin, so there is no declaration
#   anywhere to carry a `MODIFY` marker. Name matching is the only handle, and
#   this set is it.
#
# ── Why it lives in the shared root ──────────────────────────────────────────
#   Two passes need it: `verify/loan_flow.py` fires on a mutation of a
#   RETAINED borrow, and a retained borrow reaches a value array exactly as a
#   `=@` one does. `verify/` has zero imports from `analyze/`, so the shared root is the
#   only place both can read, and it is where such facts already live
#   (`primitives.BORROW_PARAM_CLASS_NAMES`, `retention.retaining_indices`).
#
#   Duplicating it instead would be the same failure this codebase keeps paying
#   for: `_NON_OWNING_CLASS_NAMES` missing `String` (gh #207), `t.name ==
#   "String"` missing `ByteBuffer` (gh #209). A name list with two copies goes
#   stale on one side, silently, and the silence is the whole problem.
#
# ── Deliberately conservative, deliberately by NAME ──────────────────────────
#   Method-name-only matching, with no per-class lookup, is the long-standing
#   choice here (`reference_checker` has carried it since Phase 3d) and it stays.
#   Both directions of the error are bounded: a name in this set that is not
#   actually a mutator makes the borrow model over-strict on a legal program (a
#   nuisance, visible immediately), while a mutator missing from it makes the
#   model miss a violation (a memory-safety hole, silent). The set is therefore
#   generous on purpose, and grows rather than shrinks.
# ─────────────────────────────────────────────────────────────────────────────
"""The structural-mutation name floor — shared by analyze/ and verify/."""

from __future__ import annotations

STRUCTURAL_MUTATION_METHODS: frozenset[str] = frozenset(
    {
        "append",
        "appendCopy",
        "prepend",
        "insert",
        "insertAt",
        "insertSorted",
        "remove",
        "removeAt",
        "removeFirst",
        "removeLast",
        "removeWhere",
        "erase",
        "clear",
        "truncate",
        "swap",
        "sort",
        "reverse",
        "set",
        "setAt",
        "replace",
        "replaceAt",
        "push",
        "pop",
        "pushFront",
        "popFront",
        "popLast",
        "enqueue",
        "dequeue",
        "putBack",
        "putFront",
        "add",
        "addAll",
        "addAt",
        "delete",
        "discard",
        "drop",
        "shift",
        "unshift",
        "concat",
        "extend",
    }
)
