# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/array_bool_diagnostics.py — kernel-collection[boolean] rejection
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.array_bool_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Reject `boolean` as the element / key / value type of every kernel
#   parametric collection at the analyzer stage instead of letting it
#   fall through to clang. The C++ stdlib's `std::vector<bool>` proxy-
#   reference specialisation is incompatible with the kernel's
#   `_ev_ref_of(data[index])` lowering used by collection pipe-XOR
#   `at` / `subscript` / `peek*` methods, and every kernel collection
#   composes on the value-array / vector backing under the hood.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   `diagnose_array_bool(program)` is the single public entry. It walks
#   every TypeRef in the program — class fields, INIT/method params,
#   return types (including extra-return slots), and local VarDecls in
#   method/INIT bodies — and fires E2083 on any TypeRef whose name is
#   in the kernel-collection allowlist and whose type-arg slots include
#   `boolean`. Both slots of two-parameter generics (Dictionary[K, V])
#   are checked. The walker recurses into nested params (e.g.
#   `Box[Array[boolean]]`).
#
#   Diagnostics fire through `ces._ces.report_fatal(2083, ...)` when CES
#   is live; the pass-unit-test harness sees the ValueError instead. The
#   detail line (which field/local/param/return tripped the check) is
#   printed to stderr before the CES route so the dev sees both the code
#   and the offending site. The workaround documented in the error text
#   is the byte-backed equivalent with 0/1 values.
#
#   The scope is not just `Array` / `ArrayIterator` /
#   `BidirectionalIterator` but the whole kernel
#   parametric-collection family (LinkedList, Dictionary, Set, Stack,
#   Queue, Deque, SortedList). The function name is preserved for
#   pass-registry compatibility.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Public entries
#       holds_no_boolean(head)              — the collection-head predicate
#       diagnose_array_bool(program)        — every declared TypeRef, off the index
#   ─ Helper
#       _check_type(t, line, src, context)  — fires E2083; recurses into params
# ─────────────────────────────────────────────────────────────────────────────
"""Kernel-collection`[boolean]` rejection (E2083).

`std::vector<bool>` is the C++ stdlib specialization that returns a
proxy reference (`__bit_reference` / `__bit_const_reference`) instead
of `bool&` from `operator[]`. The kernel's `_ev_ref_of(data[index])`
lowering for collection pipe-XOR `at` / `subscript` / `peek*` can't
bind that proxy — instantiation fails at clang with a cryptic
"no matching function for call to '_ev_ref_of'" error.

Catching the unsupported instantiation at the Envzn analyzer level
surfaces the limitation with a clear message instead of leaking
through to clang.

Workaround: use `byte` with 0/1 values (e.g. `Array[byte]`,
`Dictionary[String, byte]`), or `int32`, until the kernel grows a
`vector<bool>` specialization.

Scope: detects `boolean` in any slot of every kernel parametric
collection — Array, ArrayIterator, BidirectionalIterator, LinkedList,
Dictionary (both K and V), Set, Stack, Queue, Deque, SortedList — in
field decls, var decls, params, and return types. Recurses into
nested params (`Box[Array[boolean]]`, `Array[Dictionary[String,
boolean]]`, …).
"""

from __future__ import annotations

from compiler.analyze.control_flow_scope import declared_type_slots, index_for
from compiler.analyze.templates import uses as template_uses

from typing import TYPE_CHECKING

from compiler.common import ces

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


# HARD-CODED (deliberate). Grep `HARD-CODED` to find every
# list the compiler keeps by hand on purpose.
#
# This is NOT "the kernel's collections" and must not be derived from
# `GROUP Collectors`, however similar it looks. It is "types whose backing
# store cannot hold a `boolean`" — the value-array / vector backing surfaces a
# PROXY REFERENCE for bool, which the language's reference model cannot
# express. The overlap with the collections group is a consequence of today's
# kernel, not the rule: a collection that does not use that backing belongs
# OUT of this list, and a non-collection that does belongs IN.
#
# It covers not just (Array, ArrayIterator, BidirectionalIterator) but every
# kernel collection composing on that backing.
_BANNED_CLASSES = (
    "Array",
    "ArrayIterator",
    "BidirectionalIterator",
    "LinkedList",
    "Dictionary",
    "Set",
    "Stack",
    "Queue",
    "Deque",
    "SortedList",
)


def holds_no_boolean(head: "str | None") -> bool:
    """Does:    states E2083's test: a type with this head cannot hold a `boolean` argument.
    When:    array_proofs, which withholds its proof for a `boolean` type argument under
             such a head.
    Expects: head: a type's head name, or None.
    Returns: True when the head is in _BANNED_CLASSES; False otherwise, None included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return head in _BANNED_CLASSES


def diagnose_array_bool(program: "Program", index=None) -> None:
    """Does:    rejects `boolean` as an element, key or value type of a kernel collection in
             every declared type in the program.
    When:    the analyzer pipeline's `array_bool` pass (pipeline_definition);
             tests/test_passes.py.
    Expects: program: the analyzed Program. index: the pipeline's node index, or None to build
             one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no declared type holds a `boolean` in a banned collection.
    Errors:  E2083 at the first offending type, through _check_type; fatal, so the build fails.

    Every declaration-position TypeRef comes off the shared node index, the
    same slots E2103 and E1131 read. The walk this replaced followed fields, INIT/METHOD
    signatures and a hand-picked list of statement fields, so a RECOVER arm, a MATCH `NONE` or
    VALUE MATCH body, a CONVERSIONS operator, CLEANUP, an interface signature or a
    multi-assign slot was never seen, and every report named the module's first file.
    """
    src = getattr(program, "source_file", "")
    # Every declaration-position TypeRef, off the shared node index — the same
    # slots E2103 and E1131 read. The walk this replaces followed fields,
    # INIT/METHOD signatures and a hand-picked list of statement fields, so a
    # RECOVER arm, MATCH `NONE` / VALUE MATCH body, CONVERSIONS operator,
    # CLEANUP, interface signature or multi-assign slot was never seen, and every
    # report named the module's first file.
    for entry, t, line in declared_type_slots(index_for(program, index, src)):
        _check_type(t, line, entry.source_file or src, "declared type")


def _check_type(t, line: int, src: str, context: str) -> None:
    """Does:    reports E2083 when a type is a banned kernel collection with `boolean` in any
             type-argument slot, searching nested arguments too (`Box[Array[boolean]]`).
    When:    diagnose_array_bool, for each declared type; tests/test_templates_m2_sites.py.
    Expects: t: a TypeRef, or None. line: its line. src: its source file. context: the site's
             label for the stderr line.
    Returns: nothing.
    Mutates: stderr: prints the offending shape before reporting.
    Fails:   does nothing for None or a type with no banned `boolean` argument.
    Errors:  E2083, fatal, so the build fails; with no CES engine, a ValueError naming E2083.

    The banned heads are _BANNED_CLASSES: Array, ArrayIterator, BidirectionalIterator,
    LinkedList, Dictionary (both K and V), Set, Stack, Queue, Deque, SortedList.
    """
    if t is None:
        return
    name = template_uses.head(t)  # M2
    params = template_uses.type_args(t)  # M3
    if name in _BANNED_CLASSES and any(getattr(p, "name", "") == "boolean" for p in params):
        # Render the offending shape for the message —
        # `Array[boolean]` / `Dictionary[String, boolean]` / etc.
        arg_render = ", ".join(getattr(p, "name", "?") for p in params)
        shape = f"{name}[{arg_render}]"
        import sys as _sys

        print(
            f"\n[E2083] {shape} is an invalid type ({context}, line {line})",
            file=_sys.stderr,
        )
        if ces._ces:
            ces._ces.report_fatal(2083, src, line, getattr(t, "col", 0) or 0, at=t)
        raise ValueError(
            f"line {line}: {shape} is an invalid type. `boolean` is not "
            f"valid as a kernel parametric-collection element / key / "
            f"value type. Use `uint8` (with 0/1 values) as a workaround. "
            f"See E2083."
        )
    # Recurse into params for nested cases (Box[Array[boolean]] etc.).
    for p in params:
        _check_type(p, line, src, context)
