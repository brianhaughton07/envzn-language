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
#   History: Bug #104 (2026-05-23) extended the scope from `Array` /
#   `ArrayIterator` / `BidirectionalIterator` to the whole kernel
#   parametric-collection family (LinkedList, Dictionary, Set, Stack,
#   Queue, Deque, SortedList). The function name is preserved for
#   pass-registry compatibility.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Public entry
#       diagnose_array_bool(program)        — walks classes, fields, methods
#   ─ Walk helpers
#       _walk_method_signature(m, …)        — return + param + extra-return types
#       _walk_method_body(stmts, …)         — recurse into statement list
#       _walk_stmt(s, …)                    — VarDecl + nested block recursion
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
# DEAD-CANDIDATE 2026-10-07 — used only by the retired walk below:
# from compiler.common.ast_nodes import (
#     VarDecl, IfStmt, MatchStmt,
# )

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


# HARD-CODED (deliberate — 2026-09-15, Brian). Grep `HARD-CODED` to find every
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
# Bug #104 (2026-05-23) broadened it from (Array, ArrayIterator,
# BidirectionalIterator) to every kernel collection composing on that backing.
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
    """E2083's test: a type of this head cannot hold a `boolean` argument."""
    return head in _BANNED_CLASSES


def diagnose_array_bool(program: "Program", index=None) -> None:
    """Fire E2083 on every TypeRef of shape `Array[boolean]` or
    `ArrayIterator[boolean]` in the program (fields, params, return
    types, locals)."""
    src = getattr(program, "source_file", "")
    # Every declaration-position TypeRef, off the shared node index (Phase 7
    # step 7) — the same slots E2103 and E1131 read. The walk this replaces
    # followed fields, INIT/METHOD signatures and a hand-picked list of statement
    # fields, so a RECOVER arm, MATCH `NONE` / VALUE MATCH body, CONVERSIONS
    # operator, CLEANUP, interface signature or multi-assign slot was never seen,
    # and every report named the module's first file.
    for entry, t, line in declared_type_slots(index_for(program, index, src)):
        _check_type(t, line, entry.source_file or src, "declared type")


def _check_type(t, line: int, src: str, context: str) -> None:
    """Fire E2083 if `t` is `<kernel-collection>[…boolean…]` for any
    slot of any kernel parametric collection (Array, ArrayIterator,
    BidirectionalIterator, LinkedList, Dictionary, Set, Stack, Queue,
    Deque, SortedList). Recurses into params for nested cases like
    `Box[Array[boolean]]` and `Array[Dictionary[String, boolean]]`."""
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


# ── DEAD-CANDIDATE 2026-10-07 — the hand-rolled walk E2083 used before the node index (Phase 7
# step 7). Replaced by `control_flow_scope.declared_type_slots`; remove after a clean full-suite run.
# src = getattr(program, "source_file", "")
# for c in program.classes:
#     for f in (getattr(c, "fields", []) or []):
#         _check_type(f.type, getattr(f, "line", 0), src,
#                      f"field '.{f.name}' in class {c.name}")
#     all_inits = []
#     if c.init is not None:
#         all_inits.append(c.init)
#     all_inits.extend(getattr(c, "extra_inits", []) or [])
#     for init in all_inits:
#         _walk_method_signature(init, c.name, "INIT", src)
#         _walk_method_body(init.body or [], c.name, src)
#     for m in c.methods:
#         _walk_method_signature(m, c.name, m.name, src)
#         _walk_method_body(m.body or [], c.name, src)
#
# def _walk_method_signature(m, class_name: str, method_label: str,
#                               src: str) -> None:
#     """Check return type and every param's type for Array[boolean]."""
#     for p in (getattr(m, "params", []) or []):
#         _check_type(p.type, getattr(p, "line", 0) or getattr(m, "line", 0),
#                      src, f"param '{p.name}' of {class_name}.{method_label}")
#     rt = getattr(m, "return_type", None)
#     if rt is not None:
#         _check_type(rt, getattr(m, "line", 0), src,
#                      f"return type of {class_name}.{method_label}")
#     for er in (getattr(m, "extra_returns", []) or []):
#         _check_type(er.type, getattr(m, "line", 0), src,
#                      f"return slot '{er.name}' of {class_name}.{method_label}")
#
# def _walk_method_body(stmts, class_name: str, src: str) -> None:
#     """Recurse into a statement list, dispatching each to `_walk_stmt`."""
#     if not stmts:
#         return
#     for s in stmts:
#         _walk_stmt(s, class_name, src)
#
# def _walk_stmt(s, class_name: str, src: str) -> None:
#     """Check the type of a VarDecl and recurse into any nested blocks."""
#     if isinstance(s, VarDecl):
#         _check_type(s.type, getattr(s, "line", 0), src,
#                      f"local '{s.name}' in class {class_name}")
#     for attr in ("body", "then_body", "else_body", "stmts", "block",
#                  "try_body", "finally_body"):
#         v = getattr(s, attr, None)
#         if isinstance(v, list):
#             _walk_method_body(v, class_name, src)
#     if isinstance(s, IfStmt):
#         if s.if_clause is not None:
#             _walk_method_body(s.if_clause.body or [], class_name, src)
#         for ec in (s.elif_clauses or []):
#             _walk_method_body(ec.body or [], class_name, src)
#         if s.else_body:
#             _walk_method_body(s.else_body, class_name, src)
#     if isinstance(s, MatchStmt):
#         for arm in (getattr(s, "when_clauses", None) or []):
#             body = getattr(arm, "body", None)
#             if isinstance(body, list):
#                 _walk_method_body(body, class_name, src)
