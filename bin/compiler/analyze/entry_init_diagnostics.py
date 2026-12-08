# ─────────────────────────────────────────────────────────────────────────────
# DEAD-CANDIDATE 2026-10-30 (program-entry design): diagnose_entry_init is no longer
# called (pipeline_definition.py), because the entry class declares no INIT (E9069);
# E6037 is retired with it.
# compiler/analyze/entry_init_diagnostics.py — entry-class INIT body restriction
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.entry_init_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Enforce CONSTITUTION §21: the entry class's `INIT(String[] argv)`
#   body is restricted to field-assignment statements only — no method
#   calls (other than size-shape probes on the argv param), no control
#   flow, no local-variable declarations. Keeps entry construction
#   trivial and predictable; nothing user-visible can fail or throw
#   between process startup and `start()` taking the lock. Fires E6037
#   on the first non-conforming statement and bails.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   `diagnose_entry_init(entry_class, source_path)` is the single public
#   entry. It picks the INIT whose param signature matches
#   `(String[] argv)` from the class's `init` / `extra_inits` set,
#   walks the body, and validates each statement: every statement must
#   be a `SelfAssignStmt`, and the RHS must conform to one of the §21-
#   allowed expression shapes enumerated in `_is_allowed_rhs`:
#
#     * a literal (IntLit / StringLit / BoolLit / FloatLit / CharLit),
#     * a bare param reference (`argv`),
#     * an indexed param access with a literal index (`argv[0]`),
#     * a field-access chain rooted at a param (`argv.length`),
#     * a SelfRef field chain (`.previously_assigned`).
#
#   Anything else — method call, CREATE expression, arithmetic op,
#   control-flow construct, local VarDecl — fires E6037 fatal via
#   `ces._ces.report_fatal`; pass-unit tests see the ValueError.
#
#   Pure structural pass over a single ClassDecl's INIT body; runs once
#   per `compile_module` for the named entry class. Module mode only —
#   `--single` files don't have entrypoint.json and aren't subject to
#   this constraint (V1 scope). The `(String[] argv)` precondition is
#   guaranteed by `_validate_entry_class` (9038 fires earlier if no such
#   INIT exists).
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Public entry
#       diagnose_entry_init(entry_class, source_path)
#
#   ─ Helpers
#       _is_allowed_rhs(expr, param_names)   — RHS-shape gate per §21
#       _report(source_path, line)           — fires E6037 fatal
# ─────────────────────────────────────────────────────────────────────────────
# """Entry-class INIT field-assign-only diagnostic (E6037).
#
# Per CONSTITUTION §21, the entry class's `INIT(String[] argv)` body
# is restricted to **field-assignment statements only**. No method
# calls (other than size-shape probes on the argv param), no control
# flow, no local variable declarations. This keeps entry construction
# trivial and predictable — by design, nothing user-visible can fail
# or throw between process startup and `start()` taking the lock.
#
# Allowed RHS shapes for each `SelfAssignStmt` (`.field = ...`):
#
#   - A literal (IntLit / StringLit / BoolLit / FloatLit / CharLit).
#   - A bare param reference (`argv`).
#   - An indexed param access (`argv[N]`).
#   - A field-access chain rooted at a param (`argv.length`) — covers
#     the `.length` size probe and any future array-shape probes.
#   - A SelfRef field chain (`.previously_assigned`) — lets the body
#     cross-reference fields it has already assigned earlier.
#
# Anything else — a method call, a CREATE expression, an arithmetic
# op, a control-flow construct, a local-var decl — fires E6037 fatal.
#
# Pure structural pass over a single ClassDecl's INIT body; runs once
# per `compile_module` for the named entry class. Module mode only —
# `--single` files don't have entrypoint.json and aren't subject to
# this constraint (V1 scope).
# """
# from __future__ import annotations
#
# from typing import TYPE_CHECKING
#
# from compiler.common import ces
# from compiler.common.ast_nodes import (
#     INTEGER_LITERALS,
#     BoolLit, CharLit, DuplicateExpr, FieldAccess, FloatLit, IndexExpr,
#     SelfAssignStmt, SelfRef, StringLit, VarRef,
# )
#
# if TYPE_CHECKING:
#     from compiler.common.ast_nodes import ClassDecl
#
#
# _LITERAL_TYPES = (*INTEGER_LITERALS, StringLit, BoolLit, FloatLit, CharLit)
#
#
# def diagnose_entry_init(entry_class: "ClassDecl", source_path: str) -> None:
#     """Validate every statement in the entry class's INIT body.
#
#     Picks the INIT whose param signature matches `(String[] argv)`
#     (validated earlier by `_validate_entry_class` — 9038 fires if no
#     such INIT exists, so by the time this runs it's guaranteed to
#     find one). Walks the body; fires E6037 on the first non-
#     conforming statement and bails."""
#     candidate_inits = []
#     if entry_class.init is not None:
#         candidate_inits.append(entry_class.init)
#     candidate_inits.extend(getattr(entry_class, "extra_inits", []) or [])
#
#     target_init = None
#     for init in candidate_inits:
#         ps = getattr(init, "params", None) or []
#         if (len(ps) == 1
#                 and ps[0].type is not None
#                 and ps[0].type.name == "String"
#                 and getattr(ps[0].type, "is_array", False)):
#             target_init = init
#             break
#     if target_init is None:
#         # 9038 already fired during _validate_entry_class; nothing to
#         # check structurally here.
#         return
#
#     param_names = {p.name for p in (target_init.params or [])}
#     for stmt in target_init.body or []:
#         if not isinstance(stmt, SelfAssignStmt):
#             _report(source_path, getattr(stmt, "line", 0))
#             return
#         if not _is_allowed_rhs(stmt.expr, param_names):
#             _report(source_path, stmt.line)
#             return
#
#
# def _is_allowed_rhs(expr, param_names: set[str]) -> bool:
#     """Return True iff `expr` matches one of the §21-allowed RHS
#     shapes for an entry-class INIT field-assignment."""
#     if isinstance(expr, _LITERAL_TYPES):
#         return True
#     if isinstance(expr, DuplicateExpr):
#         # `.selfPath := DUPLICATE argv[0]` — an explicit copy of an allowed
#         # shape. Since 2026-09-23 the bare `argv[0]` under `:=` is E6040 (a
#         # subscript is a reference), so DUPLICATE is how this INIT spells the
#         # copy it always made.
#         return _is_allowed_rhs(expr.value, param_names)
#     if isinstance(expr, VarRef):
#         return expr.name in param_names
#     if isinstance(expr, IndexExpr):
#         # `argv[i]` — the indexed target must be a param ref. Index
#         # can be a literal or another allowed expression (recurse so
#         # `argv[argv.length - 1]` could legally form, though that's
#         # arithmetic and would be rejected — keep the recursion
#         # narrow: only allow literal indices in V1).
#         target = expr.obj
#         idx = expr.index
#         return (isinstance(target, VarRef)
#                 and target.name in param_names
#                 and isinstance(idx, _LITERAL_TYPES))
#     if isinstance(expr, FieldAccess):
#         target = expr.obj
#         # `argv.length` — size-shape probe on a param.
#         if isinstance(target, VarRef) and target.name in param_names:
#             return True
#         # `.field` — already-assigned SelfRef chain.
#         if isinstance(target, SelfRef):
#             return True
#         # Chained FieldAccess on SelfRef root (`.a.b`).
#         if isinstance(target, FieldAccess):
#             return _is_allowed_rhs(target, param_names)
#     return False
#
#
# def _report(source_path: str, line: int) -> None:
#     """Fire E6037 fatal through CES (or via ValueError in pass-unit tests)."""
#     if ces._ces:
#         ces._ces.report_fatal(6037, source_path, line, 0)
#     raise ValueError(
#         f"line {line}: entry-class INIT body restricted to "
#         f"field-assignment statements (§21). See E6037."
#     )
