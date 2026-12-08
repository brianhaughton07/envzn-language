# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/multi_return_diagnostics.py — Bug #33 multi-return validation
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.multi_return_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Bug #33 multi-return memory-model rules. Within a parenthesized `RETURNS
#   (...)` clause, every class-typed position must agree on REFERENCE-ness
#   (all REFERENCE or none); and at every `MultiAssignStmt` destructure of a
#   method call, the operator must be `=@` iff the called method has at
#   least one REFERENCE return position, else `:=`.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Two independent validators, both extracted from `module_driver.py` during
#   the analyzer-pass / diagnostic-module split. Both raise `ValueError`
#   directly on failure (no E/W code wiring — these are structural rules
#   surfaced as fatal build errors per the original location).
#
#   `_validate_multi_return_homogeneity` walks every method's primary +
#   `extra_returns` slots, filters to class-typed positions, and rejects
#   any disagreement on `is_reference`. Primitives, String, and STATUS slots
#   are exempt — they have no ownership semantics.
#
#   `_validate_multi_assign_operator` is receiver-class-aware: when a call's
#   receiver static type can be resolved via `program.expr_types`, it looks
#   up the called method on THAT class (with inheritance fallback through
#   class extends + interface) and uses its return-position flags. When the
#   class can't be resolved, it falls back to the legacy flat name-only
#   `ref_returning_methods_positions` registry passed in by the pipeline.
#
#   Wired into the pipeline by `analyze/pipeline_definition.build_pipeline()`.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   _validate_multi_return_homogeneity(program)               — class-position rule
#   _resolve_method_decl_on_class(class_name, method, tables) — inheritance lookup
#   _method_has_reference_return_position(method_decl)        — any-REFERENCE flag
#   _validate_multi_assign_operator(program, ref_pos_table)   — operator rule
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.multi_return_diagnostics — Bug #33 multi-return rules.

Two checks on parenthesized multi-return method shapes:

  - Homogeneity: within a method's `RETURNS (...)`, every class-typed
    position must agree on REFERENCE-ness (all REFERENCE or none).
  - Operator selection: a `MultiAssignStmt` destructuring a call must
    use `=@` iff the called method has a REFERENCE return position,
    and `:=` otherwise.

Extracted from `module_driver.py` (analyzer-pass / diagnostic-module
split). Wired into the pipeline by `analyze/pipeline_definition.build_pipeline()`.
"""

from __future__ import annotations
from compiler.analyze.resolve_names import resolve_operand, resolved_of, resolved_table
from compiler.common.type_reading import head_name

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.analyze.support import (
    # DEAD-CANDIDATE 2026-10-08 — `_all_inits`: the body list it fed is executable_bodies now.
    _is_class_typed,
    _iter_method_stmts_in_order,
)
from compiler.common.ast_nodes import MultiAssignStmt, MethodCallExpr, VarDecl, VarRef
from compiler.common import primitives
from compiler.analyze.type_hierarchy import build_type_hierarchy
from compiler.analyze.control_flow_scope import executable_bodies, index_for, member_name
from compiler.analyze.support import report_refused_conversion, slot_fits
from compiler.common.supertype_edges import parent_key

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _validate_multi_return_homogeneity(program: "Program", src: str = "", index=None) -> None:
    """Bug #33 multi-return extension — class-position homogeneity rule.

    Within a method's parenthesized RETURNS, every class-typed position
    must agree on REFERENCE-ness. Either all class positions are flagged
    REFERENCE (the method is a 'REFERENCE-returning' shape) or none are.
    Mixed shapes are a compile error.

    Primitives, String, and STATUS positions are exempt from this check
    — they're value-shaped and have no ownership semantics to disagree
    about.
    """
    class_names = {c.name for c in program.classes}
    # Every declaration with a RETURNS list: METHODs, CONVERSIONS operators and
    # INTERFACE signatures — the rule is about the declared shape, and an
    # operator or a signature declares one too; only METHODs were checked
    # (Phase 7 of 11, step 12). `c` names the declaring class or interface.
    # DEAD-CANDIDATE 2026-10-08 — the METHOD-only loop replaced below.
    # for c in program.classes:
    #     for m in c.methods:
    index = index_for(program, index, src)
    for entry in index.nodes_of_kind(("MethodDecl", "ConversionOp", "MethodSig")):
        m, c = entry.node, entry.nearest_declaration
        if type(c).__name__ not in ("ClassDecl", "InterfaceDecl"):
            continue
        if not m.extra_returns:
            _vouch_agrees(program, m)  # one position: nothing to disagree
            continue
        primary = (m.return_type, getattr(m, "returns_is_reference", False))
        extras = [(p.type, getattr(p, "is_reference", False)) for p in m.extra_returns]
        class_positions = [
            (idx, t, is_ref)
            for idx, (t, is_ref) in enumerate([primary] + extras)
            if _is_class_typed(t, class_names)
        ]
        # A class from another module is not in `class_names`, so a position it
        # names is not judged: proven only when every position is local or plain.
        _tables = getattr(program, "symbols", None)
        judged = _tables is not None and not any(
            not _is_class_typed(t, class_names)
            and _tables.lookup_class(getattr(t, "name", "") or "") is not None
            for t, _ in [primary] + extras
        )
        # Every position that names a class, the module's or a dependency's (String
        # and ByteBuffer are exempt, as in the rule's message).
        from compiler.common import primitives as _prims

        any_class = [
            t
            for t, _ in [primary] + extras
            if _is_class_typed(t, class_names)
            or (
                _tables is not None
                and _tables.lookup_class(getattr(t, "name", "") or "") is not None
                and getattr(t, "name", "") not in _prims.always_present_type_names()
            )
        ]
        if len(any_class) <= 1:
            _vouch_agrees(program, m)  # at most one class position: none to disagree
            continue
        if not class_positions:
            if judged:
                _vouch_agrees(program, m)
            continue
        ref_set = {is_ref for _, _, is_ref in class_positions}
        if len(ref_set) > 1:
            positions_desc = ", ".join(
                f"position {idx} ({'REFERENCE ' if is_ref else ''}{t.name})"
                for idx, t, is_ref in class_positions
            )
            if ces._ces:
                ces._ces.report_fatal(3029, getattr(c, "source_file", "") or src, 0, 0, at=m)
            raise ValueError(
                f"class '{c.name}' / method '{getattr(m, 'name', 'OPERATOR')}': multi-return "
                f"class-typed positions disagree on REFERENCE-ness — "
                f"{positions_desc}. Within a parenthesized RETURNS, "
                f"all class-typed positions must be either all REFERENCE "
                f"(reference) or all non-REFERENCE (owning); primitives + "
                f"String are exempt. See ENVZN_CONSTITUTION.md "
                f"§Memory Model > REFERENCE."
            )
        if judged:
            _vouch_agrees(program, m)


def _vouch_agrees(program, method) -> None:
    """The positive branch (Phase 9 of 11, step 4) of the E3029 rule."""
    if type(method).__name__ != "MethodDecl":
        return
    _ledger = getattr(program, "verdict_ledger", None)
    if _ledger is not None and _ledger.has_entry(method):
        from compiler.analyze.acceptance.obligations import RETURN_REFERENCE_AGREES
        from compiler.analyze.acceptance.proof import vouch

        vouch(program, method, RETURN_REFERENCE_AGREES, "multi_return")


def _resolve_method_decl_on_class(class_name: str, method_name: str, tables):
    """Find a method declaration named `method_name` on `class_name`,
    walking the parent chain (class extends + interface fallback) until
    found or exhausted. Returns the MethodDecl or None.

    Mirrors the inheritance lookup pattern in
    `expr_typing._resolve_method_return_type`.
    """
    if not class_name or tables is None:
        return None
    decl = tables.lookup_class(class_name) or tables.lookup_interface(class_name)
    while decl is not None:
        for m in getattr(decl, "methods", None) or []:
            if getattr(m, "name", None) == method_name:
                return m
        # Only a CLASS has a single EXTENDS parent to climb to.
        parent_name = parent_key(decl, tables) if type(decl).__name__ == "ClassDecl" else None
        if not parent_name:
            return None
        decl = tables.lookup_class(parent_name) or tables.lookup_interface(parent_name)
    return None


def _method_has_reference_return_position(method_decl) -> bool:
    """True iff `method_decl` declares at least one REFERENCE return
    position (primary or any extra). Mirrors the per-position flags
    collected in `_collect_reference_returning_methods_positions`."""
    primary = getattr(method_decl, "returns_is_reference", False)
    extras = [
        getattr(p, "is_reference", False)
        for p in (getattr(method_decl, "extra_returns", None) or [])
    ]
    return bool(primary) or any(extras)


def _kind_of(nm) -> str:
    """string / primitive / class — the coarse classification E2021 already
    uses to decide an `obviously wrong` landing without judging inheritance."""
    if nm == "String":
        return "string"
    if primitives.is_active(nm):
        return "primitive"
    return "class"


def _returned_slot_types(m_decl):
    """The value slots a call to `m_decl` yields, in declaration order.

    `[return_type] + extra_returns`, with the STATUS dropped for a pipe-XOR
    method: `RETURNS (T value | STATUS s)` yields ONE value, not two, because
    the STATUS is the failure branch rather than a bound result. The parser
    guarantees STATUS is the last slot for a pipe return and forbids it
    anywhere else, so dropping the tail is exact, not a heuristic."""
    slots = [getattr(m_decl, "return_type", None)]
    slots += [getattr(pp, "type", None) for pp in (getattr(m_decl, "extra_returns", None) or [])]
    if getattr(m_decl, "return_is_pipe", False):
        slots = slots[:-1]
    return slots


def _check_destructure_shape(
    stmt, m_decl, expr_types, src, owner_decl=None, _hier=None, program=None
) -> bool:
    """(d) and (e) for a multi-assign destructure: does the call return as many
    values as this statement binds names, and does each returned slot fit the
    name it lands in?

    Neither was checked, and both reach clang. `int32 x, int32 y, int32 z :=
    p->two()` against `RETURNS (int32 a, int32 b)` is reported by clang against
    `EV_tuple.hpp` — a kernel header the developer never wrote — and a slot
    bound to the wrong type fails the same way. Both are decidable here from
    the declaration that `m_decl` already holds."""
    if not ces._ces:
        return False
    returned = _returned_slot_types(m_decl)
    # A `VarDecl` binding a call is the ONE-name case of the same destructure:
    # `int32 x := p->two()` against `RETURNS (int32 a, int32 b)` is a shape
    # mismatch for exactly the reason three names would be, and it reached clang
    # for want of being recognised as the same question.
    #
    # `extra_types` is populated only in the per-slot-declaration form; when it
    # is empty the extras are pre-declared variables and this statement declares
    # exactly one name, so only the count of NAMES is known here.
    if isinstance(stmt, VarDecl):
        names = 1
    else:
        names = 1 + len(getattr(stmt, "extra_names", None) or [])
    # The counts either match or they do not — there is no "too many" versus
    # "too few" to distinguish (Brian, 2026-08-31). A destructure is not a
    # partial binding that could be short or long; it is a shape that either
    # is the call's shape or is not one.
    if len(returned) != names:
        ces._ces.report_fatal(
            2073, src, getattr(stmt, "line", 0) or 0, getattr(stmt, "col", 0) or 0, at=stmt
        )
        return False
    # (e) — each returned slot against the type its name declares. Only the
    # per-slot-declaration form carries declared target types; the pre-declared
    # form leaves `extra_types` empty and is left to the assignment arm.
    if isinstance(stmt, VarDecl):
        targets = [getattr(stmt, "type", None)]
    else:
        extra_types = list(getattr(stmt, "extra_types", None) or [])
        if not extra_types:
            return True  # the counts match; the slot types are the assignment arm's
        targets = [getattr(stmt, "first_type", None)] + extra_types
    _tparams = set(getattr(m_decl, "type_params", None) or ())
    _tparams |= set(getattr(owner_decl, "type_params", None) or ())
    _scope = tuple(sorted(_tparams))
    for got, want in zip(returned, targets):
        # The callee's declared slot (in the callee's scope) meets the local's
        # declared type — both resolved, as the algebra reads them.
        got = resolve_operand(program, got, _scope)
        want = resolve_operand(program, want)
        # ONE admission rule, shared with the pipe success-slot check
        # (`analyzer_support.slot_fits`): exact match by default, widened only
        # by `primitives.assignment_admits` and `TypeHierarchy`. Keeping it in
        # one place is what stops "what may land here" from meaning two
        # different things in two checks.
        if slot_fits(got, want, _hier, _tparams):
            continue
        report_refused_conversion(
            got, want, src, getattr(stmt, "line", 0) or 0, getattr(stmt, "col", 0) or 0, at=stmt
        )
        return False
    return True


def _vouch_destructure(program, stmt, claim_name: str) -> None:
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(stmt)
        or claim_name not in ledger.entry_of(stmt).outstanding
    ):
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, stmt, getattr(owed, claim_name), "multi_return")


def _is_pipe(decl) -> bool:
    return any(getattr(t, "name", None) == "STATUS" for t in _returned_slot_types(decl))


def _validate_multi_assign_operator(
    program: "Program",
    ref_returning_methods_positions: dict[str, list[bool]],
    src: str = "",
    index=None,
) -> None:
    """Bug #33 multi-return extension — operator-selection rule.

    When the RHS of a `MultiAssignStmt` is a method call whose declared
    return shape has any REFERENCE position, the destructure operator
    must be `=@`. When the method has no REFERENCE positions, the
    operator must be `:=`.

    Receiver-class-aware: when the receiver's static class can be
    resolved (via `program.expr_types`), look up the called method on
    THAT class (with inheritance fallback) and use ITS return-position
    flags. This avoids false positives from same-named methods on
    unrelated classes (e.g. Iterator.next vs HeterogeneousQueue.next).
    When the receiver's class can't be resolved (UNKNOWN_TYPE, etc.),
    falls back to the legacy name-only lookup.
    """
    expr_types = resolved_table(program, index) or {}
    tables = getattr(program, "symbols", None)
    # The analyzer's existing ancestor authority — EXTENDS chain and IMPLEMENTS
    # clause. Built once; pure/derived, so it changes no emit.
    _hier = build_type_hierarchy(tables) if tables is not None else None
    # FOREIGN BIND declarations, by name. Post-merge this is every file's binds
    # flattened together, which is safe for the SHAPE question: a duplicate bind
    # of the same C function declares the same signature (the kernel and
    # Networking both bind `hypot`, `ev_mutex_destroy` and others identically),
    # and two that genuinely disagreed would be a defect this check is not the
    # place to catch.
    _foreign_by_name = {fd.name: fd for fd in (getattr(program, "foreigns", None) or [])}
    # DEAD-CANDIDATE 2026-10-08 — the INIT-and-METHOD body list replaced by the loop below.
    # for c in program.classes:
    #     # Bug #169 (same lesson as pipe_caller_diagnostics): `src` here is the
    #     # MERGED program-level source_file, which is EMPTY for kernel and every
    #     # multi-file module build — so a diagnostic rendered as `:584:13` with
    #     # no filename, which is not a structured `file:line:col` and so not a
    #     # conforming CES report. The offending CLASS knows its own file.
    #     csrc = getattr(c, "source_file", "") or src
    #     bodies = []
    #     for ii in _all_inits(c):
    #         bodies.append(("INIT", ii.body))
    #     for m in c.methods:
    #         bodies.append((m.name, m.body))
    #     for mname, body in bodies:
    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP; operators and CLEANUP were never walked (Phase 7 of 11, step 12).
    index = index_for(program, index, src)
    for owner, c, body in executable_bodies(index):
        # Bug #169 (same lesson as pipe_caller_diagnostics): `src` here is the
        # MERGED program-level source_file, which is EMPTY for kernel and every
        # multi-file module build — so a diagnostic rendered as `:584:13` with
        # no filename, which is not a structured `file:line:col` and so not a
        # conforming CES report. The offending CLASS knows its own file.
        csrc = getattr(c, "source_file", "") or src
        mname = member_name(c, owner)
        for stmt in _iter_method_stmts_in_order(body):
            # Both binding forms ask the same question of the same call.
            if isinstance(stmt, MultiAssignStmt):
                rhs = stmt.rhs
            elif isinstance(stmt, VarDecl):
                rhs = getattr(stmt, "init", None)
            else:
                continue
            if not isinstance(rhs, MethodCallExpr):
                continue
            method_name = rhs.method

            # Receiver-aware lookup first. Resolve the receiver's
            # static class via the typing side-table and find the
            # called method declaration on that class (with
            # inheritance fallback).
            method_has_ref_pos = None
            recv_t = resolved_of(expr_types, rhs.obj)
            recv_class_name = head_name(recv_t) if recv_t is not None else None
            # A FOREIGN call is a MethodCallExpr whose receiver is the
            # `FOREIGN` SENTINEL, not a value — it types as `?`, so the
            # class path below cannot reach it. Its declaration is a
            # `FOREIGN BIND` at the top of the same file, which is a direct
            # lookup by name rather than a search, and it carries
            # `return_type` / `extra_returns` exactly like a MethodDecl. So
            # the SAME shape check applies: does the bind return as many
            # values as this statement binds names, and does each returned
            # slot fit the name it lands in.
            if (
                isinstance(getattr(rhs, "obj", None), VarRef)
                and getattr(rhs.obj, "name", None) == "FOREIGN"
            ):
                _fd = _foreign_by_name.get(method_name)
                if _fd is not None:
                    if _check_destructure_shape(
                        stmt, _fd, expr_types, csrc, _hier=_hier, program=program
                    ) and isinstance(stmt, MultiAssignStmt):
                        if not _is_pipe(_fd):
                            _vouch_destructure(program, stmt, "SHAPE_MATCHES_CALL")
                        if stmt.op != "=@" and not _method_has_reference_return_position(_fd):
                            # A BIND returns values: `:=` is its operator (E3030).
                            _vouch_destructure(program, stmt, "OPERATOR_MATCHES_REFERENCE")
                continue
            if recv_class_name and recv_class_name != "?" and tables is not None:
                m_decl = _resolve_method_decl_on_class(recv_class_name, method_name, tables)
                if m_decl is not None:
                    method_has_ref_pos = _method_has_reference_return_position(m_decl)
                    if _check_destructure_shape(
                        stmt,
                        m_decl,
                        expr_types,
                        csrc,
                        owner_decl=(
                            tables.lookup_class(recv_class_name)
                            or tables.lookup_interface(recv_class_name)
                        ),
                        _hier=_hier,
                        program=program,
                    ) and isinstance(stmt, MultiAssignStmt):
                        if not _is_pipe(m_decl):
                            _vouch_destructure(program, stmt, "SHAPE_MATCHES_CALL")
                        # Judged from the declaration (not the name-only fallback):
                        # `=@` iff a REFERENCE position (E3030 / E3031, both fatal).
                        if (stmt.op == "=@") == bool(method_has_ref_pos):
                            _vouch_destructure(program, stmt, "OPERATOR_MATCHES_REFERENCE")

            # Fallback to name-only when receiver class can't be
            # resolved (preserves legacy behavior for those sites).
            if method_has_ref_pos is None:
                method_has_ref_pos = method_name in ref_returning_methods_positions

            # The OPERATOR rule below is about the destructure operator
            # (`:=` vs `=@`) and applies to MultiAssignStmt only. A VarDecl
            # reaches this walk for the SHAPE check above; running the
            # operator rule on it fired E3030 on a correct declaration.
            if not isinstance(stmt, MultiAssignStmt):
                continue

            if not method_has_ref_pos:
                # Method has no REFERENCE positions — operator must be :=.
                if stmt.op == "=@":
                    if ces._ces:
                        ces._ces.report_fatal(
                            3030,
                            csrc,
                            getattr(stmt, "line", 0) or 0,
                            getattr(stmt, "col", 0) or 0,
                            at=stmt,
                        )
                    raise ValueError(
                        f"class '{c.name}' / {mname}: multi-assign "
                        f"`{stmt.first_name}, ... =@ <call>` requires the "
                        f"called method to have at least one REFERENCE "
                        f"return position. `{method_name}` has none — "
                        f"use `:=` instead. See ENVZN_CONSTITUTION.md "
                        f"§Memory Model > REFERENCE."
                    )
            else:
                # Method has at least one REFERENCE position — operator
                # must be =@.
                if stmt.op != "=@":
                    if ces._ces:
                        ces._ces.report_fatal(
                            3031,
                            csrc,
                            getattr(stmt, "line", 0) or 0,
                            getattr(stmt, "col", 0) or 0,
                            at=stmt,
                        )
                    raise ValueError(
                        f"class '{c.name}' / {mname}: multi-assign "
                        f"`{stmt.first_name}, ... {stmt.op} <call>` "
                        f"binds the result of `{method_name}` which "
                        f"returns at least one REFERENCE position. "
                        f"Use `=@` to bind the destructure as a "
                        f"non-owning handle. See ENVZN_CONSTITUTION.md "
                        f"§Memory Model > REFERENCE."
                    )
