# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/multi_return_diagnostics.py — multi-return validation
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.multi_return_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Multi-return memory-model rules. Within a parenthesized `RETURNS
#   (...)` clause, every class-typed position must agree on REFERENCE-ness
#   (all REFERENCE or none); and at every `MultiAssignStmt` destructure of a
#   method call, the operator must be `=@` iff the called method has at
#   least one REFERENCE return position, else `:=`.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Two independent validators. Both report fatal CES errors: E3029 (mixed
#   REFERENCE-ness), E3030 / E3031 (wrong destructure operator), E2073 and
#   the refused-conversion codes (destructure shape). With no CES engine (a
#   bare unit-test run) they raise `ValueError` instead.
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
#   _vouch_agrees(program, method)                            — its positive verdict
#   _resolve_method_decl_on_class(class_name, method, tables) — inheritance lookup
#   _method_has_reference_return_position(method_decl)        — any-REFERENCE flag
#   _kind_of(nm) / _returned_slot_types(m_decl)               — slot helpers
#   _check_destructure_shape(...) / _vouch_destructure(...)   — slot count + types
#   _is_pipe(decl)                                            — pipe-shaped callee
#   _validate_multi_assign_operator(program, ref_pos_table)   — operator rule
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.multi_return_diagnostics — multi-return rules.

Two checks on parenthesized multi-return method shapes:

  - Homogeneity: within a method's `RETURNS (...)`, every class-typed
    position must agree on REFERENCE-ness (all REFERENCE or none).
  - Operator selection: a `MultiAssignStmt` destructuring a call must
    use `=@` iff the called method has a REFERENCE return position,
    and `:=` otherwise.

Wired into the pipeline by `analyze/pipeline_definition.build_pipeline()`.
"""

from __future__ import annotations
from compiler.analyze.resolve_names import resolve_operand, resolved_of, resolved_table
from compiler.common.type_reading import head_name

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.analyze.support import (
    _is_class_typed,
    _iter_method_stmts_in_order,
)
from compiler.common.ast_nodes import (
    IndexExpr,
    MethodCallExpr,
    MultiAssignStmt,
    PipeResultExpr,
    VarDecl,
    VarRef,
)
from compiler.common import primitives
from compiler.analyze.type_hierarchy import build_type_hierarchy
from compiler.analyze.control_flow_scope import executable_bodies, index_for, member_name
from compiler.analyze.support import report_refused_conversion, slot_fits
from compiler.common.supertype_edges import parent_key

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _validate_multi_return_homogeneity(program: "Program", src: str = "", index=None) -> None:
    """Does:    rejects a parenthesized RETURNS whose class-typed positions disagree on
             REFERENCE-ness: either every class position is REFERENCE or none is.
    When:    the analyzer pipeline's multi-return homogeneity pass (pipeline_definition);
             also test_passes, test_returns_family_reach and test_return_proofs.
    Expects: program: the analyzed Program; its `symbols` tables, when present, name a
             dependency's classes. src: the fallback source file. index: the node index, or
             None to build one.
    Returns: nothing.
    Mutates: the verdict ledger, through _vouch_agrees: a declaration with one position, at
             most one class position, or agreeing positions all judged here.
    Fails:   a position naming another module's class is not judged, so a declaration with
             one is not vouched unless it has at most one class position.
    Errors:  E3029 for mixed positions, fatal, so the build fails, in the declaring class's
             file. With no CES engine, a ValueError listing the positions.

    Every declaration with a RETURNS list is read: METHODs, CONVERSIONS operators and
    INTERFACE signatures — the rule is about the declared shape, and an operator or a
    signature declares one too.
    Primitives, String and STATUS positions are exempt — they are value-shaped and have no
    ownership semantics to disagree about (String and ByteBuffer are left out of the
    class-position count).
    """
    class_names = {c.name for c in program.classes}
    # Every declaration with a RETURNS list: METHODs, CONVERSIONS operators and
    # INTERFACE signatures — the rule is about the declared shape, and an
    # operator or a signature declares one too. `c` names the declaring class or
    # interface.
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
    """Does:    vouches RETURN_REFERENCE_AGREES on a METHOD: the positive branch of the E3029
             rule.
    When:    _validate_multi_return_homogeneity, on each positive branch.
    Expects: program: the Program, possibly carrying a verdict_ledger. method: the declaration.
    Returns: nothing.
    Mutates: the verdict ledger, recording the claim with source "multi_return".
    Fails:   does nothing for an operator or a signature, when there is no ledger, or when the
             method has no entry.
    Errors:  none of its own; an error from vouch propagates.
    """
    if type(method).__name__ != "MethodDecl":
        return
    _ledger = getattr(program, "verdict_ledger", None)
    if _ledger is not None and _ledger.has_entry(method):
        from compiler.analyze.acceptance.obligations import RETURN_REFERENCE_AGREES
        from compiler.analyze.acceptance.proof import vouch

        vouch(program, method, RETURN_REFERENCE_AGREES, "multi_return")


def _resolve_method_decl_on_class(class_name: str, method_name: str, tables):
    """Does:    finds the method named `method_name` on a class or interface, climbing a
             class's EXTENDS chain until found or exhausted.
    When:    _validate_multi_assign_operator, for a call whose receiver type resolved.
    Expects: class_name: the receiver's class or interface name. method_name: the method.
             tables: the symbol tables, or None.
    Returns: the first matching MethodDecl; None for an empty name, no tables, an unknown
             type, or a chain without the method. An interface's parents are not searched.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.

    Mirrors the inheritance lookup in `expr_typing._resolve_method_return_type`.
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
    """Does:    tests whether a declaration has at least one REFERENCE return position,
             primary or extra.
    When:    _validate_multi_assign_operator, for a resolved method or a FOREIGN BIND.
    Expects: method_decl: a MethodDecl or ForeignDecl.
    Returns: True when `returns_is_reference` or any extra return's `is_reference` is set.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Mirrors the per-position flags collected in
    `reference_field_diagnostics._collect_reference_returning_methods_positions`.
    """
    primary = getattr(method_decl, "returns_is_reference", False)
    extras = [
        getattr(p, "is_reference", False)
        for p in (getattr(method_decl, "extra_returns", None) or [])
    ]
    return bool(primary) or any(extras)


def _kind_of(nm) -> str:
    """Does:    classifies a type name as "string", "primitive" or "class": the coarse split
             E2021 uses to decide an obviously wrong landing without judging inheritance.
    When:    no caller in the compiler or the tests.
    Expects: nm: a type name.
    Returns: "string" for String; "primitive" for an active primitive; "class" for anything
             else.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if nm == "String":
        return "string"
    if primitives.is_active(nm):
        return "primitive"
    return "class"


def _returned_slot_types(m_decl):
    """Does:    lists the value slots a call to a declaration yields, in declaration order.
    When:    _check_destructure_shape and _is_pipe.
    Expects: m_decl: a MethodDecl or ForeignDecl.
    Returns: `[return_type] + extra_returns` types, with the last slot (the STATUS) dropped
             for a pipe-XOR method: `RETURNS (T value | STATUS s)` yields ONE value.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The parser guarantees STATUS is the last slot for a pipe return and forbids it anywhere
    else, so dropping the tail is exact, not a heuristic.
    """
    slots = [getattr(m_decl, "return_type", None)]
    slots += [getattr(pp, "type", None) for pp in (getattr(m_decl, "extra_returns", None) or [])]
    if getattr(m_decl, "return_is_pipe", False):
        slots = slots[:-1]
    return slots


def _is_one_success_slot(expr) -> bool:
    """Does:    tests whether an expression reads one pipe success slot: `$RETURNED` or
             `$RETURNED[i]`.
    When:    _validate_multi_assign_operator, for a multi-name destructure's right side.
    Expects: expr: an expression, or None.
    Returns: True for a `$=` slot token, bare or indexed; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(expr, IndexExpr):
        expr = expr.obj
    return isinstance(expr, PipeResultExpr) and expr.kind == "slot"


def _check_destructure_shape(
    stmt, m_decl, expr_types, src, owner_decl=None, _hier=None, program=None
) -> bool:
    """Does:    checks a destructure, or a one-name VarDecl, against the call it binds: the
             call returns as many values as the statement binds names (d), and each returned
             slot fits the declared type it lands in (e).
    When:    _validate_multi_assign_operator, for a FOREIGN BIND call and for a method call
             whose receiver type resolved.
    Expects: stmt: a MultiAssignStmt or VarDecl. m_decl: the callee's declaration.
             expr_types: the resolved types (not read). src: the source file. owner_decl: the
             receiver's class or interface, for its type parameters, or None. _hier: the type
             hierarchy, or None. program: the Program, for resolving types.
    Returns: True when the counts match and every declared slot fits, or when the counts match
             and the names are pre-declared (their types are the assignment arm's); False
             after a report, and always False with no CES engine.
    Mutates: nothing.
    Fails:   returns False without judging when no CES engine is active.
    Errors:  E2073 for a count mismatch; a refused conversion through
             report_refused_conversion (E10096, or E2139 / E2145 / E2147 / E2149 for an
             octet) for a slot that does not fit. Both fatal, so the build fails.

    Neither was checked, and both reach clang: `int32 x, int32 y, int32 z := p->two()`
    against `RETURNS (int32 a, int32 b)` is reported by clang against `EV_tuple.hpp` — a
    kernel header the developer never wrote — and a slot bound to the wrong type fails the
    same way. The counts either match or they do not — there is no "too many" versus "too
    few". The slot rule is slot_fits, shared with the pipe success-slot
    check, so "what may land here" means one thing.
    """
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
    # "too few" to distinguish. A destructure is not a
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
        # (`analyze.support.slot_fits`): exact match by default, widened only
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
    """Does:    vouches one destructure claim on a statement where it is outstanding.
    When:    _validate_multi_assign_operator, for SHAPE_MATCHES_CALL and
             OPERATOR_MATCHES_REFERENCE.
    Expects: program: the Program, possibly carrying a verdict_ledger. stmt: the
             MultiAssignStmt. claim_name: an attribute name in acceptance.obligations.
    Returns: nothing.
    Mutates: the verdict ledger, recording the claim with source "multi_return".
    Fails:   does nothing when there is no ledger, the statement has no entry, or the claim
             is not outstanding.
    Errors:  none of its own; an error from vouch propagates.
    """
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
    """Does:    tests whether any value slot of a declaration is typed STATUS.
    When:    _validate_multi_assign_operator, before vouching SHAPE_MATCHES_CALL.
    Expects: decl: a MethodDecl or ForeignDecl.
    Returns: True when a slot _returned_slot_types yields is named STATUS. A pipe-XOR
             method's STATUS is already dropped there, so this is True only for a STATUS
             that is a bound result, such as a comma `(T, STATUS)` return.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return any(getattr(t, "name", None) == "STATUS" for t in _returned_slot_types(decl))


def _validate_multi_assign_operator(
    program: "Program",
    ref_returning_methods_positions: dict[str, list[bool]],
    src: str = "",
    index=None,
) -> None:
    """Does:    checks every destructure of a call: its shape against the callee
             (_check_destructure_shape), and its operator: `=@` iff the callee has a
             REFERENCE return position, else `:=`.
    When:    the analyzer pipeline's multi-assign pass (pipeline_definition), given
             _collect_reference_returning_methods_positions; also test_passes.
    Expects: program: the analyzed Program. ref_returning_methods_positions: method name ->
             per-position REFERENCE flags, the name-only fallback. src: the fallback source
             file. index: the node index, or None to build one.
    Returns: nothing.
    Mutates: the verdict ledger, through _vouch_destructure: SHAPE_MATCHES_CALL for a
             non-pipe shape that matched, OPERATOR_MATCHES_REFERENCE for an operator
             judged from the declaration.
    Fails:   a call whose callee cannot be found, by receiver type or FOREIGN BIND name, gets
             no shape check; its operator is judged by name alone. A VarDecl gets the shape
             check only.
    Errors:  E2073 and refused conversions through _check_destructure_shape, and E2073 for
             several names bound to one `$RETURNED` slot; E3030 for `=@`
             over a callee with no REFERENCE position; E3031 for `:=` over one with a
             REFERENCE position. All fatal, so the build fails, in the class's own file. With
             no CES engine, a ValueError for E3030 / E3031.

    Receiver-class-aware: when the receiver's static class resolves, the called method is
    looked up on THAT class (with inheritance fallback), which avoids false positives from
    same-named methods on unrelated classes (Iterator.next vs HeterogeneousQueue.next). A
    FOREIGN call's receiver is the `FOREIGN` sentinel, which types as `?`, so its FOREIGN
    BIND is found by name; a duplicate bind of the same C function declares the same
    signature. Every executable body is walked — METHOD, INIT, extra INIT, CONVERSIONS
    operator and CLEANUP. The merged program's `src` is empty for the kernel and every
    multi-file module, so a report uses the offending class's own file.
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
    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP.
    index = index_for(program, index, src)
    for owner, c, body in executable_bodies(index):
        # As in pipe_caller_diagnostics, `src` here is the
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
            if isinstance(stmt, MultiAssignStmt) and _is_one_success_slot(rhs):
                # `$RETURNED` is `$RETURNED[0]` (I.M.i(c)) and `$RETURNED[i]` is slot i: ONE
                # value either way, so several names cannot be its shape. It reached clang
                # as `_EvGet` of a scalar (gh #709); each slot is read by its index.
                if ces._ces:
                    ces._ces.report_fatal(
                        2073,
                        csrc,
                        getattr(stmt, "line", 0) or 0,
                        getattr(stmt, "col", 0) or 0,
                        at=stmt,
                    )
                raise ValueError("E2073: a multi-assign binds several names to one $RETURNED slot")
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
