# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/reference_field_diagnostics.py — REFERENCE field/handle/return-site
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.reference_field_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Bug #29 / #30 / #33 cluster — structural validation of every
#   REFERENCE-related assignment and return site. Three validators (fields,
#   local handles, return sites) share one condition engine
#   (`_structural_validate`) that checks the source against the four allowed
#   structural shapes (Conditions 1a, 1b, 2, 3). Also builds the
#   REFERENCE-returning-method registries that downstream passes consume.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Codes fired: E10086 (general structural reject; carries detailed
#   error context). Several call sites raise `ValueError` directly without
#   routing through CES — the original `module_driver` callers used that
#   for fatal-stop discipline; preserved here.
#
#   The condition engine accepts these source shapes for an `=@` to a
#   REFERENCE field / handle local, or for a RETURN in a
#   REFERENCE-returning method:
#     - 1a: bare SELF.
#     - 1b: `._owningField` — FieldAccess on SelfRef where the field is a
#       non-REFERENCE owning field on the enclosing class.
#     - 2:  in INIT, source is an INIT parameter (mutation-locked).
#     - 3:  source is a call to a REFERENCE-returning method (consulted
#       via the receiver-class-aware registry first, then the legacy flat
#       name set).
#
#   The three top-level validators (`_validate_reference_fields`,
#   `_validate_local_handles`, `_validate_reference_returns`) each iterate
#   the program in their characteristic shape and route every site through
#   the engine. `_collect_reference_returning_methods` and
#   `_collect_reference_returning_methods_positions` build the registries
#   passed in to dependents.
#
#   Extracted from `module_driver.py` (analyzer-pass / diagnostic-module
#   split). Wired into the pipeline by `analyze/pipeline_definition.build_pipeline()`.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   _validate_reference_fields(program, ...)              — Bug #29
#   _structural_validate(class_decl, field_name, ...)     — shared engine
#   _collect_reference_returning_methods_positions(...)   — per-position flags
#   _collect_reference_returning_methods(program, ...)    — flat name set
#   _validate_local_handles(program, ...)                  — Bug #30
#   _validate_reference_returns(program, ...)              — Bug #33 Ext. A
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.reference_field_diagnostics — REFERENCE field / handle /
return-site structural validation (Bug #29 / #30 / #33).

Three validators plus the shared `_structural_validate` engine and the
two REFERENCE-returning-method collectors:

  - `_validate_reference_fields`  — Bug #29: per-INIT `=@` coverage of
    non-optional REFERENCE fields + structural validation of every
    REFERENCE-field `=@` site.
  - `_validate_local_handles`     — Bug #30: structural validation of
    `=@`-bound locals + the V1 single mode-flip rule.
  - `_validate_reference_returns` — Bug #33 Ext. A: every RETURN in a
    REFERENCE-returning method yields a structurally valid referent.
  - `_structural_validate`        — the shared condition engine.
  - `_collect_reference_returning_methods` / `_..._positions` — build
    the REFERENCE-returning-method registries the validators consume.

Extracted from `module_driver.py` (analyzer-pass / diagnostic-module
split). Wired into the pipeline by `analyze/pipeline_definition.build_pipeline()`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.analyze.control_flow_scope import (
    executable_bodies,
    index_for,
    member_name,
    owner_params,
)
from compiler.common.ast_node_index import group_by_node
from compiler.common import ces
from compiler.common.ast_nodes import (
    NoneLit,
    IndexExpr,
    SelfRef,
    FieldAccess,
    VarRef,
    MethodCallExpr,
    IdentityExpr,
    VarDecl,
    AssignStmt,
    ReturnStmt,
    MultiReturnStmt,
)
from compiler.analyze.support import (
    _all_inits,
    _iter_self_assigns,
    _iter_method_stmts_in_order,
)
from compiler.analyze.receiver_diagnostics import is_ref_returning_call
from compiler.analyze.resolve_names import is_read_only_borrow, resolved_of, resolved_table
from compiler.common.type_reading import is_mutable_reference, is_reference
from compiler.analyze.lifetime_analysis import is_return_safe_handle
from compiler.common.primitives import is_primitive

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program, ClassDecl


def _fire(code: int, src: str, line: int, msg: str, detail: str | None = None, at=None) -> None:
    """Route a hard error through CES when live (real compile → report_fatal),
    and ALWAYS raise ValueError so the pass-unit harness (ces._ces is None)
    captures the code. Mirrors the dual-mode helper in the sibling
    `*_diagnostics` passes. `detail` (when given) is the per-site context line
    printed beneath the located message."""
    if ces._ces:
        # `at` was accepted and then DROPPED — the parameter existed, callers
        # passed it, and it never reached the reporter, so every error routed
        # through here rendered as a bare point with no caret. `_warn` next door
        # forwards it correctly; this is the pair made consistent. The column
        # comes from the node too, rather than a hardcoded 0.
        ces._ces.report_fatal(
            code,
            src,
            line,
            (getattr(at, "col", 0) or 0) if at is not None else 0,
            detail=detail,
            at=at,
        )
    raise ValueError(f"line {line}: {msg} (E{code})")


def _warn(code: int, src: str, line: int, msg: str, at=None) -> None:
    """Advisory (non-blocking): report through CES when live and RETURN so
    compilation continues; raise ValueError only in the pass-unit harness
    (ces._ces is None) so `run_pass` can capture the code."""
    if ces._ces:
        ces._ces.report_warning(code, src, line, at=at)
        return
    raise ValueError(f"line {line}: {msg} (W{code})")


def _source_is_self_reachable(expr) -> bool:
    """True when `expr` names storage reachable through SELF's own owning
    chain — i.e. a borrow is *provable* because the holder (transitively)
    owns the referent, so it outlives the holder. This is exactly Condition 1
    of `_structural_validate` (1a bare SELF; 1b/1c/1d a FieldAccess chain
    bottoming at SELF), unwrapping IndexExpr as that engine does.

    ARC force-borrow baseline (E3032): this predicate IS the documented
    "provable-borrow set" for stored references. It is deliberately purely
    structural (no flow analysis) so the set is stable — widening it later
    (e.g. proving more borrows via dataflow) would retroactively turn an
    accepted strong handle into an error, which must be a conscious,
    opt-in change, not a silent consequence of improving the prover."""
    while isinstance(expr, IndexExpr):
        expr = expr.obj
    if isinstance(expr, SelfRef):
        return True
    if isinstance(expr, FieldAccess):
        cur: object = expr  # descends to an arbitrary node
        while isinstance(cur, FieldAccess):
            cur = cur.obj
        return isinstance(cur, SelfRef)
    return False


def _vouch_bound(program, cls) -> None:
    """REFERENCE_FIELDS_BOUND (Phase 9 of 11, step 4)."""
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(cls)
        or not ledger.entry_of(cls).owes("REFERENCE_FIELDS_BOUND")
    ):
        return
    from compiler.analyze.acceptance.obligations import REFERENCE_FIELDS_BOUND
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, cls, REFERENCE_FIELDS_BOUND, "reference_fields")


def _validate_reference_fields(
    program: "Program",
    ref_returning_methods: set[str] | None = None,
    ref_returning_by_class: dict | None = None,
) -> None:
    """Bug #29 — REFERENCE-field validation across the program.

    Two checks per class with REFERENCE fields:

    1. **Per-INIT verification**: every non-optional REFERENCE field must
       be assigned with `=@` somewhere in the INIT body. Missing = error.
    2. **Structural validation**: every `=@` site whose LHS is a REFERENCE
       field must satisfy one of the two structural conditions:
         - Condition 1: source is reachable through SELF's owning fields
           (e.g. `._owned_field`, or chained owning access)
         - Condition 2: in INIT, source is a parameter of that INIT
           (mutation-locked at INIT — Bug #26 territory; here we just
           record the condition is met)

    MVP scope: Condition 1 accepts SELF or `._owning_field`. Chained
    `._a._b.c` and Condition 1 via local-handle chains are deferred
    (would need flow tracking).
    """
    for c in program.classes:
        # V1 Part H: SHARED MUTABLE REFERENCE fields are lifetime-checked by
        # the same structural conditions as plain REFERENCE fields (only the
        # exclusivity guarantee is waived, not the lifetime one).
        ref_fields = [
            f
            for f in c.fields
            if getattr(f, "is_reference", False) or getattr(f, "is_mutable_reference", False)
        ]
        if not ref_fields:
            _vouch_bound(program, c)  # no REFERENCE field to bind
            continue

        # Per-INIT verification: every non-optional REFERENCE field must
        # be assigned with `=@` in *every* INIT overload.
        non_optional_refs = [f for f in ref_fields if not f.type.is_optional]
        if non_optional_refs:
            all_inits = _all_inits(c)
            if not all_inits:
                _fire(
                    1121,
                    getattr(c, "source_file", ""),
                    getattr(c, "line", 0) or 0,
                    f"class '{c.name}': non-optional REFERENCE fields "
                    f"({', '.join(f.name for f in non_optional_refs)}) require "
                    f"an INIT method that assigns each one with `=@`",
                    at=c,
                )
            ref_names_for_init = {f.name for f in ref_fields}
            for ii in all_inits:
                init_assigned: set[str] = set()
                for sa in _iter_self_assigns(ii.body):
                    # Bug #30: bare = or := on a REFERENCE field is a hard error.
                    # Catch this here (in the per-INIT pass) so the diagnostic
                    # eclipses the more generic "INIT does not assign X" message.
                    if sa.field in ref_names_for_init and sa.op != "=@":
                        _fire(
                            1120,
                            getattr(c, "source_file", ""),
                            getattr(sa, "line", 0) or getattr(ii, "line", 0) or 0,
                            f"class '{c.name}': REFERENCE field `.{sa.field}` "
                            f"requires the rebind operator `=@` (in INIT). "
                            f"Bare `=` and `:=` are not valid on REFERENCE fields",
                            at=sa,
                        )
                    if sa.op == "=@":
                        init_assigned.add(sa.field)
                missing = [f.name for f in non_optional_refs if f.name not in init_assigned]
                if missing:
                    _fire(
                        1121,
                        getattr(c, "source_file", ""),
                        getattr(ii, "line", 0) or getattr(c, "line", 0) or 0,
                        f"class '{c.name}': INIT does not assign non-optional "
                        f"REFERENCE field(s) {', '.join(missing)} with `=@`",
                        at=ii,
                    )
        # Every INIT bound every required REFERENCE field (E1121, fatal), and the
        # CLEANUP read rule (E2076) ran before this pass.
        _vouch_bound(program, c)

        # Structural validation at every `=@` site whose LHS is a
        # REFERENCE field on this class.
        ref_field_names = {f.name for f in ref_fields}
        # ARC force-borrow (E3032): `SHARED MUTABLE REFERENCE` is the
        # strong-requestable field form (it waives exclusivity to share a
        # monitor across holders, lowering to the refcounted `_ev_shared<T>`
        # when its referent escapes). When such a field's referent is instead
        # SELF-reachable, a borrow is provable and shared ownership is
        # unjustified — fire E3032 ("force the borrow"). Plain `REFERENCE`
        # fields are always borrows and never trigger this.
        smr_field_names = {f.name for f in ref_fields if getattr(f, "is_mutable_reference", False)}
        # ARC E3034: reference fields into VALUE storage (T[] / {T} / {K:V} /
        # char[]) have no per-element heap object to reference-count, so an
        # *escaping* one (a source that fails the structural conditions) cannot
        # be made safe — there is no runtime _ev_weak net as there is for a
        # heap-object reference. A structurally-proven one (Condition 1/2 —
        # e.g. every kernel iterator/view, mutation-locked at INIT) is fine.
        value_storage_ref_fields = {
            f.name
            for f in ref_fields
            if getattr(f.type, "is_array", False)
            # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
            #   or getattr(f.type, "is_brace", False)
        }
        # ARC W10092: an SMR field whose referent is shared-eligible is a
        # *strong* (refcounted) reference — unless force-borrow (E3032) rejects
        # it. Surface every such promotion at its binding site so ARC's runtime
        # cost is visible where the analyzer chose it.
        # DEAD-CANDIDATE 2026-09-26 — only read by the retired W10092 check below.
        # _shared_elig = getattr(program, "shared_eligible_types", None) or frozenset()
        # strong_smr_fields = {
        #     f.name for f in ref_fields
        #     if getattr(f, "is_mutable_reference", False)
        #     and getattr(f.type, "name", "") in _shared_elig
        # }
        src_file = getattr(c, "source_file", "") or ""
        # Build owning-field name set: every non-REFERENCE class-typed field
        # whose value SELF owns. Used by Condition 1.
        owning_field_names = {
            f.name
            for f in c.fields
            if not getattr(f, "is_reference", False)
            and not getattr(f, "is_mutable_reference", False)
            and not getattr(f, "foreign_cpp_type", None)
        }

        method_contexts = []
        for ii in _all_inits(c):
            method_contexts.append(("INIT", ii.body, {p.name for p in ii.params}))
        for m in c.methods:
            method_contexts.append((m.name, m.body, {p.name for p in m.params}))

        for mname, mbody, mparams in method_contexts:
            is_init = mname == "INIT"
            for sa in _iter_self_assigns(mbody):
                if sa.field not in ref_field_names:
                    continue
                # Bug #30 ("REFERENCE fields require =@") used to be enforced
                # here by a bare `raise ValueError` that hand-wrote all four
                # protocol parts into an f-string — including a
                # "§Memory Model > REFERENCE" ref in a form the catalog
                # validator would reject. It was DEAD: E1111
                # (syntax:reference-requires-rebind-op) covers the same
                # condition and fires first, with a real code, location and
                # remedy. Probed 2026-08-04 — `.peer = n` on a REFERENCE field
                # reports E1111, never reached this branch. Removed rather than
                # migrated: migrating dead code would have banked debt that did
                # not exist.
                # ARC force-borrow (E3032): a SHARED MUTABLE REFERENCE field
                # bound to a SELF-reachable source has a provable borrow —
                # shared (refcounted) ownership is not justified. Own the
                # monitor directly (a plain field), or hold a plain REFERENCE
                # if read-only observation suffices.
                if sa.field in smr_field_names and _source_is_self_reachable(sa.expr):
                    line = getattr(sa.expr, "line", 0) or getattr(c, "line", 0)
                    _fire(
                        3032,
                        src_file,
                        line,
                        f"class '{c.name}': SHARED MUTABLE REFERENCE field "
                        f"`.{sa.field}` binds a SELF-reachable referent — a "
                        f"borrow is provable, so shared ownership is not "
                        f"justified; own the monitor directly or use a "
                        f"plain REFERENCE",
                    )
                # ARC W10092: a permitted strong reference (shared-eligible
                # referent, not force-borrow-rejected above) — surface the
                # promotion here, where the analyzer mints the strong handle.
                # DEAD-CANDIDATE 2026-09-26 — SHARED MUTABLE REFERENCE auto-promotion
                # retired (Brian): nothing is promoted, so there is nothing to warn
                # about; an unprovable binding is E3048 (verify/shared_ref_flow.py).
                # Unreachable already — `strong_smr_fields` is built from the emptied
                # shared-eligible set. Remove after a clean full-suite run.
                # if (sa.field in strong_smr_fields
                #         and not _source_is_self_reachable(sa.expr)):
                #     line = getattr(sa.expr, "line", 0) or getattr(c, "line", 0)
                #     _warn(10092, src_file, line,
                #           f"class '{c.name}': SHARED MUTABLE REFERENCE field "
                #           f"`.{sa.field}` is promoted to a strong (refcounted) "
                #           f"ARC handle — the referent escapes and a borrow is "
                #           f"not provable")
                structural = _structural_validate(
                    c,
                    sa.field,
                    sa.expr,
                    mname,
                    is_init=is_init,
                    init_params=mparams if is_init else set(),
                    owning_fields=owning_field_names,
                    ref_returning_methods=ref_returning_methods,
                    ref_returning_by_class=ref_returning_by_class,
                    expr_types=resolved_table(program),
                    field_is_value_storage=(sa.field in value_storage_ref_fields),
                )
                if (
                    sa.field in smr_field_names
                    and not _source_is_self_reachable(sa.expr)
                    and (structural or sa.field not in value_storage_ref_fields)
                ):
                    # The positive branch (Phase 9 of 11, step 4): the SHARED MUTABLE
                    # REFERENCE binds a referent SELF does not reach (E3032), and no
                    # escaping reference lands in value storage (E3034).
                    _vouch_smr_binding(program, sa)


from .lifetime_analysis import guarantor_key  # noqa: E402


def _vouch_smr_binding(program, write) -> None:
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(write)
        or not ledger.entry_of(write).owes("SMR_REFERENT_NOT_SELF")
    ):
        return
    from compiler.analyze.acceptance.obligations import SMR_REFERENT_NOT_SELF
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, write, SMR_REFERENT_NOT_SELF, "reference_fields")


def _structural_validate(
    class_decl: "ClassDecl",
    field_name: str,
    source_expr,
    method_name: str,
    is_init: bool,
    init_params: set[str],
    owning_fields: set[str],
    ref_returning_methods: set[str] | None = None,
    context: str = "field",
    ref_returning_by_class: dict | None = None,
    expr_types: dict | None = None,
    method_handle_guarantors: dict | None = None,
    method_ref_methods: set | None = None,
    field_is_value_storage: bool = False,
    warn: bool = True,
) -> bool:
    """Bug #29 (+ Bug #33): verify the source of an `=@` assignment to a
    REFERENCE field, the source of an `=@` assignment to a HANDLE-mode
    local, or the expression of a `RETURN` in a REFERENCE-returning
    method satisfies one of the structural conditions. True where a condition
    accepted it; False where none did (W10086 — the hard refusal, E3040, is the
    verify phase's).

    Conditions accepted:
      - Condition 1a: source is bare SELF.
      - Condition 1b: source is `._owning_field` — FieldAccess on SelfRef
        where the field is a non-REFERENCE owning field on this class.
      - Condition 1c: source is `._reference_field` — accepted (REFERENCE
        chains are reachable per the spec; conservative MVP).
      - Condition 2: in INIT, source is a VarRef naming an INIT parameter.
      - Condition 3 (Bug #33): source is a method call whose method is
        declared `RETURNS REFERENCE T` (the method's body has its own
        structural-source proof; the call-site receiver becomes the
        local handle's lifetime guarantor).

    Anything else is rejected. Chained access (`.a.b.c`), cross-method
    REFERENCE chains, and the full lifetime-bound check on Condition 3
    bindings (Extension C — "handle must not outlive its guarantor") are
    deferred to V2.
    """
    # NoneLit is always a structurally safe REFERENCE return — `NONE` is
    # a literal absence with no underlying handle, so there's nothing to
    # dangle past method exit. Permitted at every call site (RETURN,
    # local binding, field assign); type-compatibility (Optional vs not)
    # is enforced separately by the type checker, not here.
    if isinstance(source_expr, NoneLit):
        return True

    # `IDENTITY(…)` is a STATIC (serde design §4.2 A13): one read-only instance per
    # value, built once and alive for the whole program. A reference into it — the
    # value itself, or a field / element path inside it — outlives every holder and
    # every method exit, so it is structurally safe in every context.
    _root = source_expr
    while isinstance(_root, (FieldAccess, IndexExpr)):
        _root = _root.obj
    if isinstance(_root, IdentityExpr):
        return True

    # Bug #60: IndexExpr unwrap. An indexed access `obj[i]` is reachable
    # iff its `obj` is reachable — the element lives inside the storage
    # owned (or REFERENCE-anchored) by `obj`'s root. Recurse on `obj`,
    # threading every contextual flag through unchanged so the RETURN-
    # context tightening (L-10.1), INIT-param paths, and method-handle-
    # guarantor checks all apply to the underlying receiver exactly as
    # they would for a non-indexed source. The mutation-lock rule
    # (Bug #26) already prevents the one risk indexed access introduces
    # (vector reallocation invalidating element references) — while a
    # REFERENCE handle is held into a collection, the collection is
    # locked against mutation.
    if isinstance(source_expr, IndexExpr):
        return _structural_validate(
            class_decl,
            field_name,
            source_expr.obj,
            method_name,
            is_init=is_init,
            init_params=init_params,
            owning_fields=owning_fields,
            ref_returning_methods=ref_returning_methods,
            context=context,
            ref_returning_by_class=ref_returning_by_class,
            expr_types=expr_types,
            method_handle_guarantors=method_handle_guarantors,
            method_ref_methods=method_ref_methods,
            warn=warn,
        )

    # Condition 1a: source is bare SELF.
    if isinstance(source_expr, SelfRef):
        return True

    # Condition 1b/1c: source is `._<field>` — accept owning and REFERENCE
    # self-fields (REFERENCE chains are reachable).
    # Condition 1d (chained): source is `._<field>._<field>...` — walk the
    # chain back to SelfRef. Each link is trusted as ownership-reachable
    # (MVP simplification: doesn't verify each intermediate field's class
    # registry, just that the chain bottoms out at SELF). Spec L1031-1036
    # describes Condition 1 as "ownership-reachable from SELF" — this
    # covers the kernel splice patterns like `.head.next` end-to-end.
    if isinstance(source_expr, FieldAccess):
        cur: object = source_expr  # descends to an arbitrary node
        while isinstance(cur, FieldAccess):
            cur = cur.obj
        if isinstance(cur, SelfRef):
            return True
        # Chain bottoms out at a local/param VarRef — V1 splice-pattern
        # relaxation extends Condition 1e to chained reads (e.g. the
        # iterator INIT pattern `.cursor_ref =@ source_head_node.next`).
        # Mutation-lock semantics keep the chain alive while the
        # REFERENCE field holds it.
        # L-10.1 (Phase 5): tightened when context == "return". A
        # local-rooted chain can't safely escape — the local dies at
        # RETURN. INIT_PARAM-rooted is allowed (param outlives call).
        if isinstance(cur, VarRef):
            if context == "return":
                if is_init and cur.name in init_params:
                    return True
                # Otherwise local-rooted: fall through to reject.
            else:
                return True

    # Condition 2: in INIT, source is a parameter.
    if is_init and isinstance(source_expr, VarRef) and source_expr.name in init_params:
        return True

    # Condition 1e (V1 splice-pattern relaxation): source is a bare VarRef
    # (class-typed local or parameter) in any method body. The kernel
    # collection splice patterns (LinkedList prepend / append / popFirst /
    # popLast / etc.) require setting REFERENCE fields to point at locals
    # that are about to be `:=`-moved into SELF's owning chain in the same
    # method. C++-safe — std::move on unique_ptr doesn't relocate the
    # pointee — but the strict spec wording (Conditions 1 + 2) doesn't
    # cover it.
    # L-10.1 (Phase 5): tightened when context == "return". A bare
    # VarRef RETURN expression must be a HANDLE-mode local whose
    # recorded lifetime guarantor is SELF or INIT_PARAM — otherwise
    # the handle dangles past the method exit. Outside RETURN, the
    # original splice-pattern relaxation stands.
    if isinstance(source_expr, VarRef):
        if context == "return":
            if method_handle_guarantors is not None and is_return_safe_handle(
                source_expr,
                method_handle_guarantors,
                init_params,
                is_init,
                method_ref_methods or set(),
            ):
                return True
            # No guarantor info, or LOCAL/UNKNOWN — fall through to reject.
        else:
            return True

    # Condition 3 (Bug #33): source is a method call whose target method is
    # declared `RETURNS REFERENCE T`. The lifetime guarantor is the method's
    # receiver, which is in scope at the binding site by syntactic
    # construction. Full lifetime-bound enforcement (rejecting
    # outer-scope captures of the bound handle) is deferred — see L-10.1.
    #
    # L-10.2 (analyzer-pass Phase 3): when receiver-class info is
    # available (via `expr_types` + `ref_returning_by_class`), prefer
    # the (class, method) lookup so a same-named non-REFERENCE method
    # on a different class no longer slips through Condition 3. Falls
    # back to the flat name-set lookup when class info is missing.
    # L-10.1 (Phase 5): when context == "return", also check the
    # call's receiver lifetime — a Condition-3 call on a local
    # receiver dangles past the method exit.
    # Condition 3, FOREIGN form (gh #504): `FOREIGN::ev_arr_at[T](…)` is a call to a
    # bind declared `RETURNS REFERENCE T`, a borrow of a cell its argument owns, and
    # it has the standing a `RETURNS REFERENCE` method call has. The registry holds
    # such binds under their `FOREIGN::` spelling, which no method name can collide
    # with (`_collect_reference_returning_methods`). Not in RETURN, where a free call
    # has no receiver to guarantee it; that case keeps its old answer.
    if (
        isinstance(source_expr, MethodCallExpr)
        and isinstance(source_expr.obj, VarRef)
        and source_expr.obj.name == "FOREIGN"
        and context != "return"
        and ref_returning_methods is not None
        and f"FOREIGN::{source_expr.method}" in ref_returning_methods
    ):
        return True

    if isinstance(source_expr, MethodCallExpr):
        is_ref_returning = (
            ref_returning_by_class is not None
            and expr_types is not None
            and is_ref_returning_call(source_expr, expr_types, ref_returning_by_class)
        ) or (ref_returning_methods is not None and source_expr.method in ref_returning_methods)
        if is_ref_returning:
            if context == "return":
                # Require the receiver to be SELF-rooted (or, in INIT,
                # a parameter). A local-receiver Condition-3 call can't
                # safely return — the local dies at RETURN.
                if method_handle_guarantors is not None and is_return_safe_handle(
                    source_expr,
                    method_handle_guarantors,
                    init_params,
                    is_init,
                    method_ref_methods or set(),
                ):
                    return True
                # Fall through to reject.
            else:
                return True

    # Otherwise: structural conditions not satisfied.
    src_file = getattr(class_decl, "source_file", "") or ""
    line = 0
    # DEAD-CANDIDATE 2026-10-10 — dropped `src_line`, which no node has (step 16).
    for attr in ("line",):
        ln = getattr(source_expr, attr, 0)
        if ln:
            line = ln
            break
    # ARC E3034: a reference into VALUE storage (T[] / {T} / {K:V} / char[])
    # whose source isn't structurally proven scope-safe is an *escaping*
    # value-storage reference. Unlike a heap-object reference, it has no
    # control block — there is no `_ev_weak::lock()` runtime net and it cannot
    # be reference-counted — so it is a HARD error, not the advisory W10086.
    # (A structurally-valid one — Condition 1/2, e.g. every kernel iterator
    # /view, mutation-locked at INIT — returns above and never reaches here.)
    if field_is_value_storage and context == "field":
        _fire(
            3034,
            src_file,
            line,
            at=source_expr,
            msg=f"class '{getattr(class_decl, 'name', '?')}': reference field "
            f"`.{field_name}` into value storage escapes its source — a "
            f"value buffer has no per-element object to reference-count, so "
            f"the reference cannot be made safe; store an owned value or "
            f"confine the reference to a scope the source provably outlives",
        )
    # Under the Path-1A model, a non-structural HEAP-object reference is still
    # caught at runtime by `_ev_weak::lock()` (an expired referent surfaces as
    # EMPTY rather than a bad deref), so it stays advisory: W10086.
    if ces._ces and warn:
        # SPANS PROTOCOL: `at=source_expr` — the advisory is about the SOURCE of
        # the `=@` bind, which is the expression `line` is already derived from
        # a few lines above. Without it the warning rendered as a bare point:
        # no caret, no range, and nothing pointing at which source failed the
        # structural conditions. `col` was hardcoded 0 for the same reason.
        ces._ces.report_warning(
            10086, src_file, line, getattr(source_expr, "col", 0) or 0, at=source_expr
        )
    return False


def _collect_reference_returning_methods_positions(
    program: "Program", dep_programs: list | None = None
) -> dict[str, list[bool]]:
    """Bug #33 multi-return extension — per-method per-position REFERENCE
    flags. Index 0 is the primary return slot; extras follow `extra_returns`
    order. Method appears in the dict iff at least one position is
    REFERENCE. Seeded with kernel intrinsics (Dictionary's
    `lookupReference`) and extended with user methods plus deps."""
    out: dict[str, list[bool]] = {"lookupReference": [True, False]}
    for c in program.classes:
        for m in c.methods:
            primary = getattr(m, "returns_is_reference", False)
            extras = [getattr(p, "is_reference", False) for p in m.extra_returns]
            if primary or any(extras):
                out[m.name] = [primary] + extras
    if dep_programs:
        for dp in dep_programs:
            for c in getattr(dp, "classes", []):
                for m in c.methods:
                    primary = getattr(m, "returns_is_reference", False)
                    extras = [getattr(p, "is_reference", False) for p in m.extra_returns]
                    if primary or any(extras):
                        out[m.name] = [primary] + extras
    return out


def _collect_reference_returning_methods(
    program: "Program", dep_programs: list | None = None
) -> set[str]:
    """Bug #33: collect the names of every method declared `RETURNS
    REFERENCE T` in this program plus its dependencies. Returned as a
    flat name-set for the MVP — receiver-class-aware dispatch is deferred
    until method-overload resolution lands. False-positive risk: a same-
    named method without `RETURNS REFERENCE` on a *different* class would
    also pass through Condition 3 — acceptable for MVP since the emitter
    still requires the method's signature to match (mismatch surfaces at
    the C++ stage)."""
    names: set[str] = set()
    for c in program.classes:
        for m in c.methods:
            if getattr(m, "returns_is_reference", False):
                names.add(m.name)
    # gh #504: a FOREIGN bind declared `RETURNS (MUTABLE) REFERENCE T`, keyed as the
    # call site spells it. A template instance's binds are on `program.foreigns`
    # too: the instantiation round copies its home module's binds in
    # (`templates.flip`, `extra_foreigns`).
    for fd in getattr(program, "foreigns", None) or []:
        if getattr(fd, "returns_is_reference", False) or getattr(
            fd, "returns_is_mutable_reference", False
        ):
            names.add(f"FOREIGN::{fd.name}")
    if dep_programs:
        for dp in dep_programs:
            for c in getattr(dp, "classes", []):
                for m in c.methods:
                    if getattr(m, "returns_is_reference", False):
                        names.add(m.name)
    return names


def _check_mirror_loosening(program: "Program", index=None) -> None:
    """E6067 — the borrow-propagating ("mirror") loosening rule. A
    `MUTABLE REFERENCE` local bound `=@` from an RHS whose stamped result is a
    plain `REFERENCE` is the forbidden ref→mutable direction: the mirror was
    reached through an immutable (REFERENCE) receiver, so its result is
    read-only and may not widen back to mutable.

    `expr_typing._stamp_mirror_kind` has already narrowed a const-receiver
    mirror result to `REFERENCE`; this is the analyzer comparing the `=@` LHS
    kind against it (the missing piece per the Phase-0 findings — without it the
    loosening reaches clang as a hard error, E9028). VarDecl `=@` binds only
    (the `mirrorRefNeg` shape); a bare AssignStmt rebind would need the local's
    declared type, deferred until a consumer needs it."""
    expr_types = resolved_table(program, index)
    if not expr_types:
        return
    # Every executable body — operators and CLEANUP were never checked
    # (Phase 7 of 11, step 11).
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    for c, members in group_by_node(executable_bodies(index), key=lambda b: b[1]):
        src = getattr(c, "source_file", "") or getattr(program, "source_file", "") or ""
        bodies = [body for _owner, _cls, body in members]
        field_types = {f.name: getattr(f, "type", None) for f in (getattr(c, "fields", None) or [])}
        for body in bodies:
            for stmt in _iter_method_stmts_in_order(body or []):
                # `.f =@ x` — a MUTABLE REFERENCE FIELD bound from a read-only
                # borrow is the same loosening. It reached clang as "no viable
                # overloaded '='" once `INIT(REFERENCE WorkerPoolCore core)` fed
                # `.core =@ core` (param-modes Phase 1, WorkerBody).
                if (
                    type(stmt).__name__ == "SelfAssignStmt"
                    and getattr(stmt, "op", "") == "=@"
                    and not getattr(stmt, "chain", None)
                ):
                    ft = field_types.get(getattr(stmt, "field", ""))
                    et = resolved_of(expr_types, getattr(stmt, "expr", None))
                    if (
                        getattr(ft, "is_mutable_reference", False)
                        and et is not None
                        and is_reference(et)
                        and not is_mutable_reference(et)
                    ):
                        _fire(
                            6067,
                            src,
                            getattr(stmt, "line", 0) or 0,
                            f"`.{stmt.field}` binds MUTABLE REFERENCE from a read-only borrow",
                            at=stmt,
                        )
                    continue
                if not (
                    isinstance(stmt, VarDecl)
                    and getattr(stmt, "op", "") == "=@"
                    and stmt.init is not None
                ):
                    continue
                if not getattr(getattr(stmt, "type", None), "is_mutable_reference", False):
                    continue
                # `frozen[0]` of a `REFERENCE Widget[] frozen` is read-only too:
                # the element is reached through the array's read-only borrow.
                if is_read_only_borrow(expr_types, stmt.init):
                    _fire(
                        6067,
                        src,
                        getattr(stmt, "line", 0) or 0,
                        f"`{stmt.name}` binds MUTABLE REFERENCE from an immutable receiver",
                        at=stmt,
                    )


def _validate_local_handles(
    program: "Program",
    ref_returning_methods: set[str] | None = None,
    ref_returning_by_class: dict | None = None,
    index=None,
) -> None:
    """Bug #30 — local-handle (=@) validation.

    Two checks per method body:

    1. **Structural validation of `=@` init**: every `T x =@ source` site
       must satisfy structural_validate (Condition 1: SELF-rooted ownership
       chain; Condition 2: in INIT, source is an INIT parameter).
    2. **Mode-flip rejection (V1 limitation)**: a local declared with `:=`
       (OWNING) cannot later be reassigned with `=@`, and a local declared
       with `=@` (HANDLE) cannot later be reassigned with `=` or `:=`.
       Each local has ONE mode for its lifetime; mode flips are deferred
       to a future enhancement (would need EvLocalHandle helper or
       two-variable lift in the emitter).
    3. **Mirror loosening (E6067)**: a `MUTABLE REFERENCE` `=@` bound from a
       mirror result narrowed to `REFERENCE` by an immutable receiver.
    """
    _check_mirror_loosening(program, index)
    # Every executable body: a `=@` local in a CONVERSIONS operator or in CLEANUP
    # dangles exactly as one in a METHOD does, and neither was checked (Phase 7
    # of 11, step 11). `member_name` keeps the "INIT" label the INIT-parameter
    # condition keys on, for every INIT overload.
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    for c, members in group_by_node(executable_bodies(index), key=lambda b: b[1]):
        owning_field_names = {
            f.name
            for f in c.fields
            if not getattr(f, "is_reference", False)
            and not getattr(f, "is_mutable_reference", False)
            and not getattr(f, "foreign_cpp_type", None)
        }
        method_contexts = [
            (member_name(c, owner), body, {p.name for p in owner_params(owner)})
            for owner, _cls, body in members
        ]

        for mname, mbody, mparams in method_contexts:
            is_init = mname == "INIT"
            # local_modes: var name → "HANDLE" or "OWNING" (set by VarDecl).
            local_modes: dict[str, str] = {}
            # Bug #178: locals declared `MUTABLE REFERENCE <primitive> x =@ …`.
            # For these, a later `x = value` is a write-THROUGH the reference
            # (the whole point of a mutable reference — emits `*x = value`),
            # not a handle→owning rebind, so it must not be rejected below.
            # Scoped to a primitive referent (the scalar case the emitter
            # lowers to `*x = value`); class/value referents are mutated via
            # method calls, not `=`, so they keep the existing rejection.
            mutable_ref_locals: set[str] = set()
            # L-8: locals that have already undergone an owning→handle
            # mode flip; V1 caps each local at one flip.
            flipped_once: set[str] = set()
            # Walk the method body in source order so mode-flip detection
            # respects declaration order. (MVP: ignore branching subtleties.)
            for stmt in _iter_method_stmts_in_order(mbody):
                if isinstance(stmt, VarDecl) and stmt.init is not None:
                    if stmt.op == "=@":
                        # `REFERENCE T x = NONE` shorthand: NoneLit init is a
                        # nullptr handle — no structural source required.
                        # Subsequent `x =@ <source>` rebinds still validate
                        # structurally via the AssignStmt branch below.
                        if not isinstance(stmt.init, NoneLit):
                            _structural_validate(
                                c,
                                stmt.name,
                                stmt.init,
                                mname,
                                is_init=is_init,
                                init_params=mparams if is_init else set(),
                                owning_fields=owning_field_names,
                                ref_returning_methods=ref_returning_methods,
                                ref_returning_by_class=ref_returning_by_class,
                                expr_types=resolved_table(program),
                                context="local",
                            )
                        local_modes[stmt.name] = "HANDLE"
                        if getattr(stmt.type, "is_mutable_reference", False) and is_primitive(
                            getattr(stmt.type, "name", "")
                        ):
                            mutable_ref_locals.add(stmt.name)
                    elif stmt.op == ":=":
                        local_modes[stmt.name] = "OWNING"
                    # op == "=" — primitive/string/STATUS assignment; no mode tracked.
                elif isinstance(stmt, AssignStmt):
                    # Chained-LHS form (e.g. `newNode.prev_ref =@ .head`)
                    # writes through a field of the local — it is not a
                    # rebind of the local itself, so skip mode-flip and
                    # local-source structural checks here. The chain target
                    # (a REFERENCE field on the local's owned object) is
                    # validated elsewhere; V1 trusts the splice pattern.
                    if getattr(stmt, "chain", None):
                        continue
                    prev_mode = local_modes.get(stmt.name)
                    if stmt.op == "=@":
                        # L-8: OWNING → HANDLE flips are now supported via the
                        # emitter's two-variable lift (the original unique_ptr
                        # stays in scope and drops at end-of-method; subsequent
                        # reads redirect to a freshly-declared `<name>__h`
                        # raw pointer). Track the flip count so we can reject
                        # multiple flips on the same local — V1 supports a
                        # single OWNING → HANDLE transition per local.
                        if prev_mode == "HANDLE" and stmt.name in flipped_once:
                            _fire(
                                3039,
                                getattr(c, "source_file", "") or "",
                                getattr(stmt, "line", 0) or 0,
                                f"local '{stmt.name}' already mode-flipped once "
                                f"(V1 allows one owning→handle flip per local)",
                                detail=(
                                    f"'{stmt.name}' already flipped owning→handle "
                                    f"once; use a fresh local for the second "
                                    f"handle binding"
                                ),
                                at=stmt,
                            )
                        # Validate the source (same structural check).
                        _structural_validate(
                            c,
                            stmt.name,
                            stmt.expr,
                            mname,
                            is_init=is_init,
                            init_params=mparams if is_init else set(),
                            owning_fields=owning_field_names,
                            ref_returning_methods=ref_returning_methods,
                            ref_returning_by_class=ref_returning_by_class,
                            expr_types=resolved_table(program),
                            context="local",
                        )
                        if prev_mode == "OWNING":
                            flipped_once.add(stmt.name)
                        local_modes[stmt.name] = "HANDLE"
                    elif stmt.op in ("=", ":="):
                        # Bug #178: write-through a MUTABLE REFERENCE local
                        # (`m = value` → `*m = value`) is the defining use of
                        # a mutable reference, not a rebind. Permit it.
                        if stmt.op == "=" and stmt.name in mutable_ref_locals:
                            continue
                        if prev_mode == "HANDLE":
                            # HANDLE → OWNING is not yet supported by the
                            # emitter's lift (rarer pattern; would need a
                            # unique_ptr re-declaration with a different
                            # rename suffix). Defer with a clear message.
                            _fire(
                                3039,
                                getattr(c, "source_file", "") or "",
                                getattr(stmt, "line", 0) or 0,
                                f"local '{stmt.name}' is a handle (`=@`); "
                                f"handle→owning flip not supported",
                                detail=(
                                    f"'{stmt.name}' was bound with `=@`; "
                                    f"cannot rebind with `{stmt.op}` "
                                    f"(handle→owning); use a fresh local"
                                ),
                                at=stmt,
                            )


def _returns_a_status(program, expr) -> bool:
    from compiler.analyze.acceptance.proof import is_proven, proven_type
    from compiler.common.resolved_type import TypeKind

    t = proven_type(program, expr)
    return is_proven(t) and t.kind is TypeKind.STATUS


def _vouch_return_outlives(program, method, stmt) -> None:
    """REFERENCE_RETURN_OUTLIVES (Phase 9 of 11, step 4): the returned REFERENCE is
    structurally anchored past the call, and elision names one source — at most
    one REFERENCE parameter (E6049)."""
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(stmt)
        or not ledger.entry_of(stmt).owes("REFERENCE_RETURN_OUTLIVES")
    ):
        return
    if sum(1 for p in method.params if p.is_reference or p.is_mutable_reference) >= 2:
        return
    from compiler.analyze.acceptance.obligations import REFERENCE_RETURN_OUTLIVES
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, stmt, REFERENCE_RETURN_OUTLIVES, "reference_returns")


def _validate_reference_returns(
    program: "Program",
    ref_returning_methods: set[str] | None = None,
    ref_returning_by_class: dict | None = None,
) -> None:
    """Bug #33 Extension A — every `RETURN` in a method declared `RETURNS
    REFERENCE T` must yield a referent satisfying the structural
    conditions. Reuses the same `_structural_validate` machinery as
    `=@` sites.

    Multi-return extension: a method declared with at least one REFERENCE
    position in its parenthesized RETURNS — the primary slot
    (`returns_is_reference=True`) or any extra-return Param flagged
    `is_reference=True` — must satisfy the structural condition for
    each REFERENCE position at every `MultiReturnStmt` (`RETURN (a, b, …)`)
    site. Non-REFERENCE positions are not checked.
    """
    for c in program.classes:
        owning_field_names = {
            f.name
            for f in c.fields
            if not getattr(f, "is_reference", False)
            and not getattr(f, "is_mutable_reference", False)
            and not getattr(f, "foreign_cpp_type", None)
        }
        # L-10.1 (Phase 5): per-method handle-guarantor map +
        # REFERENCE-returning method names for receiver-class checks.
        guarantors_by_method = getattr(program, "handle_guarantors", {}) or {}
        # Every member that can return a REFERENCE — an OPERATOR `[]` returns the
        # cell it reads, and was never walked (Phase 9 of 11, step 4).
        for m in [*c.methods, *(getattr(c, "operators", None) or [])]:
            if not hasattr(m, "extra_returns"):
                continue
            # A MUTABLE REFERENCE return is a REFERENCE return too; it was never judged,
            # so it is judged for the proof without a new advisory (Brian's call).
            mutable_only = getattr(m, "returns_is_mutable_reference", False) and not getattr(
                m, "returns_is_reference", False
            )
            primary_is_ref = getattr(m, "returns_is_reference", False) or mutable_only
            extra_ref_flags = [getattr(p, "is_reference", False) for p in m.extra_returns]
            has_any_ref = primary_is_ref or any(extra_ref_flags)
            if not has_any_ref:
                continue
            # Keyed by the DECLARATION, not `(class, name)` — an overloaded
            # ref-returning method used to receive whichever overload
            # happened to be written last. Same object this loop walks.
            method_guarantors = guarantors_by_method.get(guarantor_key(c.name, m), {})
            method_ref_methods = {
                mm.name for mm in c.methods if getattr(mm, "returns_is_reference", False)
            }
            for stmt in _iter_method_stmts_in_order(m.body):
                if isinstance(stmt, ReturnStmt) and stmt.expr is not None:
                    # Single-value RETURN expr in a REFERENCE-returning
                    # single-value method.
                    if _returns_a_status(program, stmt.expr):
                        # A pipe method's failure: no REFERENCE leaves the call.
                        _vouch_return_outlives(program, m, stmt)
                    elif primary_is_ref:
                        # A pipe method's success value is its primary slot too:
                        # `not extra_ref_flags` read a `[False]` STATUS slot as
                        # "multi-return" and skipped every one. Judged for the
                        # proof only: W10086 was never shown for these, and adding
                        # an advisory to every such kernel return is Brian's call.
                        if _structural_validate(
                            c,
                            m.name,
                            stmt.expr,
                            m.name,
                            warn=not extra_ref_flags and not mutable_only,
                            is_init=False,
                            init_params=set(),
                            owning_fields=owning_field_names,
                            ref_returning_methods=ref_returning_methods,
                            ref_returning_by_class=ref_returning_by_class,
                            expr_types=resolved_table(program),
                            method_handle_guarantors=method_guarantors,
                            method_ref_methods=method_ref_methods,
                            context="return",
                        ):
                            _vouch_return_outlives(program, m, stmt)
                elif isinstance(stmt, MultiReturnStmt):
                    # Per-position validation against the declared flags.
                    flags = [primary_is_ref] + extra_ref_flags
                    for _idx, (expr, is_ref) in enumerate(zip(stmt.exprs, flags)):
                        if not is_ref:
                            continue
                        _structural_validate(
                            c,
                            m.name,
                            expr,
                            m.name,
                            is_init=False,
                            init_params=set(),
                            owning_fields=owning_field_names,
                            ref_returning_methods=ref_returning_methods,
                            ref_returning_by_class=ref_returning_by_class,
                            expr_types=resolved_table(program),
                            method_handle_guarantors=method_guarantors,
                            method_ref_methods=method_ref_methods,
                            context="return",
                        )
