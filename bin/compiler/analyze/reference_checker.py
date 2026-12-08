# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/reference_checker.py — V2.0 reference-validity rules
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.reference_checker
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Load-bearing analyzer pass for `language_version: "2.0"`. Implements
#   the three core reference-validity rules: lifetime non-escape, shared
#   XOR mutable, and no mutation through other paths while referenced.
#   Plus lifetime-elision rejection in method signatures. Gated to
#   2.0 — under 1.x the older `lifetime_analysis` + Bug #26 mutation-
#   lock infrastructure handles the looser model.
#
# ── The provable fragment (IR transition step 36 — the noalias bound) ─────────
#   This (symbolic-key, intraprocedural) prover is what licenses the compiler to
#   ever emit `noalias`/`restrict` (Step 3+). For that licence to be honest the
#   prover must be SOUND, which means a small set of aliasing patterns it cannot
#   verify is held OUTSIDE a "provable fragment" — by a mix of hard diagnostics
#   here and protections already shipped elsewhere. The five constructs and their
#   disposition (the constitution-level call, 2026-06-11):
#     C1  `=@` reference-to-reference chains  — RESTRICTED here, E6054 (a `=@`
#           source may not itself be a REFERENCE local/param; bind to the place).
#     C3  call-argument aliasing (same place to two MUTABLE REFERENCE params)
#           — RESTRICTED here, E6055. The receiver's type is resolved via
#           program.expr_types to pick the right overload; cross-module callees
#           (not in program.classes) are skipped, a documented residual.
#     C2  reference-field / interprocedural escape — BOUNDED by ARC (E3032–E3034,
#           acyclicity): escaping refs become refcounted `_ev_shared` handles, so
#           lifetime is closed. The residual *aliasing* (two strong handles, one
#           referent) is deferred to Step 3, where noalias actually pays rent.
#     C4  dynamic-index `coll[i]`/`coll[j]` — BOUNDED by iterator/collection
#           locking (analyzer.py `_check_locked`); the bare-index residual is
#           deferred to Step 3.
#     C5  lambda capture — CLOSED by the lambda spec's non-escaping rule (no
#           diagnostic needed); the prover gains LambdaExpr walking when lambdas
#           land. Full constitution write-up follows once C3 closes the fragment.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Public entry: `check_references(program)`. No-op for 1.x; for 2.0 it
#   walks every class, INIT, and method body, applying the rule layers.
#
#   Rule 1 (Phase 3b) — references don't outlive referent. Per-method
#   walk tracks each binding's declaration depth; a `=@` rebind fires
#   E6046 when the new source is at a strictly-narrower depth than the
#   reference target. The RETURN-escape half of Rule 1 stays in
#   `lifetime_analysis.py`.
#
#   Rule 2 (Phase 3c) — shared XOR mutable. For any source, either zero
#   or more `REFERENCE T` may coexist OR exactly one
#   `MUTABLE REFERENCE T` may exist — never both. Fires E6047 on
#   violation. Source identity is tracked by symbolic key (VarRef name,
#   SELF, SELF-rooted or VarRef-rooted field path); method-call /
#   indexed-access sources are out of scope for the MVP.
#
#   Rule 3 (Phase 3d) — no mutation through other paths while referenced.
#   Folds into the Rule 2 walk so it reads the live `ref_state`. Fires
#   E6048 when a source with live references is reassigned via `=`/`:=`
#   or hit with a known structural-mutation method (`append`, `remove`,
#   `clear`, ...).
#
#   Phase 3f — lifetime-elision rejection. Fires E6049 when a method
#   returns a reference but has two or more reference-shaped parameters
#   — elision can't disambiguate. V1 has no explicit lifetime
#   annotations; the dev restructures. Phase 3e (flow-sensitive pipe-
#   slot narrowing) is deferred.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   `_REF_IMMUT` (`"ref"`) / `_REF_MUT` (`"mut"`) — reference-kind markers.
#   `_MUTATING_METHODS` — frozenset of known structural-mutation method
#                         names. Method-name-only matching is conservative
#                         on purpose; per-class lookups would be Phase X.
#   Per-binding scope-depth dict for Rule 1; per-source `ref_state` dict
#   for Rules 2 + 3.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   check_references(program)                  — public entry; 1.x no-op
#   _all_inits(c)                              — primary + extra INITs
#
#   ─ Rule 1 — references don't outlive referent
#     _check_rule_1_method(body, init_params, source_file)
#     _walk_scope(stmts, binding_depths, depth, source_file)
#     _walk_stmt(stmt, binding_depths, depth, source_file, declared_here)
#     _check_rebind_scope(source, target_depth, binding_depths, …)
#
#   ─ Rule 2 / 3 — shared XOR mutable + no mutation while referenced
#     _check_rule_2_method(body, init_params, source_file)
#     _walk_rule2(stmts, bindings, ref_state, depth, source_file)
#     _step_rule2(stmt, bindings, ref_state, depth, source_file, …)
#     _walk_with_snapshot(stmts, bindings, ref_state, depth, …)
#     _check_xor_and_register(name, new_kind, src_key, …)
#     _fire_e6047(source_file, line, src_key, others, new_kind)
#     _ref_kind_of(typeref)                    — None / "ref" / "mut"
#     _source_key(expr)                        — symbolic key for a source
#     _check_rule_3(stmt, ref_state, source_file)
#     _fire_e6048(source_file, line, src_key, holders, mutation)
#
#   ─ Phase 3f — lifetime elision in method signatures
#     _check_lifetime_elision(c, method, source_file)
#     _check_lifetime_elision_sig(sig, source_file)
# ─────────────────────────────────────────────────────────────────────────────
"""Reference checker — load-bearing analyzer pass for `language_version: "2.0"`.

Implements the three core rules from CONSTITUTION §Reference Checker
(2026-05-13):

  1. **References do not outlive their referent.** Every reference has a
     lifetime that starts at its `=@` site and ends at the last use of
     the reference in its scope. The referent must outlive the reference.

  2. **Shared XOR mutable.** At any point in time, for any given source,
     either (a) zero or more `REFERENCE T` immutable references exist,
     OR (b) exactly one `MUTABLE REFERENCE T` reference exists. Never
     both.

  3. **No mutation through other paths while referenced.** While any
     reference of a source is alive, the source itself cannot be moved,
     dropped, or mutated through any other path. For collection sources,
     this includes structural mutations (`append`, `remove`, `clear`,
     etc.).

Plus:
  - **Flow-sensitive pipe-slot narrowing** — for methods returning
    `(REFERENCE T t | STATUS s)`, `t` is reference-valid only in the
    `WHEN t IS VALID DO` branch. Outside, any read of `t` is a compile
    error. (Implementation in Phase 3e; depends on Phase 4 pipe-
    destructure LHS parsing.)
  - **Lifetime elision in method signatures** — covers single-reference-
    input and receiver-referencing-method cases. (Phase 3f.)

The pass is gated to `program.language_version == "2.0"`. Under 1.x the
existing infrastructure (`lifetime_analysis.py`, Bug #26 mutation lock)
handles the looser pre-reference-checker model.

Phase 3a — scaffolding (shipped).
Phase 3b — Rule 1 scope-mismatch on `=@` rebind. Catches the case where
  a reference declared at outer scope is rebound to a source declared in
  a narrower inner scope. Existing `lifetime_analysis.py` already
  handles the RETURN-escape half of Rule 1; this complements it with
  the rebind half. Fires E6046.
Phase 3c — Rule 2 shared XOR mutable. At any program point, for any
  source, EITHER zero or more REFERENCE handles may coexist OR exactly
  one MUTABLE REFERENCE may exist — never both. Fires E6047 when a new
  reference would violate the exclusion against any currently-live
  reference of the same source. Source identity is tracked by symbolic
  key — VarRef name, SELF, SELF-rooted field path, or VarRef-rooted
  field path; method-call and indexed-access sources are out of scope
  for the MVP and don't participate.
Phase 3d — Rule 3 no mutation through other paths while referenced.
  Folds into the same walk as Rule 2 so it can read the live ref_state.
  While any reference of a source is alive, the source cannot be (a)
  reassigned via `=` / `:=`, (b) called via a known structural-mutation
  method (`append`, `remove`, `clear`, etc.). Fires E6048.
Phase 3f — Lifetime elision in method signatures (this commit). Fires
  E6049 when a method returns a reference but has two or more REFERENCE
  / MUTABLE REFERENCE parameters — elision can't disambiguate which
  input the return's lifetime ties to. V1 has no explicit lifetime
  annotations; the dev restructures. (Phase 3e — flow-sensitive
  pipe-slot narrowing — is deferred and will land alongside Phase 4
  pipe-destructure LHS parser support.)

See `[[reference-checker-v2-plan]]` (memory) for the 11-phase roadmap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# DEAD-CANDIDATE 2026-10-08 — used only by the retired `_collect_method_calls`:
# from dataclasses import fields as dc_fields, is_dataclass

from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.type_reading import head_name
from compiler.analyze.control_flow_scope import (
    executable_bodies,
    index_for,
    owned,
    owner_params,
    statement_blocks,
)
from compiler.common import ces
from compiler.common.ces import file_of
from compiler.common import mutation as _mutation
from compiler.common.ast_nodes import (
    INTEGER_LITERALS,
    VarDecl,
    AssignStmt,
    VarRef,
    SelfRef,
    FieldAccess,
    IfStmt,
    MatchStmt,
    ForInStmt,
    ForStmt,
    WhileStmt,
    UntilStmt,
    DoWhileStmt,
    RepeatStmt,
    MultiAssignStmt,
    IndexedAssignStmt,
    MethodCallExpr,
    ExprStmt,
    TryStmt,
    IndexExpr,
    ReturnStmt,
    SelfAssignStmt,
)

# Every loop-statement node the borrow walk iterates to a fixpoint (B3).
_LOOP_STMTS = (WhileStmt, ForInStmt, ForStmt, UntilStmt, DoWhileStmt, RepeatStmt)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def check_references(program: "Program", index=None) -> None:
    """Run the reference checker over `program`. No-op under language
    version 1.x; runs the wired-in rules under 2.0.

    Phase 3a: skeleton only.
    Phase 3b: Rule 1 scope-mismatch on `=@` rebind.
    Phase 3c/3d/3e/3f: pending.
    """
    global _program
    _program = program
    source_file = getattr(program, "source_file", "")
    # B1: the flat name-set of REFERENCE-returning methods, so `_source_key`
    # can pin `<recv>->m()` sources. Populated by an earlier pass
    # (`_collect_ref_methods` in analyze/pipeline_definition.py); None under the pass-unit harness.
    ref_returning = getattr(program, "ref_returning_methods", None)
    # B2: the metadata-derived MODIFY name-set (program + deps + kernel
    # baseline), unioned with the `_MUTATING_METHODS` floor. Absent under the
    # pass-unit harness / `--single` (no Phase E) → the floor alone.
    metadata_modify = getattr(program, "modify_method_names", None)
    modify_names = (
        frozenset(metadata_modify) | _MUTATING_METHODS if metadata_modify else _MUTATING_METHODS
    )
    index = index_for(program, index, source_file)
    _check_call_arg_aliasing(program, source_file, index)  # C3 (fragment bound)
    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP. Operators were never checked, and every finding named the merged
    # program's file, empty on a multi-file module, rather than the class's
    # (Phase 7 of 11, step 11).
    for owner, c, body in executable_bodies(index):
        file = getattr(c, "source_file", "") or source_file
        ctx = _RefCtx(file, ref_returning, modify_names)
        params = owner_params(owner)
        global _rule1_scope
        _rule1_scope = (body, params)
        _check_rule_1_method(body, {p.name for p in params}, file)
        _rule1_scope = None
        _check_rule_2_method(body, params, ctx)
        if type(owner).__name__ == "MethodDecl":
            _check_lifetime_elision(c, owner, file)
            # The positive branch (Phase 9 of 11, step 4).
            _ledger = getattr(program, "verdict_ledger", None)
            if _ledger is not None and _ledger.has_entry(owner):
                from compiler.analyze.acceptance.obligations import LIFETIME_ELISION_CLEAR
                from compiler.analyze.acceptance.proof import vouch

                vouch(program, owner, LIFETIME_ELISION_CLEAR, "reference_checker")

    # Interface method signatures get the same elision check.
    for iface in program.interfaces:
        for sig in iface.methods:
            _check_lifetime_elision_sig(sig, source_file)


# DEAD-CANDIDATE 2026-10-08 — unreferenced since check_references reads executable_bodies (Phase 7 of 11, step 11). Remove after a clean full-suite run.
# def _all_inits(c) -> list:
#     """Return every INIT on class `c` — primary + `extra_inits`."""
#     out = []
#     if c.init is not None:
#         out.append(c.init)
#     out.extend(getattr(c, "extra_inits", []) or [])
#     return out


# ── Rule 1: references don't outlive referent ────────────────────────


def _check_rule_1_method(body, init_params: set[str], source_file: str) -> None:
    """Walk one method body; track per-binding scope depth; fire E6046
    on any `=@` rebind whose source has a strictly-narrower scope than
    the target reference.

    Parameters live at method scope (depth 0). Variables declared inside
    nested blocks (IF / WHILE / FOR / MATCH arms) live at increasing
    depths, popped on block exit.
    """
    binding_depths: dict[str, int] = {p: 0 for p in init_params}
    _walk_scope(body, binding_depths, depth=0, source_file=source_file)


def _walk_scope(stmts, binding_depths: dict[str, int], depth: int, source_file: str) -> None:
    """Walk a block at the given depth; pop bindings declared here on exit."""
    if not stmts:
        return
    # Track names declared at this depth so we can pop them on block exit.
    declared_here: list[str] = []
    for s in stmts:
        _walk_stmt(s, binding_depths, depth, source_file, declared_here)
    # Pop bindings declared in this scope.
    for name in declared_here:
        binding_depths.pop(name, None)


def _walk_stmt(
    stmt, binding_depths: dict[str, int], depth: int, source_file: str, declared_here: list[str]
) -> None:
    """Rule 1 step — record bindings, check `=@` rebinds against source scope."""
    # New binding via VarDecl.
    if isinstance(stmt, VarDecl):
        # Record binding depth BEFORE checking the rebind (the target
        # is declared at this depth; the source must be at this depth
        # or shallower).
        binding_depths[stmt.name] = depth
        declared_here.append(stmt.name)
        if getattr(stmt, "op", "=") == "=@":
            if _check_rebind_scope(
                stmt.init,
                target_depth=depth,
                binding_depths=binding_depths,
                source_file=source_file,
                line=getattr(stmt, "line", 0) or 0,
            ):
                _vouch_claim(stmt, "REBIND_SOURCE_OUTLIVES")
        return

    # Multi-assign declaration form — each new name binds at current depth.
    if isinstance(stmt, MultiAssignStmt):
        if not getattr(stmt, "first_is_existing", False):
            binding_depths[stmt.first_name] = depth
            declared_here.append(stmt.first_name)
            for nm in stmt.extra_names:
                binding_depths[nm] = depth
                declared_here.append(nm)
        if getattr(stmt, "op", ":=") == "=@":
            _check_rebind_scope(
                stmt.rhs,
                target_depth=depth,
                binding_depths=binding_depths,
                source_file=source_file,
                line=getattr(stmt, "line", 0) or 0,
            )
        return

    # Rebind via AssignStmt.
    if isinstance(stmt, AssignStmt) and getattr(stmt, "op", "=") == "=@":
        # Target is the LHS variable (only top-level rebinds; chained
        # FieldAccess writes go through other paths).
        if not getattr(stmt, "chain", None) and isinstance(stmt.name, str):
            target_name = stmt.name
            target_depth = binding_depths.get(target_name)
            if target_depth is not None:
                if _check_rebind_scope(
                    stmt.expr,
                    target_depth=target_depth,
                    binding_depths=binding_depths,
                    source_file=source_file,
                    line=getattr(stmt, "line", 0) or 0,
                ):
                    _vouch_claim(stmt, "REBIND_SOURCE_OUTLIVES")
            elif _check_rebind_scope(
                stmt.expr,
                target_depth=-1,
                binding_depths={},
                source_file=source_file,
                line=getattr(stmt, "line", 0) or 0,
            ) or _outlives_method(stmt.expr):
                # A target this walk does not track (a parameter or a return slot)
                # bound to a place rooted at SELF, which outlives the method. With
                # no depths given, nothing else is judged or reported.
                _vouch_claim(stmt, "REBIND_SOURCE_OUTLIVES")
        return

    # IfStmt — recurse into each branch at depth+1.
    if isinstance(stmt, IfStmt):
        ic = getattr(stmt, "if_clause", None)
        if ic is not None:
            _walk_pipe_body(ic.cond, ic.body, binding_depths, depth + 1, source_file)
        for ec in getattr(stmt, "elif_clauses", None) or []:
            _walk_pipe_body(ec.cond, ec.body, binding_depths, depth + 1, source_file)
        if getattr(stmt, "else_body", None):
            _walk_scope(stmt.else_body, binding_depths, depth + 1, source_file)
        return

    # MatchStmt — recurse into WHEN-clause bodies + the NONE arm at depth+1.
    # (Was buggy: read a non-existent `stmt.arms`, so MATCH arms were never
    # walked — the borrow prover silently skipped them. IR step 35 / §C1.)
    if isinstance(stmt, MatchStmt):
        for wc in getattr(stmt, "when_clauses", None) or []:
            body = getattr(wc, "body", None)
            if isinstance(body, list):
                _walk_scope(body, binding_depths, depth + 1, source_file)
        nb = getattr(stmt, "none_body", None)
        if isinstance(nb, list):
            _walk_scope(nb, binding_depths, depth + 1, source_file)
        return

    # WhileStmt / ForInStmt — body at depth+1. Loop variable for FOR
    # belongs to that inner scope.
    if isinstance(stmt, WhileStmt):
        body = getattr(stmt, "body", None)
        if isinstance(body, list):
            _walk_pipe_body(stmt.cond, body, binding_depths, depth + 1, source_file)
        return
    if isinstance(stmt, ForInStmt):
        # FOR-loop iteration variable lives at body depth.
        loop_var = getattr(stmt, "var", None)
        loop_declared: list[str] = []
        if isinstance(loop_var, str):
            binding_depths[loop_var] = depth + 1
            loop_declared.append(loop_var)
        body = getattr(stmt, "body", None)
        if isinstance(body, list):
            # Walk body; loop_var is in scope for its duration.
            _walk_scope(body, binding_depths, depth + 1, source_file)
        for n in loop_declared:
            binding_depths.pop(n, None)
        return

    # Fallback: recurse into generic block-bearing attributes for any
    # other statement type at depth+1. Includes the value-match NONE/DEFAULT
    # arms and (below) the CATCH / value-match WHEN clause bodies — previously
    # unwalked (IR step 35).
    # Every other block-bearing statement, its blocks derived from its fields.
    # The hand-listed fields this replaces missed WHEN IMPLEMENTS arms and named
    # `then_body`, `stmts` and `block`, which no node has (Phase 7 of 11, step 11).
    for block in statement_blocks(stmt):
        _walk_scope(block, binding_depths, depth + 1, source_file)


# The pipe calls whose condition encloses the statement being walked, innermost last.
_pipe_calls: list = []


def _walk_pipe_body(cond, body, binding_depths, depth, source_file) -> None:
    """Walk a clause's body with its condition's pipe call (if any) in reach of `$=`."""
    pushed = isinstance(cond, (MethodCallExpr, IndexExpr))  # `IF arr[i] THEN` is `at()`
    if pushed:
        _pipe_calls.append(cond)
    try:
        _walk_scope(body, binding_depths, depth, source_file)
    finally:
        if pushed:
            _pipe_calls.pop()


def _call_anchors_outlive(call, target_depth: int, binding_depths: dict) -> bool:
    """A REFERENCE a call returns is anchored, by elision, to its receiver or to a
    REFERENCE argument (E6049). True when every place it could be anchored to — the
    receiver (SELF for an implicit-self call) and each argument that is a place —
    is rooted at SELF or at a tracked binding no narrower than the target. A deeper
    or untracked root is not judged here (the verify phase's E3040 sees it)."""
    record = (getattr(_program, "call_resolutions", None) or {}).get(call.nid)
    params = list(getattr(record.decl if record is not None else None, "params", None) or [])
    args = list(call.args or [])
    if len(params) == len(args):
        # A plain parameter takes a value, which no returned REFERENCE can point
        # into: only a REFERENCE / MUTABLE REFERENCE / LOAD argument may anchor it.
        args = [
            a
            for a, p in zip(args, params)
            if p.is_reference or p.is_mutable_reference or getattr(p, "is_load", False)
        ]
    anchors = [a for a in args if isinstance(a, (VarRef, FieldAccess, IndexExpr, SelfRef))]
    receiver = call.obj
    if receiver is not None and not (isinstance(receiver, VarRef) and receiver.name == "FOREIGN"):
        anchors.append(receiver)
    for anchor in anchors:
        root: object = anchor
        while isinstance(root, (FieldAccess, IndexExpr)):
            root = root.obj
        if isinstance(root, SelfRef):
            continue
        if not isinstance(root, VarRef):
            return False
        depth = binding_depths.get(root.name)
        if depth is None or depth > target_depth:
            return False
    return True


_rule1_scope: "tuple | None" = None  # (body, params) of the body Rule 1 is walking


def _outlives_method(source) -> bool:
    """Does the place `source` names outlive the method — rooted at SELF, at a
    REFERENCE parameter, or at a local REFERENCE every `=@` binding of which is
    itself such a place (`cursor =@ .head` … `cursor =@ cursor.next`)? What a
    return slot may be bound to (Phase 9 of 11, step 4); E6048 owns whether the
    referent is kept alive while the reference is held."""
    if _rule1_scope is None:
        return False
    body, params = _rule1_scope
    from compiler.analyze.path_validity_proofs import _subtree

    nodes = list(_subtree(body or []))
    by_ref = {
        p.name
        for p in params
        if getattr(p, "is_reference", False)
        or getattr(p, "is_mutable_reference", False)
        or getattr(getattr(p, "type", None), "is_reference", False)
        or getattr(getattr(p, "type", None), "is_mutable_reference", False)
    }

    def root_of(expr):
        root = expr.obj if isinstance(expr, IndexExpr) else expr
        while isinstance(root, (FieldAccess, IndexExpr)):
            root = root.obj
        return root

    def anchored(expr, seen) -> bool:
        root = root_of(expr)
        if isinstance(root, SelfRef):
            return True
        if not isinstance(root, VarRef):
            return False
        if root.name in by_ref:
            return True
        if root.name in seen:
            return True  # the loop's own step: judged by its other bindings
        bindings = [
            n
            for n in nodes
            if (isinstance(n, VarDecl) and n.name == root.name)
            or (isinstance(n, AssignStmt) and not getattr(n, "chain", None) and n.name == root.name)
        ]
        if not bindings or any(getattr(n, "op", "=") != "=@" for n in bindings):
            return False  # it owns its value, which dies with the method
        sources = [n.init if isinstance(n, VarDecl) else n.expr for n in bindings]
        return all(src is not None and anchored(src, seen | {root.name}) for src in sources)

    def call_anchored(call) -> bool:
        # A call's REFERENCE result is anchored, by elision (E6049), to its receiver
        # or a REFERENCE argument: it outlives the method when every one of them does.
        record = (getattr(_program, "call_resolutions", None) or {}).get(call.nid)
        decl = record.decl if record is not None else None
        if decl is None:
            return False
        params = list(getattr(decl, "params", None) or [])
        args = list(call.args or [])
        if len(params) != len(args):
            return False
        anchors = [
            a
            for a, p in zip(args, params)
            if p.is_reference or p.is_mutable_reference or getattr(p, "is_load", False)
        ]
        if call.obj is not None and not (
            isinstance(call.obj, VarRef) and call.obj.name == "FOREIGN"
        ):
            anchors.append(call.obj)
        return all(
            isinstance(a, (VarRef, FieldAccess, IndexExpr, SelfRef)) and anchored(a, frozenset())
            for a in anchors
        )

    slot = source.obj if isinstance(source, IndexExpr) else source
    if type(slot).__name__ == "PipeResultExpr" and getattr(slot, "kind", None) == "slot":
        # `value =@ $RETURNED`: what the enclosing condition's pipe call returned.
        if not _pipe_calls:
            return False
        pipe = _pipe_calls[-1]
        if isinstance(pipe, IndexExpr):
            return anchored(pipe, frozenset())
        return isinstance(pipe, MethodCallExpr) and call_anchored(pipe)
    return isinstance(source, (VarRef, FieldAccess, IndexExpr)) and anchored(source, frozenset())


def _check_rebind_scope(
    source, target_depth: int, binding_depths: dict[str, int], source_file: str, line: int
) -> bool:
    """If `source` is a VarRef to a binding whose depth is strictly
    greater than `target_depth`, fire E6046. True where it judged the source's
    lifetime and it holds: a tracked binding no narrower than the target, or a
    place rooted at SELF (which outlives the method). A field or element of a
    LOCAL is not judged here (gh #535), nor a binding this walk does not track. Source forms other than
    VarRef (SelfRef/FieldAccess/MethodCallExpr) are bounded by SELF
    or by method-result lifetimes handled elsewhere — Rule 1's
    scope-mismatch case is specifically VarRef-source narrower than
    target."""
    if isinstance(source, MethodCallExpr):
        return _call_anchors_outlive(source, target_depth, binding_depths)
    if type(source).__name__ == "IdentityExpr":
        # IDENTITY(T) is a static value, built once and read by reference (II, the
        # IrStaticValue lowering): it outlives every binding of it.
        return True
    slot = source.obj if isinstance(source, IndexExpr) else source
    if type(slot).__name__ == "PipeResultExpr" and getattr(slot, "kind", None) == "slot":
        # `=@ $=` binds what the enclosing condition's pipe call returned: judged by
        # that call's anchors, as the call itself would be.
        if not _pipe_calls:
            return False
        pipe = _pipe_calls[-1]
        if isinstance(pipe, IndexExpr):
            # The element lives in the indexed array: anchored at that array's root.
            root = pipe.obj
            while isinstance(root, (FieldAccess, IndexExpr)):
                root = root.obj
            if isinstance(root, SelfRef):
                return True
            depth = binding_depths.get(root.name) if isinstance(root, VarRef) else None
            return depth is not None and depth <= target_depth
        return _call_anchors_outlive(pipe, target_depth, binding_depths)
    if not isinstance(source, VarRef):
        root = source
        while isinstance(root, (FieldAccess, IndexExpr)):
            root = root.obj
        if root is source:
            return False
        if isinstance(root, SelfRef):
            return True
        # A field or element of a local lives only as long as the local (gh #535):
        # judged by the local's depth exactly as a bare VarRef source is.
        if not isinstance(root, VarRef):
            return False
        root_depth = binding_depths.get(root.name)
        if root_depth is None:
            return False
        if root_depth > target_depth:
            if ces._ces:
                ces._ces.report_fatal(6046, source_file, line, 0, at=source)
            raise ValueError(
                f"line {line}: `=@` source '{root.name}' (through a field or element) "
                f"has a narrower scope than the target reference — the reference "
                f"would outlive its referent. See E6046."
            )
        return True
    source_depth = binding_depths.get(source.name)
    if source_depth is None:
        return False  # not a tracked local — skip
    if source_depth > target_depth:
        if ces._ces:
            ces._ces.report_fatal(6046, source_file, line, 0)
        raise ValueError(
            f"line {line}: `=@` source '{source.name}' has a narrower "
            f"scope than the target reference — the reference would "
            f"outlive its referent. See E6046."
        )
    return True


def _vouch_claim(stmt, claim: str) -> None:
    """Vouch one of the `=@` source claims this checker judges (Phase 9 of 11, step 4)."""
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(stmt) or not ledger.entry_of(stmt).owes(claim):
        return
    from compiler.analyze.acceptance import obligations
    from compiler.analyze.acceptance.proof import vouch

    vouch(_program, stmt, getattr(obligations, claim), "reference_checker")


# ── Rule 2: shared XOR mutable ──────────────────────────────────────

# Reference kind values stored per binding.
_REF_IMMUT = "ref"
_REF_MUT = "mut"

# Fallback structural-mutation method names for collection sources. Used
# by Rule 3 to flag a `coll->append(...)`-style call on a source that has
# live references. As of B2 (IR step 38) this is only the BASELINE — the
# real mutator set is the metadata-derived MODIFY name-set computed by
# `analyzer._collect_modify_method_names` (program + deps + kernel baseline)
# and threaded in via `_RefCtx.modify_names`. This list is retained as the
# floor for contexts that never ran analyze/module_checks.analyze_module (the pass-unit
# harness, `--single` mode), where `program.modify_method_names` is absent.
#
# MOVED to `compiler/common/mutation.py` (gh #191): `verify/loan_flow.py` now needs the
# same floor to fire on a mutation of a RETAINED borrow, and `verify/` has zero
# imports from `analyze/`. Two copies of a name list is the shape that produced
# gh #207 and gh #209 — one side goes stale, silently. Alias kept so this
# module's own references read unchanged.
_MUTATING_METHODS: frozenset[str] = _mutation.STRUCTURAL_MUTATION_METHODS


class _RefCtx:
    """Per-`check_references` ambient context threaded through the rule-2/3
    walk. Every field is constant for one invocation (program-level facts +
    the source file), so bundling them keeps the walk signatures stable as
    the prover consults more facts (B1 ref-returning names, B2 MODIFY names).

    Fields:
      - source_file    — for diagnostic reporting.
      - ref_returning  — B1: REFERENCE-returning method names (`_source_key`).
      - modify_names    — B2: the effective mutator name-set for rule-3 (the
                          metadata-derived MODIFY set unioned with the
                          `_MUTATING_METHODS` floor).
    """

    __slots__ = ("source_file", "ref_returning", "modify_names")

    def __init__(self, source_file: str, ref_returning=None, modify_names=None):
        self.source_file = source_file
        self.ref_returning = ref_returning
        self.modify_names = modify_names or _MUTATING_METHODS


def _check_rule_2_method(body, params, ctx: "_RefCtx") -> None:
    """Walk one method body; track per-source reference holders; fire
    E6047 on any new `=@` that violates shared-XOR-mutable.

    State:
      - `ref_state[source_key]` is a dict { binding_name → kind } where
        kind ∈ {"ref", "mut"}.
      - `bindings[binding_name]` records (source_key, kind, depth) so a
        rebind or scope-exit can remove the binding from its old source.

    Branching scopes (IF/MATCH/WHILE/FOR) are walked with a saved
    snapshot of `ref_state` / `bindings` and restored afterwards — a
    reference acquired inside a branch doesn't leak into the post-branch
    state. This is a conservative MVP; full join-point analysis comes
    when the analyzer-pass plan needs it.
    """
    ref_state: dict[str, dict[str, str]] = {}
    bindings: dict[str, tuple[str, str, int]] = {}
    # Seed reference parameters so a `=@` whose source is a reference PARAM is
    # recognised as a reference-to-reference chain (C1). Params are seeded into
    # `bindings` only (not `ref_state`), so the shared-XOR-mutable machinery is
    # unaffected — a `param:` source key is never present in ref_state.
    for p in params or []:
        if isinstance(p, str):
            continue
        k = _ref_kind_of(getattr(p, "type", None))
        if k is not None:
            bindings[p.name] = (f"param:{p.name}", k, 0)
    _walk_rule2(body, bindings, ref_state, depth=0, ctx=ctx)


def _fire(code: int, source_file: str, line: int, msg: str, at=None) -> None:
    """Fire a hard reference diagnostic in both run contexts: report through CES
    on a real compile, and raise ValueError (naming the code) under the pass-unit
    harness where `ces._ces is None`."""
    if ces._ces:
        ces._ces.report_fatal(code, source_file, line, at=at)
    raise ValueError(f"line {line}: {msg} See E{code}.")


def _check_no_ref_chain(source, bindings, source_file: str, line: int) -> None:
    """C1 (provable-fragment bound): a `=@` whose source is itself a REFERENCE
    binding (a reference-to-reference chain) creates two keys for one referent,
    which the symbolic-key prover cannot relate. Forbid it (E6054)."""
    if isinstance(source, VarRef) and source.name in bindings:
        _fire(
            6054,
            source_file,
            line,
            f"`=@` source '{source.name}' is itself a REFERENCE — "
            f"reference-to-reference chains are outside the provable fragment (C1); "
            f"bind the new reference to the original place, not to another reference.",
        )


# ── C3 (provable-fragment bound): call-argument aliasing ─────────────────────

# DEAD-CANDIDATE 2026-10-08 — unreferenced since the aliasing check reads its calls off the node index (Phase 7 of 11, step 11). Remove after a clean full-suite run.
# def _collect_method_calls(node, acc, visited):
#     """Reflectively collect every MethodCallExpr reachable from `node`. Cycle-safe
#     via an id() visited-set (a non-keying intra-walk identity, whitelisted in
#     test_nid_grep_zero)."""
#     if node is None:
#         return
#     oid = id(node)
#     if oid in visited:
#         return
#     if isinstance(node, MethodCallExpr):
#         visited.add(oid)
#         acc.append(node)
#         _collect_method_calls(node.obj, acc, visited)
#         for a in (node.args or []):
#             _collect_method_calls(a, acc, visited)
#         return
#     if isinstance(node, (list, tuple)):
#         for x in node:
#             _collect_method_calls(x, acc, visited)
#         return
#     if is_dataclass(node):
#         visited.add(oid)
#         for f in dc_fields(node):
#             _collect_method_calls(getattr(node, f.name, None), acc, visited)


def _check_call_arg_aliasing(program, source_file: str, index=None) -> None:
    """C3: forbid passing the SAME place to two MUTABLE REFERENCE parameters of
    one call — the prover can't relate two aliases of one referent across a call.
    Sound only where the callee is resolvable: the receiver's type comes from
    `program.expr_types` (so the right overload is picked); cross-module callees
    (not in program.classes) are skipped — the residual is documented."""
    expr_types = resolved_table(program, index)
    if expr_types is None:
        return
    ref_returning = getattr(program, "ref_returning_methods", None)  # B1 keys
    # class → method → [ref-kind per parameter]
    sigtab: dict = {}
    for c in program.classes:
        sigtab[c.name] = {
            m.name: [_ref_kind_of(getattr(p, "type", None)) for p in (m.params or [])]
            for m in c.methods
        }
    # Every call in every executable body, CLEANUP and CONVERSIONS operators
    # included — they were never checked (Phase 7 of 11, step 11).
    index = index_for(program, index, source_file)
    for entry, _owner, _cls in owned(index, "MethodCallExpr"):
        call = entry.node
        recv_t = resolved_of(expr_types, call.obj) if call.obj is not None else None
        cls = head_name(recv_t)
        kinds = sigtab.get(cls, {}).get(call.method)
        if kinds is None:
            continue
        seen: dict = {}
        for i, arg in enumerate(call.args or []):
            if i < len(kinds) and kinds[i] == _REF_MUT:
                key = _source_key(arg, ref_returning)
                if key is not None:
                    if key in seen:
                        line = getattr(getattr(call, "obj", None), "line", 0) or 0
                        _fire(
                            6055,
                            entry.source_file or source_file,
                            line,
                            f"the place '{key}' is passed to two MUTABLE REFERENCE "
                            f"parameters of `{call.method}` — call-argument aliasing is "
                            f"outside the provable fragment (C3); pass distinct places.",
                        )
                    seen[key] = i


def _walk_rule2(stmts, bindings, ref_state, depth: int, ctx: "_RefCtx") -> None:
    """Walk a block for Rules 2 + 3; drop block-scoped bindings on exit."""
    if not stmts:
        return
    declared_here: list[str] = []
    for s in stmts:
        _step_rule2(s, bindings, ref_state, depth, ctx, declared_here)
    # Pop bindings declared at this scope.
    for name in declared_here:
        info = bindings.pop(name, None)
        if info is None:
            continue
        src_key, _, _ = info
        slot = ref_state.get(src_key)
        if slot is not None:
            slot.pop(name, None)
            if not slot:
                del ref_state[src_key]


def _step_rule2(
    stmt, bindings, ref_state, depth: int, ctx: "_RefCtx", declared_here: list[str]
) -> None:
    """One step of Rules 2 + 3 — register a reference, mutate, or recurse."""
    source_file = ctx.source_file
    ref_returning = ctx.ref_returning
    # Rule 3 (this step): before processing the `=@` machinery, check
    # whether this statement attempts to mutate any source that
    # currently has live references.
    _check_rule_3(stmt, ref_state, ctx)

    # VarDecl with op="=@" — new reference binding.
    if isinstance(stmt, VarDecl) and getattr(stmt, "op", "=") == "=@":
        kind = _ref_kind_of(stmt.type)
        if kind is not None and stmt.init is not None:
            _check_no_ref_chain(
                stmt.init, bindings, source_file, getattr(stmt, "line", 0) or 0
            )  # C1
            _vouch_claim(stmt, "REBIND_SOURCE_NOT_A_REFERENCE")  # C1 held
            src_key = _source_key(stmt.init, ref_returning)
            if src_key is not None:
                _check_xor_and_register(
                    stmt.name,
                    kind,
                    src_key,
                    ref_state,
                    source_file,
                    getattr(stmt, "line", 0) or 0,
                    at=stmt.init,
                )
                bindings[stmt.name] = (src_key, kind, depth)
                declared_here.append(stmt.name)
        return

    # AssignStmt rebind — drop old, install new.
    if isinstance(stmt, AssignStmt) and getattr(stmt, "op", "=") == "=@":
        if getattr(stmt, "chain", None) or not isinstance(stmt.name, str):
            return
        name = stmt.name
        _check_no_ref_chain(stmt.expr, bindings, source_file, getattr(stmt, "line", 0) or 0)  # C1
        _vouch_claim(stmt, "REBIND_SOURCE_NOT_A_REFERENCE")  # C1 held
        prior = bindings.get(name)
        if prior is None:
            return
        old_src, _old_kind, _ = prior
        # Remove the old holder so the new check sees a clean slot for
        # this name.
        slot = ref_state.get(old_src)
        if slot is not None:
            slot.pop(name, None)
            if not slot:
                del ref_state[old_src]
        new_kind = _ref_kind_of(stmt.expr if False else None) or prior[1]
        new_src = _source_key(stmt.expr, ref_returning)
        if new_src is None:
            # Unknown source — clear binding entry; don't track further.
            bindings.pop(name, None)
            return
        _check_xor_and_register(
            name,
            new_kind,
            new_src,
            ref_state,
            source_file,
            getattr(stmt, "line", 0) or 0,
            at=stmt.expr,
        )
        bindings[name] = (new_src, new_kind, prior[2])
        return

    # MultiAssign — first slot + extras may carry reference kinds.
    if isinstance(stmt, MultiAssignStmt) and getattr(stmt, "op", ":=") == "=@":
        if not getattr(stmt, "first_is_existing", False):
            t_first = getattr(stmt, "first_type", None)
            k_first = _ref_kind_of(t_first)
            if k_first is not None:
                src = _source_key(stmt.rhs, ref_returning)
                if src is not None:
                    _check_xor_and_register(
                        stmt.first_name,
                        k_first,
                        src,
                        ref_state,
                        source_file,
                        getattr(stmt, "line", 0) or 0,
                        at=stmt.rhs,
                    )
                    bindings[stmt.first_name] = (src, k_first, depth)
                    declared_here.append(stmt.first_name)
            for nm, tr in zip(stmt.extra_names, stmt.extra_types or []):
                k = _ref_kind_of(tr)
                if k is None:
                    continue
                src = _source_key(stmt.rhs, ref_returning)
                if src is None:
                    continue
                _check_xor_and_register(
                    nm, k, src, ref_state, source_file, getattr(stmt, "line", 0) or 0, at=stmt.rhs
                )
                bindings[nm] = (src, k, depth)
                declared_here.append(nm)
        return

    # Branching constructs — walk each branch with a saved snapshot.
    if isinstance(stmt, IfStmt):
        ic = getattr(stmt, "if_clause", None)
        if ic is not None:
            _walk_with_snapshot(ic.body, bindings, ref_state, depth + 1, ctx)
        for ec in getattr(stmt, "elif_clauses", None) or []:
            _walk_with_snapshot(ec.body, bindings, ref_state, depth + 1, ctx)
        if getattr(stmt, "else_body", None):
            _walk_with_snapshot(stmt.else_body, bindings, ref_state, depth + 1, ctx)
        return
    if isinstance(stmt, MatchStmt):
        for wc in getattr(stmt, "when_clauses", None) or []:
            body = getattr(wc, "body", None)
            if isinstance(body, list):
                _walk_with_snapshot(body, bindings, ref_state, depth + 1, ctx)
        nb = getattr(stmt, "none_body", None)
        if isinstance(nb, list):
            _walk_with_snapshot(nb, bindings, ref_state, depth + 1, ctx)
        return
    if isinstance(stmt, TryStmt):
        _walk_try(stmt, bindings, ref_state, depth, ctx)
        return

    if isinstance(stmt, _LOOP_STMTS):
        body = getattr(stmt, "body", None)
        if isinstance(body, list):
            _walk_loop_fixpoint(body, bindings, ref_state, depth + 1, ctx)
        return

    # Generic fallback — recurse into any block-bearing attributes, including
    # value-match NONE/DEFAULT arms and CATCH / value-match WHEN clause bodies
    # (previously unwalked — IR step 35).
    # Every other block-bearing statement, its blocks derived from its fields
    # (WHEN IMPLEMENTS arms were missed; Phase 7 of 11, step 11).
    for block in statement_blocks(stmt):
        _walk_with_snapshot(block, bindings, ref_state, depth + 1, ctx)


def _walk_with_snapshot(stmts, bindings, ref_state, depth: int, ctx: "_RefCtx") -> None:
    """Walk a branch with a saved snapshot of state. The branch's
    reference acquisitions don't leak past the branch end."""
    saved_bindings = {k: v for k, v in bindings.items()}
    saved_state = {k: dict(v) for k, v in ref_state.items()}
    _walk_rule2(stmts, bindings, ref_state, depth, ctx)
    # Restore: bindings dict — drop new keys.
    for k in list(bindings.keys()):
        if k not in saved_bindings:
            del bindings[k]
        else:
            bindings[k] = saved_bindings[k]
    # Restore: ref_state dict — drop new keys, restore old slots.
    for k in list(ref_state.keys()):
        if k not in saved_state:
            del ref_state[k]
        else:
            ref_state[k] = saved_state[k]


def _loop_state_sig(bindings: dict, ref_state: dict):
    """A hashable snapshot of the borrow state — used to detect when the loop
    body walk has reached a fixpoint. `bindings` values are `(src, kind, depth)`
    tuples (hashable); `ref_state` slots are `{name: kind}` dicts."""
    b = frozenset(bindings.items())
    r = frozenset((k, frozenset(slot.items())) for k, slot in ref_state.items())
    return (b, r)


# Recall-safety bound: if the body state hasn't stabilized after this many
# walks, stop re-walking (post-loop restores entry regardless, so this only
# bounds how many cross-iteration walks we attempt — never a false positive).
_LOOP_FIXPOINT_CAP = 8


def _walk_loop_fixpoint(stmts, bindings, ref_state, depth: int, ctx: "_RefCtx") -> None:
    """B3 (IR step 39): walk a loop body to a fixpoint instead of the MVP
    snapshot-and-restore.

    `_walk_rule2` already drops body-block-scoped bindings at block exit, so a
    re-walk naturally carries only references DECLARED OUTSIDE the loop and
    REBOUND inside (e.g. MessageBroker's `cursor =@ cursor.next`). Re-walking with
    those carried makes a mutation at the top of the body — which would hit the
    rebound reference on the *next* iteration — visible (the single MVP walk,
    starting each time from the pre-loop state, misses it).

    Iterate until the borrow state stops changing (MessageBroker converges in 2 walks
    once the rebound source-key reproduces), bounded by `_LOOP_FIXPOINT_CAP`.

    Post-loop state = the pre-loop state (the loop may run 0 times, so block-
    scoped body references are not live afterwards). Propagating an outer-ref
    rebind PAST the loop (the 0-vs-N-iteration merge) is a documented residual,
    kept out to preserve precision=1.0 — same conservative stance as C4.
    """
    saved_bindings = {k: v for k, v in bindings.items()}
    saved_state = {k: dict(v) for k, v in ref_state.items()}
    prev_sig = _loop_state_sig(bindings, ref_state)
    for _ in range(_LOOP_FIXPOINT_CAP):
        _walk_rule2(stmts, bindings, ref_state, depth, ctx)
        cur_sig = _loop_state_sig(bindings, ref_state)
        if cur_sig == prev_sig:
            break
        prev_sig = cur_sig
    # Restore the pre-loop state (conservative, sound for block-scoped refs).
    bindings.clear()
    bindings.update(saved_bindings)
    ref_state.clear()
    ref_state.update({k: dict(v) for k, v in saved_state.items()})


def _merge_borrow_state(bindings: dict, ref_state: dict, other_b: dict, other_s: dict) -> None:
    """Union the `other_*` borrow state INTO `bindings`/`ref_state` in place.
    A reference present on a source in either state is live on that source in
    the result — used to model a handler reached from multiple predecessors."""
    for src_key, slot in other_s.items():
        dst = ref_state.setdefault(src_key, {})
        for name, kind in slot.items():
            dst.setdefault(name, kind)
    for name, info in other_b.items():
        bindings.setdefault(name, info)


def _walk_try(stmt, bindings, ref_state, depth: int, ctx: "_RefCtx") -> None:
    """B4 (IR step 40): consume the CFG exceptional (unwind) edges.

    A CATCH / FINALLY block is reached not only from the normal end of the TRY
    body but from the EXCEPTIONAL edge out of any potentially-throwing statement
    inside it (cfg.py `EDGE_EXCEPTIONAL`). So a reference DECLARED OUTSIDE the
    TRY and REBOUND inside it — before a throw — is live on its rebound source
    along that edge. The old structural walk handled the three blocks
    independently from the pre-TRY state, missing this.

    Walk the TRY body from the pre-TRY state (its block-scoped references are
    dropped at block exit by `_walk_rule2`, so only outer-ref rebinds survive),
    then merge the pre-TRY state back in so a rebound reference is live on BOTH
    its pre-TRY and rebound sources, and walk each CATCH + FINALLY against that
    merged (exceptional) state. Post-TRY state = pre-TRY (every reference
    introduced in TRY/CATCH/FINALLY is block-scoped).

    When nothing is rebound (the entire current corpus — no `=@` inside any TRY
    body), the merge is a no-op and this is identical to the structural walk.

    Known imprecision (no silent limit): the merge over-approximates by treating
    *every* TRY-body statement as a potential throw point, so a rebound reference
    is modeled as live on its original source too — even when the rebind precedes
    every throwing statement (where the original source is in fact free in the
    handler). This is sound (it can only over-reject, never miss) and is
    invisible on the current corpus. The precise version is throw-point-aware:
    consume cfg.py's per-statement `EDGE_EXCEPTIONAL` edges so the handler-in
    state is the union of borrow states only at *actual* throw points — deferred
    to the Step-2 IR, where the borrow walk is reformulated as CFG dataflow.
    """
    saved_b = {k: v for k, v in bindings.items()}
    saved_s = {k: dict(v) for k, v in ref_state.items()}
    if isinstance(stmt.body, list):
        _walk_rule2(stmt.body, bindings, ref_state, depth + 1, ctx)
    # `bindings`/`ref_state` is now the exceptional state (pre-TRY + outer
    # rebinds, body-locals dropped). Re-add the pre-TRY holders so a rebound
    # reference is considered live on its original source too.
    _merge_borrow_state(bindings, ref_state, saved_b, saved_s)
    for cc in getattr(stmt, "catch_clauses", None) or []:
        body = getattr(cc, "body", None)
        if isinstance(body, list):
            _walk_with_snapshot(body, bindings, ref_state, depth + 1, ctx)
    fb = getattr(stmt, "finally_body", None)
    if isinstance(fb, list):
        _walk_with_snapshot(fb, bindings, ref_state, depth + 1, ctx)
    # Restore the pre-TRY state (TRY/CATCH/FINALLY references are block-scoped).
    bindings.clear()
    bindings.update(saved_b)
    ref_state.clear()
    ref_state.update({k: dict(v) for k, v in saved_s.items()})


def _check_xor_and_register(
    name: str, new_kind: str, src_key: str, ref_state: dict, source_file: str, line: int, at=None
) -> None:
    """Enforce shared-XOR-mutable against the current holders of
    `src_key`, then register the new binding."""
    slot = ref_state.get(src_key, {})
    others = {n: k for n, k in slot.items() if n != name}
    has_mut = any(k == _REF_MUT for k in others.values())
    has_ref = any(k == _REF_IMMUT for k in others.values())
    if new_kind == _REF_MUT and (has_mut or has_ref):
        _fire_e6047(
            source_file,
            line,
            src_key,
            others,
            new_kind,
            "mutable_while_mutable" if has_mut else "mutable_while_shared",
            at,
        )
    if new_kind == _REF_IMMUT and has_mut:
        _fire_e6047(source_file, line, src_key, others, new_kind, "shared_while_mutable", at)
    # Register
    ref_state.setdefault(src_key, {})[name] = new_kind


def _fire_e6047(
    source_file: str, line: int, src_key: str, others: dict, new_kind: str, situation: str, at=None
) -> None:
    """Fire E6047 — shared XOR mutable violation; route through CES then raise.

    `at` is the new reference's SOURCE expression: it carries the file and the
    span. Without it the report read `at :14:0` — no file (a module build's
    program-level source_file is empty) and no column (2026-09-23)."""
    if ces._ces:
        holders = ", ".join(
            f"`{n}` ({'MUTABLE REFERENCE' if k == _REF_MUT else 'REFERENCE'})"
            for n, k in sorted(others.items())
        )
        detail = (
            f"still alive over the same source: {holders} — end its scope "
            f"(a `{{ }}` block) before this borrow"
        )
        ces._ces.report_fatal(
            6047,
            (file_of(at) if at is not None else None) or source_file,
            line,
            (getattr(at, "col", 0) or 0) if at is not None else 0,
            detail=detail,
            situation=situation,
            at=at,
        )
    raise ValueError(
        f"line {line}: shared-XOR-mutable violation on source "
        f"'{src_key}' — establishing a new "
        f"{'MUTABLE REFERENCE' if new_kind == _REF_MUT else 'REFERENCE'} "
        f"while another reference of the same source is alive "
        f"({others!r}). See E6047."
    )


def _ref_kind_of(typeref) -> str | None:
    """Return 'mut' / 'ref' / None for the type's reference shape."""
    if typeref is None:
        return None
    if getattr(typeref, "is_mutable_reference", False):
        return _REF_MUT
    if getattr(typeref, "is_reference", False):
        return _REF_IMMUT
    return None


def _source_key(expr, ref_returning: set | None = None) -> str | None:
    """Derive a string key identifying the source storage location.
    Returns None when the source shape isn't statically pinned.

    Keys:
      - `var:<name>`               — bare local / parameter
      - `self`                     — SELF
      - `self.f.g...`              — SELF-rooted field chain
      - `var:<name>.f.g...`        — local-rooted field chain
      - `<base>[#<n>]`             — constant-index subscript (B1). The index
                                     MUST be an integer literal; a DYNAMIC index
                                     (`coll[i]`, `coll[.cursor]`, `coll[.len-1]`)
                                     stays None — that is the C4 case, bounded
                                     by iterator-locking and deferred to Step 3,
                                     never tracked here. (This is what keeps the
                                     kernel's `Array.swap`, which holds two refs
                                     `=@ .data[i]`/`=@ .data[j]` over a mutation,
                                     from being falsely rejected.)
      - `<recv>-><m>()`            — no-arg call of a REFERENCE-returning method
                                     (B1). Same receiver + same ref-returning
                                     method + no args ⇒ the same receiver-owned
                                     storage, so this is a sound identity. Needs
                                     the `ref_returning` method-name set; without
                                     it (or for a non-ref-returning / arg-bearing
                                     call) the source stays None.
    """
    if isinstance(expr, VarRef):
        return f"var:{expr.name}"
    if isinstance(expr, SelfRef):
        return "self"
    if isinstance(expr, FieldAccess):
        parts: list[str] = []
        cur: object = expr  # descends to an arbitrary node; see below
        while isinstance(cur, FieldAccess):
            parts.insert(0, "." + cur.field)
            cur = cur.obj
        if isinstance(cur, SelfRef):
            return "self" + "".join(parts)
        if isinstance(cur, VarRef):
            return f"var:{cur.name}" + "".join(parts)
        return None
    if isinstance(expr, IndexExpr):
        # B1: only a statically-constant (integer-literal) index pins a
        # distinct storage slot. Dynamic indices are C4 — left untracked.
        if not isinstance(expr.index, INTEGER_LITERALS):
            return None
        base = _source_key(expr.obj, ref_returning)
        if base is None:
            return None
        return f"{base}[#{expr.index.value}]"
    if isinstance(expr, MethodCallExpr):
        # B1: a no-arg REFERENCE-returning method returns into stable
        # receiver-owned storage, so `<recv>->m()` is a sound identity.
        if not ref_returning or expr.method not in ref_returning:
            return None
        if expr.args:
            return None
        base = _source_key(expr.obj, ref_returning)
        if base is None:
            return None
        return f"{base}->{expr.method}()"
    return None


# ── Rule 3: no mutation through other paths while referenced ────────


def _check_rule_3(stmt, ref_state: dict, ctx: "_RefCtx") -> None:
    """At a statement, look for mutations of any source key that has
    live references in `ref_state`. Fire E6048 on hit.

    Covered mutation shapes:
      - AssignStmt on a tracked source (`s = ...`, `s := ...`) where
        the operator is not `=@` (rebind doesn't mutate the source).
      - ExprStmt wrapping `s->mutator(...)` where mutator is a MODIFY
        method. B2 (IR step 38): `ctx.modify_names` is the metadata-derived
        set of `MODIFY METHOD` names (program + deps + kernel baseline),
        not a hand-maintained list — so a `.ev`-declared MODIFY method is
        recognised as a mutator without being enumerated here.

    Out of scope (deferred; analyzer-pass plan):
      - Receiver-class-aware dispatch (a same-named non-MODIFY method on a
        different class also matches — name-only, like the iterator-lock
        check; acceptable since the receiver-identity is pinned by source-key).
      - Field writes that overwrite a tracked source's storage.

    A mutation buried inside an expression — an IF / WHILE condition, a RETURN
    value, an initializer, an argument — is checked too (gh #530): the call
    mutates the source exactly as it would as a statement.
    """
    source_file = ctx.source_file
    _check_buried_mutations(stmt, ref_state, ctx)
    # Assignment to a tracked source.
    if isinstance(stmt, AssignStmt):
        op = getattr(stmt, "op", "=")
        if op == "=@":
            return
        if getattr(stmt, "chain", None) or not isinstance(stmt.name, str):
            return
        src_key = f"var:{stmt.name}"
        if src_key in ref_state and ref_state[src_key]:
            _fire_e6048(
                source_file,
                getattr(stmt, "line", 0) or 0,
                src_key,
                ref_state[src_key],
                "assignment",
                "assignment",
            )
        return

    # ExprStmt wrapping a method-call on a tracked source with a
    # MODIFY (mutator) method name.
    if isinstance(stmt, ExprStmt):
        expr = getattr(stmt, "expr", None)
        if isinstance(expr, MethodCallExpr):
            _held = _source_key(expr.obj, ctx.ref_returning)
            if _held is not None and not ref_state.get(_held):
                # The positive branch (Phase 9 of 11, step 4): a receiver this rule
                # can name, and no live REFERENCE holds it. A receiver it cannot name,
                # or a call inside an expression, is not judged here.
                _vouch_not_borrowed(expr)
        if isinstance(expr, MethodCallExpr) and expr.method in ctx.modify_names:
            # A distinct binding: `src_key` is pinned `str` earlier in this
            # function (`src_key = f"var:{stmt.name}"`), and `_source_key`
            # returns `str | None`.
            _mk = _source_key(expr.obj, ctx.ref_returning)
            if _mk is not None and _mk in ref_state and ref_state[_mk]:
                _fire_e6048(
                    source_file,
                    getattr(stmt, "line", 0) or 0,
                    _mk,
                    ref_state[_mk],
                    f"->{expr.method}()",
                    "mutator_call",
                )


# The program under analysis, for the proof a call vouches (Phase 9 of 11, step 4).
_program = None


def _vouch_not_borrowed(call) -> None:
    ledger = getattr(_program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(call)
        or not ledger.entry_of(call).owes("RECEIVER_NOT_BORROWED")
    ):
        return
    from compiler.analyze.acceptance.obligations import RECEIVER_NOT_BORROWED
    from compiler.analyze.acceptance.proof import vouch

    vouch(_program, call, RECEIVER_NOT_BORROWED, "reference_checker")


def _buried_expressions(stmt) -> list:
    """The expressions a statement evaluates in place, excluding the call an
    ExprStmt IS (the statement arm below judges that one) and an `=@` source."""
    if isinstance(stmt, ExprStmt):
        call = getattr(stmt, "expr", None)
        if isinstance(call, MethodCallExpr):
            return [call.obj, *(call.args or [])]
        return [call]
    if isinstance(stmt, IfStmt):
        return [c.cond for c in [stmt.if_clause, *stmt.elif_clauses]]
    if isinstance(stmt, WhileStmt):
        return [stmt.cond]
    if getattr(stmt, "op", None) == "=@":
        return []
    if isinstance(stmt, VarDecl):
        return [stmt.init]
    if isinstance(stmt, (AssignStmt, SelfAssignStmt, ReturnStmt)):
        return [getattr(stmt, "expr", None)]
    if isinstance(stmt, IndexedAssignStmt):
        # `.vals[slot] := lv->remove(t)`: the value and the index are evaluated in
        # place; the slot written is the statement's own.
        target = getattr(stmt, "target", None)
        return [getattr(stmt, "expr", None), getattr(target, "index", None)]
    if isinstance(stmt, MultiAssignStmt):
        return [getattr(stmt, "rhs", None)]
    return []


def _calls_within(expr):
    """Every method call inside `expr`, at any depth; a lambda body is not entered."""
    from dataclasses import fields, is_dataclass

    if isinstance(expr, (list, tuple)):
        for item in expr:
            yield from _calls_within(item)
        return
    if not is_dataclass(expr) or type(expr).__name__ == "LambdaExpr":
        return
    if isinstance(expr, MethodCallExpr):
        yield expr
    for f in fields(expr):
        value = getattr(expr, f.name, None)
        if is_dataclass(value) or isinstance(value, (list, tuple)):
            yield from _calls_within(value)


def _mutates(call) -> bool:
    """Whether a buried call mutates its receiver, asked of the receiver's own class:
    a MODIFY method of that name there (the statement arm matches names alone, and
    a buried `arr->size()` would match `File.size()`, which is MODIFY). A receiver
    whose class does not resolve falls back to the structural mutators."""
    mutates, _known = _mutation_verdict(call)
    return mutates


def _mutation_verdict(call) -> "tuple[bool, bool]":
    """(whether the call mutates its receiver, whether the receiver's class
    resolved — so that a False is known rather than a name-list fallback)."""
    from compiler.analyze.resolve_names import resolved_of, resolved_table
    from compiler.common.type_reading import head_name
    from compiler.common import primitives

    # The declaration the call resolved to — inherited, or through T's qualifier —
    # says it: the receiver's own method list misses both.
    record = (getattr(_program, "call_resolutions", None) or {}).get(getattr(call, "nid", None))
    decl = getattr(record, "decl", None)
    if type(decl).__name__ in ("MethodDecl", "MethodSig"):
        return bool(getattr(decl, "is_modify", False)), True
    tables = getattr(_program, "symbols", None)
    name = head_name(resolved_of(resolved_table(_program) or {}, call.obj))
    cls = (
        tables.lookup_class(name)
        if (tables is not None and name and hasattr(tables, "lookup_class"))
        else None
    )
    if cls is None and tables is not None and name:
        # A lens (its interface's signatures) or a primitive (its backing class).
        cls = tables.lookup_interface(name)
        if cls is None and primitives.backing_class(name):
            cls = tables.lookup_class(primitives.backing_class(name))
    if cls is None:
        return call.method in _MUTATING_METHODS, False
    named = [m for m in (cls.methods or ()) if m.name == call.method]
    if not named:
        # Inherited, or not this receiver's at all: the name list decides, unknown.
        return call.method in _MUTATING_METHODS, False
    return any(getattr(m, "is_modify", False) for m in named), True


def _check_buried_mutations(stmt, ref_state: dict, ctx: "_RefCtx") -> None:
    for expr in _buried_expressions(stmt):
        for call in _calls_within(expr):
            mutates, known = _mutation_verdict(call)
            if not mutates:
                if known:
                    # The positive branch: the receiver's own class says the method
                    # is not MODIFY, so no borrow it holds can be disturbed.
                    _vouch_not_borrowed(call)
                continue
            key = _source_key(call.obj, ctx.ref_returning)
            if key is not None and ref_state.get(key):
                _fire_e6048(
                    ctx.source_file,
                    getattr(call, "line", 0) or getattr(stmt, "line", 0) or 0,
                    key,
                    ref_state[key],
                    f"->{call.method}()",
                    "mutator_call",
                )
            if key is not None:
                # The positive branch: a mutating call inside an expression whose
                # receiver this rule names, and no live REFERENCE holds it.
                _vouch_not_borrowed(call)


def _fire_e6048(
    source_file: str, line: int, src_key: str, holders: dict, mutation: str, situation: str
) -> None:
    """Fire E6048 — mutate-while-referenced violation; route through CES then raise."""
    if ces._ces:
        ces._ces.report_fatal(6048, source_file, line, 0, situation=situation)
    raise ValueError(
        f"line {line}: rule-3 violation — mutating source '{src_key}' "
        f"via {mutation} while reference(s) of it are alive "
        f"({holders!r}). See E6048."
    )


# ── Phase 3f: lifetime elision ──────────────────────────────────────


def _check_lifetime_elision(c, method, source_file: str) -> None:
    """Fire E6049 on a concrete method whose signature is ambiguous
    under V1 elision: returns a reference + has 2+ reference parameters.
    The class receiver is an implicit single-reference input; 0 explicit
    reference params + return-reference → elision picks the receiver.
    1 explicit reference param + return-reference → elision picks that
    param. 2+ → ambiguous."""
    _check_lifetime_elision_sig(method, source_file)


def _check_lifetime_elision_sig(sig, source_file: str) -> None:
    """Same elision check on an interface method-sig."""
    rt = getattr(sig, "return_type", None)
    returns_reference = (
        getattr(sig, "returns_is_reference", False)
        or getattr(sig, "returns_is_mutable_reference", False)
        or (
            rt is not None
            and (getattr(rt, "is_reference", False) or getattr(rt, "is_mutable_reference", False))
        )
    )
    # Pipe-return shape: count the first slot if it's a reference,
    # plus any extra_returns slots that are references.
    extra_returns = getattr(sig, "extra_returns", None) or []
    for er in extra_returns:
        ert = getattr(er, "type", None)
        if ert is not None and (
            getattr(ert, "is_reference", False) or getattr(ert, "is_mutable_reference", False)
        ):
            returns_reference = True
            break
    if not returns_reference:
        return
    params = getattr(sig, "params", None) or []
    ref_param_count = sum(
        1
        for p in params
        if getattr(p, "is_reference", False) or getattr(p, "is_mutable_reference", False)
    )
    if ref_param_count >= 2:
        line = getattr(sig, "line", 0) or 0
        if ces._ces:
            ces._ces.report_fatal(6049, source_file, line, 0)
        raise ValueError(
            f"line {line}: method '{getattr(sig, 'name', '<unknown>')}' "
            f"returns a reference but has {ref_param_count} reference "
            f"parameters — lifetime elision is ambiguous. See E6049."
        )
