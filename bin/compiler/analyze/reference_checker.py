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
#   Plus lifetime-elision rejection in method signatures. Runs on every
#   module; no `language_version` gate applies.
#
# ── The provable fragment (the noalias bound) ───────────────────────────────────
#   This (symbolic-key, intraprocedural) prover is what licenses the compiler to
#   ever emit `noalias`/`restrict`. For that licence to be honest the
#   prover must be SOUND, which means a small set of aliasing patterns it cannot
#   verify is held OUTSIDE a "provable fragment" — by a mix of hard diagnostics
#   here and protections already shipped elsewhere. The five constructs and their
#   disposition (a constitution-level rule):
#     C1  `=@` reference-to-reference chains  — RESTRICTED here, E6054 (a `=@`
#           source may not itself be a REFERENCE local/param; bind to the place).
#     C3  call-argument aliasing (same place to two MUTABLE REFERENCE params)
#           — RESTRICTED here, E6055. The receiver's type is resolved via
#           program.expr_types to pick the right overload; cross-module callees
#           (not in program.classes) are skipped, a documented residual.
#     C2  reference-field / interprocedural escape — BOUNDED by ARC (E3032–E3034,
#           acyclicity): escaping refs become refcounted `_ev_shared` handles, so
#           lifetime is closed. The residual *aliasing* (two strong handles, one
#           referent) is left open until `noalias` is emitted, where it pays rent.
#     C4  dynamic-index `coll[i]`/`coll[j]` — BOUNDED by iterator/collection
#           locking (analyzer.py `_check_locked`); the bare-index residual is
#           left open until `noalias` is emitted.
#     C5  lambda capture — CLOSED by the lambda spec's non-escaping rule (no
#           diagnostic needed); the prover gains LambdaExpr walking when lambdas
#           land. Full constitution write-up follows once C3 closes the fragment.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Public entry: `check_references(program)`. It walks every executable
#   body (METHOD, INIT, CONVERSIONS operator, CLEANUP), applying the rule layers.
#
#   Rule 1 — references don't outlive referent. Per-method
#   walk tracks each binding's declaration depth; a `=@` rebind fires
#   E6046 when the new source is at a strictly-narrower depth than the
#   reference target. The RETURN-escape half of Rule 1 stays in
#   `lifetime_analysis.py`.
#
#   Rule 2 — shared XOR mutable. For any source, either zero
#   or more `REFERENCE T` may coexist OR exactly one
#   `MUTABLE REFERENCE T` may exist — never both. Fires E6047 on
#   violation. Source identity is tracked by symbolic key (VarRef name,
#   SELF, SELF-rooted or VarRef-rooted field path); method-call /
#   indexed-access sources are out of scope for the MVP.
#
#   Rule 3 — no mutation through other paths while referenced.
#   Folds into the Rule 2 walk so it reads the live `ref_state`. Fires
#   E6048 when a source with live references is reassigned via `=`/`:=`
#   or hit with a known structural-mutation method (`append`, `remove`,
#   `clear`, ...).
#
#   Lifetime-elision rejection. Fires E6049 when a method
#   returns a reference but has two or more reference-shaped parameters
#   — elision can't disambiguate. V1 has no explicit lifetime
#   annotations; the dev restructures. Flow-sensitive pipe-slot narrowing
#   is not built yet.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   `_REF_IMMUT` (`"ref"`) / `_REF_MUT` (`"mut"`) — reference-kind markers.
#   `_MUTATING_METHODS` — frozenset of known structural-mutation method
#                         names. Method-name-only matching is conservative
#                         on purpose; per-class lookups are not built.
#   Per-binding scope-depth dict for Rule 1; per-source `ref_state` dict
#   for Rules 2 + 3.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   check_references(program, index)          — public entry
#
#   ─ Rule 1 — references don't outlive referent
#     _check_rule_1_method, _walk_scope, _walk_stmt, _walk_pipe_body,
#     _call_anchors_outlive, _outlives_method, _check_rebind_scope, _vouch_claim
#
#   ─ C1 / C3 — provable-fragment bounds
#     _check_no_ref_chain (E6054), _check_call_arg_aliasing (E6055), _fire
#
#   ─ Rule 2 / 3 — shared XOR mutable + no mutation while referenced
#     _RefCtx, _check_rule_2_method, _walk_rule2, _step_rule2, _walk_with_snapshot,
#     _loop_state_sig, _walk_loop_fixpoint, _merge_borrow_state, _walk_try,
#     _check_xor_and_register, _fire_e6047, _ref_kind_of (None / "ref" / "mut"),
#     _source_key (symbolic key for a source), _check_rule_3, _vouch_not_borrowed,
#     _buried_expressions, _calls_within, _mutates, _mutation_verdict,
#     _check_buried_mutations, _fire_e6048
#
#   ─ lifetime elision in method signatures
#     _check_lifetime_elision(c, method, source_file)
#     _check_lifetime_elision_sig(sig, source_file)
# ─────────────────────────────────────────────────────────────────────────────
"""Reference checker — load-bearing analyzer pass for `language_version: "2.0"`.

Implements the three core rules from CONSTITUTION §Reference Checker:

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
    error. Not built yet: it waits on parsing a pipe-destructure LHS.
  - **Lifetime elision in method signatures** — covers single-reference-
    input and receiver-referencing-method cases.

The pass runs on every module; no `language_version` gate applies.
`lifetime_analysis.py` handles the RETURN-escape half of Rule 1.

Rule 1 — scope-mismatch on `=@` rebind. Catches the case where
  a reference declared at outer scope is rebound to a source declared in
  a narrower inner scope. Existing `lifetime_analysis.py` already
  handles the RETURN-escape half of Rule 1; this complements it with
  the rebind half. Fires E6046.
Rule 2 — shared XOR mutable. At any program point, for any
  source, EITHER zero or more REFERENCE handles may coexist OR exactly
  one MUTABLE REFERENCE may exist — never both. Fires E6047 when a new
  reference would violate the exclusion against any currently-live
  reference of the same source. Source identity is tracked by symbolic
  key — VarRef name, SELF, SELF-rooted field path, or VarRef-rooted
  field path; method-call and indexed-access sources are out of scope
  for the MVP and don't participate.
Rule 3 — no mutation through other paths while referenced.
  Folds into the same walk as Rule 2 so it can read the live ref_state.
  While any reference of a source is alive, the source cannot be (a)
  reassigned via `=` / `:=`, (b) called via a known structural-mutation
  method (`append`, `remove`, `clear`, etc.). Fires E6048.
Lifetime elision in method signatures. Fires
  E6049 when a method returns a reference but has two or more REFERENCE
  / MUTABLE REFERENCE parameters — elision can't disambiguate which
  input the return's lifetime ties to. V1 has no explicit lifetime
  annotations; the dev restructures. Flow-sensitive pipe-slot narrowing
  is not built yet; it waits on parsing a pipe-destructure LHS.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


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

# Every loop-statement node the borrow walk iterates to a fixpoint.
_LOOP_STMTS = (WhileStmt, ForInStmt, ForStmt, UntilStmt, DoWhileStmt, RepeatStmt)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def check_references(program: "Program", index=None) -> None:
    """Does:    runs the reference checker: Rule 1 (a reference does not outlive its referent),
             Rules 2 and 3 (shared XOR mutable; no mutation while referenced), the C1 and C3
             provable-fragment bounds, and the lifetime-elision check on methods and interface
             signatures.
    When:    the analyzer pipeline's `check_references` pass (pipeline_definition, family
             references-ownership); tests/test_mutation_soundness.py.
    Expects: program: the analyzed Program, carrying `ref_returning_methods`, `modify_method_names`,
             `call_resolutions` and a verdict ledger, any of them possibly absent. index: the
             pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: the module globals `_program` and `_rule1_scope`; the verdict ledger:
             LIFETIME_ELISION_CLEAR per method, and the `=@` and receiver claims the walks vouch.
    Fails:   a source the symbolic-key walk cannot name is not tracked, and C3 skips a callee
             outside `program.classes`.
    Errors:  E6046, E6047, E6048, E6049, E6054 and E6055, each fatal, so the build fails; with no
             CES engine (the pass-unit harness), a ValueError naming the code.

    Every executable body is walked — METHOD, INIT, extra INIT, CONVERSIONS operator and CLEANUP —
    and each finding names its class's file: operators were never checked, and every finding named
    the merged program's file, empty on a multi-file module. Without
    `modify_method_names` (the pass-unit harness, `--single`) the mutator set is the
    `_MUTATING_METHODS` floor alone.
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
    # pass-unit harness / `--single` (no MODIFY name-set) → the floor alone.
    metadata_modify = getattr(program, "modify_method_names", None)
    modify_names = (
        frozenset(metadata_modify) | _MUTATING_METHODS if metadata_modify else _MUTATING_METHODS
    )
    index = index_for(program, index, source_file)
    _check_call_arg_aliasing(program, source_file, index)  # C3 (fragment bound)
    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP. Operators were never checked, and every finding named the merged
    # program's file, empty on a multi-file module, rather than the class's.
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
            # The positive branch.
            _ledger = getattr(program, "verdict_ledger", None)
            if _ledger is not None and _ledger.has_entry(owner):
                from compiler.analyze.acceptance.obligations import LIFETIME_ELISION_CLEAR
                from compiler.analyze.acceptance.proof import vouch

                vouch(program, owner, LIFETIME_ELISION_CLEAR, "reference_checker")

    # Interface method signatures get the same elision check.
    for iface in program.interfaces:
        for sig in iface.methods:
            _check_lifetime_elision_sig(sig, source_file)


# ── Rule 1: references don't outlive referent ────────────────────────


def _check_rule_1_method(body, init_params: set[str], source_file: str) -> None:
    """Does:    applies Rule 1 to one body: tracks each binding's scope depth and refuses an `=@`
             rebind whose source has a strictly narrower scope than the target reference.
    When:    check_references, for each executable body.
    Expects: body: the statement list. init_params: the names of the body's parameters, which live
             at method scope (depth 0). source_file: the file to report in.
    Returns: nothing.
    Mutates: the verdict ledger, through _walk_stmt.
    Fails:   never.
    Errors:  E6046, fatal, so the build fails; with no CES engine (the pass-unit harness), a
             ValueError naming the code.

    Variables declared inside nested blocks (IF / WHILE / FOR / MATCH arms) live at increasing
    depths, popped on block exit.
    """
    binding_depths: dict[str, int] = {p: 0 for p in init_params}
    _walk_scope(body, binding_depths, depth=0, source_file=source_file)


def _walk_scope(stmts, binding_depths: dict[str, int], depth: int, source_file: str) -> None:
    """Does:    walks a block at the given depth for Rule 1, then pops the bindings it declared.
    When:    _check_rule_1_method, _walk_stmt and _walk_pipe_body.
    Expects: stmts: the statement list, or None. binding_depths: name -> declaration depth. depth:
             this block's depth. source_file: the file to report in.
    Returns: nothing.
    Mutates: binding_depths: names declared here are added, then removed on exit.
    Fails:   does nothing for an empty block.
    Errors:  E6046, fatal, so the build fails; with no CES engine (the pass-unit harness), a
             ValueError naming the code.
    """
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
    """Does:    takes one Rule 1 step: records a new binding's depth, checks an `=@` rebind against
             its source's scope, or walks a nested block one level deeper.
    When:    _walk_scope, for each statement.
    Expects: stmt: a statement. binding_depths: name -> declaration depth. depth: the current depth.
             source_file: the file to report in. declared_here: the names this block has declared.
    Returns: nothing.
    Mutates: binding_depths and declared_here; the verdict ledger: REBIND_SOURCE_OUTLIVES on a
             VarDecl or AssignStmt `=@` whose source is judged to outlive it.
    Fails:   a chained `=@` target is left to other paths; a MultiAssignStmt `=@` is checked but
             vouches nothing.
    Errors:  E6046, fatal, so the build fails; with no CES engine (the pass-unit harness), a
             ValueError naming the code.

    An `=@` to a target this walk does not track (a parameter or a return slot) is judged only for a
    place rooted at SELF or anchored to one (_outlives_method). MATCH arms are walked through
    `when_clauses`. Every other block-bearing statement's blocks are derived from its fields, so
    WHEN IMPLEMENTS arms are reached and no field name is hand-listed.
    """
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
    # arms and (below) the CATCH / value-match WHEN clause bodies.
    # Every other block-bearing statement, its blocks derived from its fields.
    # The hand-listed fields this replaces missed WHEN IMPLEMENTS arms and named
    # `then_body`, `stmts` and `block`, which no node has.
    for block in statement_blocks(stmt):
        _walk_scope(block, binding_depths, depth + 1, source_file)


# The pipe calls whose condition encloses the statement being walked, innermost last.
_pipe_calls: list = []


def _walk_pipe_body(cond, body, binding_depths, depth, source_file) -> None:
    """Does:    walks a clause's body with its condition's pipe call in reach of `$=`.
    When:    _walk_stmt, for IF, ELIF and WHILE bodies.
    Expects: cond: the clause's condition. body: its statements. binding_depths, depth, source_file:
             as _walk_scope takes them.
    Returns: nothing.
    Mutates: the module's pipe-call stack: the condition is pushed for the walk and popped after,
             when it is a MethodCallExpr or an IndexExpr (`IF arr[i] THEN` is `at()`).
    Fails:   never.
    Errors:  E6046, fatal, so the build fails; with no CES engine (the pass-unit harness), a
             ValueError naming the code.
    """
    pushed = isinstance(cond, (MethodCallExpr, IndexExpr))  # `IF arr[i] THEN` is `at()`
    if pushed:
        _pipe_calls.append(cond)
    try:
        _walk_scope(body, binding_depths, depth, source_file)
    finally:
        if pushed:
            _pipe_calls.pop()


def _call_anchors_outlive(call, target_depth: int, binding_depths: dict) -> bool:
    """Does:    tells whether a REFERENCE a call returns outlives the target: it is anchored, by
             elision (E6049), to its receiver or a REFERENCE argument.
    When:    _check_rebind_scope, for a call source or the pipe call behind `$=`.
    Expects: call: the MethodCallExpr. target_depth: the target reference's depth. binding_depths:
             name -> declaration depth.
    Returns: True when every place it could be anchored to — the receiver (SELF for an implicit-self
             call) and each argument that is a place, limited to REFERENCE, MUTABLE REFERENCE and
             LOAD parameters when the resolved declaration's arity matches — is rooted at SELF or at
             a tracked binding no narrower than the target.
    Mutates: nothing.
    Fails:   returns False for a deeper or untracked root, which is not judged here (the verify
             phase's E3040 sees it).
    Errors:  never.
    """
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
    """Does:    tells whether the place `source` names outlives the method: rooted at SELF, at a
             REFERENCE parameter, or at a local REFERENCE every `=@` binding of which is itself such
             a place (`cursor =@ .head` … `cursor =@ cursor.next`).
    When:    _walk_stmt, for an `=@` to a target the walk does not track (a return slot).
    Expects: source: the `=@` source expression.
    Returns: True when anchored as above; for `$=` (a pipe slot), when the enclosing condition's
             pipe call is anchored.
    Mutates: nothing.
    Fails:   returns False outside a Rule 1 walk, for `$=` with no enclosing pipe call, and for a
             local that owns its value.
    Errors:  never.

    What a return slot may be bound to; E6048 owns whether the referent is
    kept alive while the reference is held.
    """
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
        """Does:    finds the root of a place: the object under every field read and index.
        When:    anchored.
        Expects: expr: a place expression.
        Returns: the root node (a SelfRef, VarRef, or anything else).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        root = expr.obj if isinstance(expr, IndexExpr) else expr
        while isinstance(root, (FieldAccess, IndexExpr)):
            root = root.obj
        return root

    def anchored(expr, seen) -> bool:
        """Does:    tells whether a place is rooted at SELF, at a REFERENCE parameter, or at a local
                 whose every binding is an `=@` to such a place.
        When:    _outlives_method and call_anchored; itself, for a local's bindings.
        Expects: expr: a place expression. seen: the local names already being judged.
        Returns: True when anchored; True for a name in `seen` (the loop's own step, judged by its
                 other bindings).
        Mutates: nothing.
        Fails:   returns False for a root that is not a name, or a local that owns its value, which
                 dies with the method.
        Errors:  never.
        """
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
        """Does:    tells whether a call's REFERENCE result outlives the method: anchored, by
                 elision (E6049), to its receiver or a REFERENCE argument, every one of which does.
        When:    _outlives_method, for the pipe call behind `$=`.
        Expects: call: a MethodCallExpr.
        Returns: True when every REFERENCE, MUTABLE REFERENCE or LOAD argument and the receiver is a
                 place that is anchored.
        Mutates: nothing.
        Fails:   returns False when the call has no recorded declaration or its arity does not
                 match.
        Errors:  never.
        """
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
    """Does:    judges an `=@` source's lifetime against the target reference's depth, and refuses a
             source declared in a strictly narrower scope.
    When:    _walk_stmt, for each `=@`.
    Expects: source: the `=@` source expression. target_depth: the target's depth (-1 for an
             untracked target). binding_depths: name -> declaration depth. source_file, line: where
             to report.
    Returns: True where it judged the lifetime and it holds: a tracked binding no narrower than the
             target, a place rooted at SELF (which outlives the method), an IDENTITY(T) static
             value, or a call or `$=` whose anchors outlive the target.
    Mutates: nothing.
    Fails:   returns False for a source it does not judge: an untracked binding, a root that is not
             a name, `$=` with no enclosing pipe call.
    Errors:  E6046 when the source, or the local a field or element of it hangs from, is
             narrower than the target; fatal, so the build fails; with no CES engine (the pass-unit
             harness), a ValueError naming the code.

    Rule 1's scope-mismatch case is specifically a VarRef source narrower than the target; other
    source forms are bounded by SELF or by method-result lifetimes handled elsewhere.
    """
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
        # A field or element of a local lives only as long as the local:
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
    """Does:    vouches one of the `=@` source claims this checker judges.
    When:    _walk_stmt (REBIND_SOURCE_OUTLIVES) and _step_rule2 (REBIND_SOURCE_NOT_A_REFERENCE).
    Expects: stmt: the VarDecl or AssignStmt. claim: the obligation's name.
    Returns: nothing.
    Mutates: the verdict ledger: one discharge.
    Fails:   does nothing when no ledger is open, or the statement has no entry or does not owe the
             claim.
    Errors:  never.
    """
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
# live references. This is only the BASELINE — the
# real mutator set is the metadata-derived MODIFY name-set computed by
# `analyzer._collect_modify_method_names` (program + deps + kernel baseline)
# and threaded in via `_RefCtx.modify_names`. This list is retained as the
# floor for contexts that never ran analyze/module_checks.analyze_module (the pass-unit
# harness, `--single` mode), where `program.modify_method_names` is absent.
#
# MOVED to `compiler/common/mutation.py`: `verify/loan_flow.py` now needs the
# same floor to fire on a mutation of a RETAINED borrow, and `verify/` has zero
# imports from `analyze/`. Two copies of a name list is a shape where
# one side goes stale, silently. Alias kept so this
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
        """Does:    bundles the per-call facts the Rule 2 / 3 walk reads.
        When:    check_references, once per executable body.
        Expects: source_file: the file to report in. ref_returning: the REFERENCE-returning method
                 names, or None. modify_names: the effective mutator names, or None for
                 the `_MUTATING_METHODS` floor.
        Returns: nothing.
        Mutates: self.
        Fails:   never.
        Errors:  never.
        """
        self.source_file = source_file
        self.ref_returning = ref_returning
        self.modify_names = modify_names or _MUTATING_METHODS


def _check_rule_2_method(body, params, ctx: "_RefCtx") -> None:
    """Does:    applies Rules 2 and 3 to one body: tracks each source's live reference holders,
             refuses an `=@` that breaks shared-XOR-mutable, and refuses a mutation of a referenced
             source.
    When:    check_references, for each executable body.
    Expects: body: the statement list. params: the body's Param nodes (a bare string is skipped).
             ctx: the _RefCtx.
    Returns: nothing.
    Mutates: the verdict ledger, through the walk.
    Fails:   never.
    Errors:  E6047, E6048 and E6054, each fatal, so the build fails; with no CES engine (the
             pass-unit harness), a ValueError naming the code.

    `ref_state[source_key]` maps each binding name to its kind ("ref" or "mut"); `bindings[name]`
    records (source_key, kind, depth) so a rebind or scope exit can remove the binding from its old
    source. Reference parameters are seeded into `bindings` only, as `param:<name>`, so an `=@`
    whose source is one is recognised as a chain (C1) without touching shared-XOR-mutable.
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
    """Does:    reports a hard reference diagnostic and stops the pass.
    When:    _check_no_ref_chain (E6054) and _check_call_arg_aliasing (E6055).
    Expects: code: the diagnostic number. source_file, line: where to report. msg: the message when
             no engine is active. at: the node to span, or None.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E<code>, fatal, so the build fails; with no CES engine (the pass-unit harness), a
             ValueError naming the code.
    """
    if ces._ces:
        ces._ces.report_fatal(code, source_file, line, at=at)
    raise ValueError(f"line {line}: {msg} See E{code}.")


def _check_no_ref_chain(source, bindings, source_file: str, line: int) -> None:
    """Does:    refuses an `=@` whose source is itself a REFERENCE binding: a reference-to-reference
             chain gives one referent two keys the symbolic-key prover cannot relate (C1).
    When:    _step_rule2, for a VarDecl or AssignStmt `=@`.
    Expects: source: the `=@` source. bindings: the walk's reference bindings, reference parameters
             included. source_file, line: where to report.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing unless the source is a VarRef naming a binding.
    Errors:  E6054, fatal, so the build fails; with no CES engine (the pass-unit harness), a
             ValueError naming the code.
    """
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


def _check_call_arg_aliasing(program, source_file: str, index=None) -> None:
    """Does:    refuses a call that passes two OVERLAPPING places where at least one parameter is
             MUTABLE REFERENCE: the same place twice, or a place and a place inside it (`h` with
             `h.child`). Shared-XOR-mutable (E6047) carried across the call boundary (C3, #712).
    When:    check_references, before the per-body walks.
    Expects: program: the Program. source_file: the fallback file. index: the node index, or None to
             build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing without resolved expression types; skips a call whose receiver's class is
             not one of `program.classes` (cross-module callees, the documented residual) or whose
             arguments have no source key.
    Errors:  E6055, fatal, so the build fails; with no CES engine (the pass-unit harness), a
             ValueError naming the code.

    Sound only where the callee is resolvable: the receiver's type comes from the resolved types, so
    the right overload is picked. Every call in every executable body is checked, CLEANUP and
    CONVERSIONS operators included.

    Two REFERENCE arguments may alias freely; a VALUE argument is a copy and takes no part. Until
    #712 only two MUTABLE REFERENCE arguments naming the identical key were compared, so
    `poke(h, h)` at (REFERENCE, MUTABLE REFERENCE) and `poke(h, h.child)` at two MUTABLE
    REFERENCEs both compiled and read freed memory once the callee replaced `h.child`.
    """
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
    # included.
    index = index_for(program, index, source_file)
    for entry, _owner, _cls in owned(index, "MethodCallExpr"):
        call = entry.node
        recv_t = resolved_of(expr_types, call.obj) if call.obj is not None else None
        cls = head_name(recv_t)
        kinds = sigtab.get(cls, {}).get(call.method)
        if kinds is None:
            continue
        # (key, kind, arg) for every argument at a REFERENCE parameter of either kind.
        placed: list = []
        for i, arg in enumerate(call.args or []):
            if i < len(kinds) and kinds[i] in (_REF_MUT, _REF_IMMUT):
                key = _source_key(arg, ref_returning)
                if key is not None:
                    placed.append((key, kinds[i], arg))
        for j, (key_b, kind_b, arg_b) in enumerate(placed):
            for key_a, kind_a, _arg_a in placed[:j]:
                if _REF_MUT not in (kind_a, kind_b) or not _places_overlap(key_a, key_b):
                    continue
                line = getattr(arg_b, "line", 0) or getattr(call, "line", 0) or 0
                _fire(
                    6055,
                    entry.source_file or source_file,
                    line,
                    f"the places '{key_a}' and '{key_b}' overlap and one is passed to a MUTABLE "
                    f"REFERENCE parameter of `{call.method}` — call-argument aliasing is "
                    f"outside the provable fragment (C3); pass distinct places.",
                    at=arg_b,
                )


def _places_overlap(a: str, b: str) -> bool:
    """Does:    tests whether two place keys name overlapping storage: the same place, or one a
             place inside the other.
    When:    _check_call_arg_aliasing, for each pair of REFERENCE arguments.
    Expects: a, b: keys from _source_key (`var:h`, `var:h.child`, `self.f[#0]`, `var:h->m()`).
    Returns: True when they are equal or one extends the other at a path boundary (`.`, `[` or
             `->`); False otherwise, so `var:h` and `var:hx` are disjoint.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if a == b:
        return True
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return long_.startswith(short) and long_[len(short)] in ".[-"


def _walk_rule2(stmts, bindings, ref_state, depth: int, ctx: "_RefCtx") -> None:
    """Does:    walks a block for Rules 2 and 3, then drops the bindings it declared from both
             tables.
    When:    _check_rule_2_method, _walk_with_snapshot, _walk_loop_fixpoint and _walk_try.
    Expects: stmts: the statement list, or None. bindings, ref_state: the walk's tables. depth: this
             block's depth. ctx: the _RefCtx.
    Returns: nothing.
    Mutates: bindings and ref_state.
    Fails:   does nothing for an empty block.
    Errors:  E6047, E6048 and E6054, each fatal, so the build fails; with no CES engine (the
             pass-unit harness), a ValueError naming the code.
    """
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
    """Does:    takes one Rules 2 / 3 step: checks the statement for a mutation of a referenced
             source, then registers an `=@` reference, rebinds one, or walks a nested block.
    When:    _walk_rule2, for each statement.
    Expects: stmt: a statement. bindings, ref_state: the walk's tables. depth: the current depth.
             ctx: the _RefCtx. declared_here: the names this block has declared.
    Returns: nothing.
    Mutates: bindings, ref_state and declared_here; the verdict ledger:
             REBIND_SOURCE_NOT_A_REFERENCE on a VarDecl or AssignStmt `=@`, and
             RECEIVER_NOT_BORROWED through _check_rule_3.
    Fails:   a source with no symbolic key is not tracked; a rebound name whose new source has none
             is dropped from the tables; a chained `=@` target is skipped.
    Errors:  E6047, E6048 and E6054, each fatal, so the build fails; with no CES engine (the
             pass-unit harness), a ValueError naming the code.

    Branches (IF, MATCH, and every other block-bearing statement) are walked with a saved snapshot;
    a TRY goes through _walk_try and a loop through _walk_loop_fixpoint. An AssignStmt rebind keeps
    the binding's old kind.
    """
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
    # value-match NONE/DEFAULT arms, CATCH / value-match WHEN clause bodies and
    # WHEN IMPLEMENTS arms: every block-bearing statement, its blocks derived
    # from its fields.
    for block in statement_blocks(stmt):
        _walk_with_snapshot(block, bindings, ref_state, depth + 1, ctx)


def _walk_with_snapshot(stmts, bindings, ref_state, depth: int, ctx: "_RefCtx") -> None:
    """Does:    walks a branch with a saved snapshot of the state, so the branch's reference
             acquisitions do not leak past its end.
    When:    _step_rule2, for IF, ELIF, ELSE, MATCH arms and every other block; _walk_try, for CATCH
             and FINALLY.
    Expects: stmts: the branch's statements. bindings, ref_state: the walk's tables. depth: the
             branch's depth. ctx: the _RefCtx.
    Returns: nothing.
    Mutates: bindings and ref_state: changed by the walk, then put back to the snapshot.
    Fails:   never.
    Errors:  E6047, E6048 and E6054, each fatal, so the build fails; with no CES engine (the
             pass-unit harness), a ValueError naming the code.
    """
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
    """Does:    snapshots the borrow state in hashable form, to detect when a loop body's walk
             reaches a fixpoint.
    When:    _walk_loop_fixpoint, before and after each walk.
    Expects: bindings: name -> (source, kind, depth). ref_state: source -> {name: kind}.
    Returns: a pair of frozensets.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    b = frozenset(bindings.items())
    r = frozenset((k, frozenset(slot.items())) for k, slot in ref_state.items())
    return (b, r)


# Recall-safety bound: if the body state hasn't stabilized after this many
# walks, stop re-walking (post-loop restores entry regardless, so this only
# bounds how many cross-iteration walks we attempt — never a false positive).
_LOOP_FIXPOINT_CAP = 8


def _walk_loop_fixpoint(stmts, bindings, ref_state, depth: int, ctx: "_RefCtx") -> None:
    """Does:    walks a loop body to a fixpoint instead of once from the pre-loop state,
             then restores the pre-loop state.
    When:    _step_rule2, for every loop statement.
    Expects: stmts: the loop body. bindings, ref_state: the walk's tables. depth: the body's depth.
             ctx: the _RefCtx.
    Returns: nothing.
    Mutates: bindings and ref_state: changed by the walks, then restored to the pre-loop state.
    Fails:   stops re-walking after _LOOP_FIXPOINT_CAP walks; that bounds the walks and never causes
             a false positive.
    Errors:  E6047, E6048 and E6054, each fatal, so the build fails; with no CES engine (the
             pass-unit harness), a ValueError naming the code.

    `_walk_rule2` drops body-scoped bindings at block exit, so a re-walk carries only references
    DECLARED OUTSIDE the loop and REBOUND inside (MessageBroker's `cursor =@ cursor.next`).
    Re-walking with those carried makes a mutation at the top of the body — which would hit the
    rebound reference on the *next* iteration — visible. MessageBroker converges in 2 walks once the
    rebound source key reproduces. Post-loop state is the pre-loop state (the loop may run 0 times);
    propagating an outer-ref rebind PAST the loop (the 0-vs-N-iteration merge) is a documented
    residual, kept out to preserve precision=1.0 — the same conservative stance as C4.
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
    """Does:    unions another borrow state into this one: a reference live on a source in either
             state is live in the result.
    When:    _walk_try, modelling a handler reached from several predecessors.
    Expects: bindings, ref_state: the state to merge into. other_b, other_s: the state to
             merge from.
    Returns: nothing.
    Mutates: bindings and ref_state: entries from the other state are added where absent.
    Fails:   never.
    Errors:  never.
    """
    for src_key, slot in other_s.items():
        dst = ref_state.setdefault(src_key, {})
        for name, kind in slot.items():
            dst.setdefault(name, kind)
    for name, info in other_b.items():
        bindings.setdefault(name, info)


def _walk_try(stmt, bindings, ref_state, depth: int, ctx: "_RefCtx") -> None:
    """Does:    walks a TRY with its exceptional edges: the body from the pre-TRY
             state, then each CATCH and FINALLY against that state merged with the pre-TRY one, then
             restores the pre-TRY state.
    When:    _step_rule2, for a TryStmt.
    Expects: stmt: the TryStmt. bindings, ref_state: the walk's tables. depth: the current depth.
             ctx: the _RefCtx.
    Returns: nothing.
    Mutates: bindings and ref_state: changed by the walks, then restored to the pre-TRY state.
    Fails:   never.
    Errors:  E6047, E6048 and E6054, each fatal, so the build fails; with no CES engine (the
             pass-unit harness), a ValueError naming the code.

    A CATCH / FINALLY block is reached not only from the normal end of the TRY body but from the
    EXCEPTIONAL edge out of any potentially-throwing statement inside it (cfg.py
    `EDGE_EXCEPTIONAL`), so a reference DECLARED OUTSIDE the TRY and REBOUND inside it — before a
    throw — is live on its rebound source along that edge. When nothing is rebound (the entire
    current corpus — no `=@` inside any TRY body) the merge is a no-op. Known imprecision (no silent
    limit): the merge treats *every* TRY-body statement as a potential throw point, so a rebound
    reference is modelled as live on its original source too, even when the rebind precedes every
    throwing statement. This is sound (it can only over-reject, never miss) and is invisible on the
    current corpus; the throw-point-aware version is deferred to the Step-2 IR, where the borrow
    walk is reformulated as CFG dataflow.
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
    """Does:    enforces shared-XOR-mutable against the current holders of `src_key`, then registers
             the new binding.
    When:    _step_rule2, for each `=@` reference with a source key.
    Expects: name: the new binding. new_kind: "ref" or "mut". src_key: the source's symbolic key.
             ref_state: source -> {name: kind}. source_file, line: where to report. at: the new
             reference's source expression, or None.
    Returns: nothing.
    Mutates: ref_state: the binding is added under its source.
    Fails:   never.
    Errors:  E6047 (mutable_while_mutable, mutable_while_shared or shared_while_mutable), fatal, so
             the build fails; with no CES engine (the pass-unit harness), a ValueError naming the
             code.
    """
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
    """Does:    reports a shared-XOR-mutable violation, naming the references still alive over the
             same source.
    When:    _check_xor_and_register.
    Expects: source_file, line: where to report. src_key: the source's key. others: the other
             holders, name -> kind. new_kind: the new reference's kind. situation: the E6047
             situation. at: the new reference's SOURCE expression, or None.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E6047, fatal, so the build fails; with no CES engine (the pass-unit harness), a
             ValueError naming the code.

    `at` carries the file and the span. Without it the report read `at :14:0` — no file (a module
    build's program-level source_file is empty) and no column.
    """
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
    """Does:    reads a type's reference shape.
    When:    _check_rule_2_method, _check_call_arg_aliasing and _step_rule2.
    Expects: typeref: a TypeRef, or None.
    Returns: "mut" for MUTABLE REFERENCE, "ref" for REFERENCE; None otherwise.
    Mutates: nothing.
    Fails:   returns None for None or a non-reference type.
    Errors:  never.
    """
    if typeref is None:
        return None
    if getattr(typeref, "is_mutable_reference", False):
        return _REF_MUT
    if getattr(typeref, "is_reference", False):
        return _REF_IMMUT
    return None


def _source_key(expr, ref_returning: set | None = None) -> str | None:
    """Does:    derives a string key identifying the storage a source names.
    When:    _step_rule2, _check_call_arg_aliasing, _check_rule_3 and _check_buried_mutations;
             itself, for a base; tests/test_b1_source_key.py.
    Expects: expr: an expression. ref_returning: the REFERENCE-returning method names, or None.
    Returns: `var:<name>` for a local or parameter; `self`; `self.f.g…` or `var:<name>.f.g…` for a
             field chain; `<base>[#<n>]` for a constant-index subscript; `<recv>-><m>()` for a
             no-arg call of a REFERENCE-returning method. None when the source is not
             statically pinned.
    Mutates: nothing.
    Fails:   returns None for any other shape.
    Errors:  never.

    A DYNAMIC index (`coll[i]`, `coll[.cursor]`, `coll[.len-1]`) stays None — that is the C4 case,
    bounded by iterator-locking and left open until `noalias` is emitted, never tracked here. That
    is what keeps the kernel's `Array.swap`, which holds two refs `=@ .data[i]`/`=@ .data[j]` over
    a mutation, from being falsely rejected. Same receiver + same ref-returning method + no args
    means the same receiver-owned storage, so the call key is a sound identity; without the
    `ref_returning` set, or for a non-ref-returning or arg-bearing call, the source stays None.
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
    """Does:    applies Rule 3 at a statement: refuses a mutation of a source that has live
             references.
    When:    _step_rule2, before anything else in each step.
    Expects: stmt: a statement. ref_state: source -> {name: kind}. ctx: the _RefCtx.
    Returns: nothing.
    Mutates: the verdict ledger: RECEIVER_NOT_BORROWED for a statement call whose receiver it can
             name and no live reference holds, and through _check_buried_mutations.
    Fails:   does nothing for an `=@` (a rebind does not mutate the source) or a chained assignment.
    Errors:  E6048 (assignment, mutator_call) for `s = …` / `s := …` on a tracked source, a
             statement call `s->m(…)` whose name is in ctx.modify_names, and a mutating call buried
             in an expression; fatal, so the build fails; with no CES engine (the pass-unit
             harness), a ValueError naming the code.

    Mutators are matched by name, from `ctx.modify_names`: the metadata-derived MODIFY set (program
    + deps + kernel baseline), so a `.ev`-declared MODIFY method is recognised
    without being enumerated. Out of scope (deferred): receiver-class-aware dispatch for the
    statement call (a same-named non-MODIFY method on a different class also matches; acceptable
    since the receiver identity is pinned by source key), and field writes that overwrite a tracked
    source's storage. A mutation buried inside an expression — an IF / WHILE condition, a RETURN
    value, an initializer, an argument — is checked too.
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
                # The positive branch: a receiver this rule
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


# The program under analysis, for the proof a call vouches.
_program = None


def _vouch_not_borrowed(call) -> None:
    """Does:    vouches that no live reference holds a call's receiver.
    When:    _check_rule_3 and _check_buried_mutations, in their positive branches.
    Expects: call: a MethodCallExpr.
    Returns: nothing.
    Mutates: the verdict ledger: RECEIVER_NOT_BORROWED.
    Fails:   does nothing when no ledger is open, or the call has no entry or does not owe the
             claim.
    Errors:  never.
    """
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
    """Does:    lists the expressions a statement evaluates in place, for the buried-mutation check.
    When:    _check_buried_mutations.
    Expects: stmt: a statement.
    Returns: an ExprStmt's call receiver and arguments (the call it IS is the statement arm's), or
             its expression; IF / ELIF and WHILE conditions; a VarDecl initializer; an assignment's
             or RETURN's value; an indexed assignment's value and index; a multi-assignment's right
             side. Empty for an `=@` (its source is not evaluated) and any other statement.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    yields every method call inside an expression, at any depth, outer ones first.
    When:    _check_buried_mutations.
    Expects: expr: an expression, a list or tuple, or anything else.
    Returns: a generator of MethodCallExpr nodes.
    Mutates: nothing.
    Fails:   yields nothing for a non-dataclass; a lambda body is not entered.
    Errors:  never.
    """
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
    """Does:    tells whether a buried call mutates its receiver: the first half of
             _mutation_verdict.
    When:    no caller in the compiler or its tests.
    Expects: call: a MethodCallExpr.
    Returns: True when the call mutates its receiver, as _mutation_verdict judges it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Asked of the receiver's own class: a MODIFY method of that name there (the statement arm matches
    names alone, and a buried `arr->size()` would match `File.size()`, which is MODIFY). A receiver
    whose class does not resolve falls back to the structural mutators.
    """
    mutates, _known = _mutation_verdict(call)
    return mutates


def _mutation_verdict(call) -> "tuple[bool, bool]":
    """Does:    judges whether a call mutates its receiver, and whether that answer is known.
    When:    _check_buried_mutations, for each buried call; _mutates.
    Expects: call: a MethodCallExpr.
    Returns: (mutates, known): from the recorded declaration's `is_modify` when the call resolved to
             a method (inherited, or through T's qualifier); else from the receiver's class,
             interface (a lens) or primitive backing class; known is False when the answer falls
             back to the `_MUTATING_METHODS` name list.
    Mutates: nothing.
    Fails:   falls back to the name list when the receiver's class does not resolve or does not
             declare the method.
    Errors:  never.
    """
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
    """Does:    refuses a mutating call, buried in a statement's expressions, on a source that has
             live references.
    When:    _check_rule_3, first.
    Expects: stmt: a statement. ref_state: source -> {name: kind}. ctx: the _RefCtx.
    Returns: nothing.
    Mutates: the verdict ledger: RECEIVER_NOT_BORROWED for a call known not to mutate, or a mutating
             call whose receiver it names and no live reference holds.
    Fails:   a call whose receiver has no source key is not judged.
    Errors:  E6048 (mutator_call), fatal, so the build fails; with no CES engine (the pass-unit
             harness), a ValueError naming the code.
    """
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
    """Does:    reports a mutate-while-referenced violation.
    When:    _check_rule_3 and _check_buried_mutations.
    Expects: source_file, line: where to report. src_key: the source's key. holders: its live
             references. mutation: how it is mutated, for the message. situation: the E6048
             situation.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E6048, fatal, so the build fails; with no CES engine (the pass-unit harness), a
             ValueError naming the code.
    """
    if ces._ces:
        ces._ces.report_fatal(6048, source_file, line, 0, situation=situation)
    raise ValueError(
        f"line {line}: rule-3 violation — mutating source '{src_key}' "
        f"via {mutation} while reference(s) of it are alive "
        f"({holders!r}). See E6048."
    )


# ── lifetime elision ────────────────────────────────────────────────────


def _check_lifetime_elision(c, method, source_file: str) -> None:
    """Does:    refuses a concrete method whose signature is ambiguous under V1 elision: it returns
             a reference and has two or more reference parameters.
    When:    check_references, for each method body.
    Expects: c: the owning class (unused). method: the MethodDecl. source_file: the file to report
             in.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an unambiguous signature.
    Errors:  E6049, fatal, so the build fails; with no CES engine (the pass-unit harness), a
             ValueError naming the code.

    The class receiver is an implicit single-reference input: with 0 explicit reference parameters
    elision picks the receiver, with 1 it picks that parameter; 2 or more are ambiguous. V1 has no
    explicit lifetime annotations; the developer restructures.
    """
    _check_lifetime_elision_sig(method, source_file)


def _check_lifetime_elision_sig(sig, source_file: str) -> None:
    """Does:    applies the elision check to a method or interface signature.
    When:    _check_lifetime_elision; check_references, for every interface method signature.
    Expects: sig: a MethodDecl or MethodSig. source_file: the file to report in.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no return slot is a reference (a pipe return's extra slots count) or
             fewer than two parameters are references.
    Errors:  E6049, fatal, so the build fails; with no CES engine (the pass-unit harness), a
             ValueError naming the code.
    """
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
