# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/loop_elision.py — automatic check elision (I.F.ii(a.iii), I.H).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Proves, automatically and everywhere, that specific runtime safety checks
#   cannot fire — and annotates the AST so build_ir/the emitter drop them.
#   Nothing is elided that is not PROVEN unnecessary; a failed proof simply
#   leaves the check in place.
#
#   WHY IT EXISTS. Measured across seven loop shapes. The cost of the
#   overflow guarantee is REAL and shape-dependent — Rust with
#   `-C overflow-checks=on` pays 1.8x (gather) to 7.3x (in-place write) over C on
#   the same loops, so parity with C was never the target and any plan that used
#   C as the benchmark was measuring against a language offering neither
#   guarantee. What IS recoverable is the gap to that checked peer, and the
#   mechanism is structural: EVERY check emits a branch to a `noreturn` block —
#   an extra loop exit edge. A loop with more than one exit is not a simple
#   counted loop, so rotation, unrolling and branchless forms are all blocked.
#   The cost is STRUCTURAL, not per-operation: individually a bounds check costs
#   ~8% on a read, but a loop only becomes optimizable when the LAST check goes.
#   That is why partial elision measures ~15% — and why the ceiling is set by
#   whichever check is IRREDUCIBLE, not by zero. In `sum += a[i]*b[i]` the
#   multiply of two unconstrained int32s can genuinely overflow, so its check
#   can never be proven away, and both Envzn and Rust-with-checks pay for it.
#
#   CONTRAST WITH `hotloop_diagnostics.py`. That pass proves the SAME class of
#   fact, but for an explicit `HOTLOOP` the developer wrote. Neither rejects
#   (HOTLOOP is a suggestion, not an error): an unproven
#   HOTLOOP keeps its checks and comes back here as an unannotated loop.
#   This pass is automatic and so never rejects either: unprovable is the common
#   case, not a defect. The two must never disagree about a shared fact, so the
#   shared primitives live in one place and this pass yields to the other:
#
#       loop_elision SKIPS any loop with `hot=True` (hotloop owns it) and never
#       touches an IndexExpr already marked `unchecked`.
#
#   MAXIMALLY CONSERVATIVE, for the same reason hotloop is: a wrong ACCEPT is a
#   memory-safety hole or a missed overflow PANIC; an over-reject only leaves a
#   check standing.
#
# ── Status: LIVE, ON by default ──────────────────────────────────────────────
#   A1  — the induction-variable increment `i = i + 1` under a `WHILE i < n`
#         guard. Restricted to `<`: `<=` only gives `i <= n <= T.max`, so `i + 1`
#         genuinely can overflow and must still PANIC.
#   A3-ACC — the loop accumulator `total = total + E`, proven against the PRODUCT
#         of every enclosing loop's trip bound. Using only the immediate loop's
#         bound was an early version of this pass and it was UNSOUND: it proved
#         a nested `sum` elidable at N=2^31 when the true count was rows*cols.
#         The SAME error, one axis over: an accumulator written at
#         SEVERAL sites in one body had one site proven and a node picked by NAME
#         stamped, so a bound computed for `+1` could discharge onto the node
#         adding `+4` (DateTime advances `i` at eight sites, addends 4/3/2/…/1).
#         Both are now over-approximated the same way — PRODUCT across enclosing
#         loops, SUM across sites in one body — and every site is stamped or none
#         is. GOVERNING RULE, and the lesson of both: an analysis
#         that licenses REMOVING a check must fail CLOSED. Absence of evidence
#         (a block the walk never entered, a site the proof never covered) is
#         never evidence of absence.
#   A2-read — the per-iteration BOUNDS check on a read subscript `arr[c + i]`,
#         replaced by one range check before the loop. The same proof HOTLOOP
#         performs, run on loops nobody annotated, narrowed by the three
#         differences documented at `_rule_a2_read` — chiefly that an up-front
#         check is EAGER, so the body must be straight-line and exit-free or a
#         loop that would have stopped short now panics at the top.
#   A2-nd-coord — a read `a[c0, …]` inside `FOR (c0, …) IN a`, in range by
#         construction (`_rule_a2_nd_coord`).
#   A4  — the insertion-sort shift's dominated writes (`_rule_a4_dominated_writes`).
#   A5  — the naive substring scan's window reads (`_rule_window_scan`).
#   C3-fill — a counted loop filling a fresh `CREATE(n)` array writes slot `i`
#         and sets the length once (`_rule_c3_fill`; kill switch `EV_LOOP_FILL=0`).
#
#   Evidence for the default: `run_elision_verify.sh` rebuilds the benchmark
#   corpus with every elided check REINSTATED and counts how many would have
#   fired — 563,529,586 operations verified, 0 violations, across 77 targets.
#   The same harness reports 23 violations on a deliberately-unsound control, so
#   it is known to be capable of failing.
#
#   `EV_LOOP_ELISION=0` forces every check back on, build-wide, with no rebuild.
# ─────────────────────────────────────────────────────────────────────────────
"""Automatic overflow/bounds check elision — proven only, never rejecting."""

from __future__ import annotations

import dataclasses as _dc
import os

from compiler.common.ast_nodes import (
    WhileStmt,
    ForStmt,
    AssignStmt,
    BinaryExpr,
    VarRef,
    VarDecl,
    MultiIndexExpr,
    IndexExpr,
    IndexedAssignStmt,
    SelfAssignStmt,
    FieldAccess,
    MultiAssignStmt,
    UnaryExpr,
    IntLit,
    MethodCallExpr,
    NdForEachStmt,
)
from compiler.common.spans import stamp_like
from compiler.analyze.int_range import declared_width_bounds, width_bounds, const_int, value_range
from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.type_reading import array_dims, is_dynamic_array, is_fixed_array, is_ndarray

# THE nested-block walk for this module. It is hotloop's GENERIC,
# dataclass-field-driven one — not an attribute-name list. This module used to
# carry its own name-list copy, and four of its nine names (`then_body`,
# `block`, `branches`, `clauses`, `recovers`) existed on no AST node, so it
# never descended into an IF-THEN body, an ELIF, a MATCH arm, or a RECOVER —
# while it DID descend into `else_body`. Two consumers here prove a NEGATIVE
# (`_only_increment_writes`, `_only_accumulate_writes`) and return True when
# they fail to look, so a write hidden in an IF-THEN body silently licensed an
# A2 bounds-check elision and an overflow-check drop. `_rule_a2_read` already
# imported this generic walk for exactly that reason; the other six call sites
# did not. There must be ONE walk per module.
from compiler.analyze.control_flow_scope import executable_bodies, index_for
from compiler.analyze.hotloop_diagnostics import _stmt_child_blocks

# Master switch — ON by default.
#
# `EV_LOOP_ELISION=0` is the KILL SWITCH: it forces every check back on for the
# whole build, with no rebuild of the compiler, no promote, and no waiting. It
# exists because the failure mode here is silent — a wrong proof does not crash
# or warn, it just stops panicking on an overflow that should have panicked — so
# the escape hatch has to be reachable the moment something looks wrong, not
# after a fix round-trips through DEV.
#
# The proof itself is guarded by `run_elision_verify.sh`, which rebuilds the
# corpus with every elided check REINSTATED and counts how many would have
# fired. Zero across 563M operations is what justified this default; a non-zero
# count means set this to 0 and come find me.
_ENABLED = os.environ.get("EV_LOOP_ELISION", "1") != "0"
# Explain each proof outcome on stderr. Off by default: the automatic pass is
# silent on failure by design.
_REPORT = os.environ.get("EV_LOOP_ELISION_REPORT", "") == "1"
# Survey mode: tally A2 (bounds-elision) CANDIDATES without stamping anything.
# Answers "how much would automatic bounds elision actually reach?" over a real
# corpus, using the compiler's own AST rather than a regex over source — which
# is what made the first estimate useless (it could only name a FOR loop's
# variable, so every WHILE-heavy module counted zero).
_SURVEY = os.environ.get("EV_LOOP_ELISION_SURVEY", "") == "1"
# A3 census: site-count + addend spread per accumulator. This is how
# the multi-site population was measured — 808 accumulator records across
# kernel + smokes + benchmarks + modules, 803 of them single-site. Keep it:
# the site count is the precondition the A3 proof now depends on, and a
# regression there is invisible to every other gate.
_A3_CENSUS = os.environ.get("EV_A3_CENSUS", "") == "1"
# C3-fill's own kill switch (`EV_LOOP_FILL=0`). Separate from EV_LOOP_ELISION so
# a before/after census can be taken on ONE compiler tree: the rule's whole
# effect is the difference between a run with it and a run without it.
_FILL_ENABLED = os.environ.get("EV_LOOP_FILL", "1") != "0"


def elide_loops(program, src: str | None = None, index=None) -> None:
    """Does:    walks every executable body and stamps each check it can prove unnecessary: the A1,
             A2, A3, A4, A5 (window) and C3-fill rules.
    When:    the analyzer pipeline's loop-elision pass (pipeline_definition);
             tests/test_proven_at_elision.py and tests/test_performance_family_reach.py.
    Expects: program: the analyzed Program, carrying `expr_types`. src: the source file (unused).
             index: the pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: the AST: `unchecked` on proven subscripts and additions, `hoist_plan` / `nd_hoist_plan`
             / `hoist_start` / `hoist_bound` and `fill_plan` / `fill_index` on loops and writes;
             stderr under the report, survey and census switches.
    Fails:   does nothing under EV_LOOP_ELISION=0 or when the program has no expression types
             (without them nothing is provable); what a rule cannot prove keeps its check.
    Errors:  never: the pass never rejects.

    Scope is `control_flow_scope.executable_bodies` — METHOD, INIT, extra INIT,
    CONVERSIONS operator and CLEANUP; operators and
    CLEANUP were never offered to the rules. The rules are unchanged: what they
    cannot prove keeps its check.

    Precondition A: only PLAIN LOCAL SCALARS declared in the body are candidate accumulators, so
    aliasing never needs an analysis.
    """
    if not _ENABLED:
        return
    # AST nodes do NOT carry `.type` — it lives in this nid-keyed side table
    # (ast_nodes.type_by_nid). Without it nothing is provable, so bail rather
    # than silently proving nothing.
    if getattr(program, "expr_types", None) is None:
        return
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    types = resolved_table(program, index)
    for _owner, _c, body in executable_bodies(index):
        # Precondition A: only PLAIN LOCAL SCALARS declared in this body are
        # candidate accumulators. Fields, params, REFERENCE binds and captures
        # are excluded by construction — which is what makes the aliasing
        # question disappear rather than need an analysis.
        ctx = {d.name: d for d in _local_scalar_decls(body)}
        _walk_stmts(body, types, ctx, 1)


def _walk_stmts(stmts, types, ctx=None, n_enclosing: int = 1) -> None:
    # A4 proves WRITES from a shape spanning several statements of one block, so it
    # runs on the block, not on one statement.
    """Does:    applies the rules to one block and, recursively, to every nested block, multiplying
             the trip bound on entering a loop.
    When:    elide_loops, for each body; itself, for nested blocks.
    Expects: stmts: the block's statements. types: the resolved expression types. ctx: accumulator
             name -> its local declaration, or None. n_enclosing: the product of the enclosing
             loops' trip bounds.
    Returns: nothing.
    Mutates: the AST, through the rules.
    Fails:   a `hot` loop whose HOTLOOP proof held is left to hotloop_diagnostics (C3-fill still
             runs on it, since hotloop never claims a write).
    Errors:  never.

    A4 and the window scan prove from a shape spanning several statements, so they run on the whole
    block first. An unproven HOTLOOP is exactly an unannotated loop (HOTLOOP is a
    suggestion): annotating a loop must never make it slower than not annotating it.
    """
    _rule_a4_dominated_writes(stmts, types)
    _rule_window_scan(stmts, types)
    for k, s in enumerate(stmts):
        # A `hot` loop belongs to hotloop_diagnostics — never double-prove it,
        # and never contradict it. UNLESS its proof failed: HOTLOOP is a
        # suggestion, so an unproven one is exactly an unannotated
        # loop, and the automatic rules may still elide what THEY can prove —
        # annotating a loop must never make it slower than not annotating it.
        if not getattr(s, "hot", False) or getattr(s, "hotloop_unproven", False):
            # `stmts[:k]` — the statements BEFORE this one in its own block, where
            # D2(a′) looks for the local that cached an array's length.
            _apply_rules(s, types, ctx, n_enclosing, stmts[:k])
        # C3-fill runs on a HOTLOOP too: it proves a WRITE, which hotloop never
        # claims, so the two cannot disagree about it.
        _rule_c3_fill(s, stmts[:k])
        # Entering a loop MULTIPLIES the trip bound for everything inside it: an
        # accumulate in an inner loop runs (outer x inner) times, not (inner).
        inner_n = n_enclosing * _trip_bound(s, types)
        for block in _stmt_child_blocks(s):
            _walk_stmts(block, types, ctx, inner_n)


def _apply_rules(s, types, ctx=None, n_enclosing: int = 1, prev=()) -> None:
    """Does:    dispatches the rules registered for one statement: the A2 survey, A1 and A3 on a
             WHILE, A1c on a C-style FOR, A2-nd-coord on an N-D FOR-IN, then A2-read.
    When:    _walk_stmts, for each statement not owned by a proven HOTLOOP.
    Expects: s: the statement. types: the resolved expression types. ctx: accumulator name ->
             declaration, or None. n_enclosing: the enclosing trip-bound product. prev: the
             statements before `s` in its block.
    Returns: nothing.
    Mutates: the AST, through the rules.
    Fails:   never.
    Errors:  never.
    """
    if _SURVEY:
        _survey_a2(s)
    if isinstance(s, WhileStmt):
        _rule_a1_induction_increment(s, types)
        _rule_a3_accumulator(s, types, ctx or {}, n_enclosing)
    if type(s).__name__ == "CStyleForStmt":
        _rule_a1c_cstyle_step(s, types)
    if isinstance(s, NdForEachStmt):
        _rule_a2_nd_coord(s, types)
    _rule_a2_read(s, types, prev)


# ── A2-read — hoist the bounds check out of a counted loop ───────────────────
def _rule_a2_read(s, types, prev=()) -> None:
    """Does:    replaces the per-iteration bounds check on each read subscript `arr[c + i]` of a
             counted loop (`WHILE i < n` / `FOR i = 0 UNTIL n`) with ONE range check before the
             loop; A2-own relaxes the start and allows early exits for a FOR bounded by the array's
             own length.
    When:    _apply_rules, for every statement.
    Expects: s: the statement. types: the resolved expression types. prev: the statements before `s`
             in its block, where D2(a′) looks for a cached length.
    Returns: nothing.
    Mutates: s: `hoist_plan`, `nd_hoist_plan` and, for a WHILE, `hoist_start` / `hoist_bound`; each
             proven subscript's `unchecked` and its offset add's proof; stderr, through _why, under
             EV_LOOP_ELISION_REPORT=1.
    Fails:   leaves every check in place for a loop that is not counted, is already planned, has an
             impure or modified bound or start, an early exit (outside A2-own), or a reassigned loop
             variable; a subscript keeps its check when it is conditional, not affine, over a
             non-array or an unsafe array, or (for a field array) in a body that calls on SELF. A
             guard D2 proves statically false is not emitted.
    Errors:  never.

    `WHILE i < n` / `FOR i = 0 UNTIL n` — replace the per-iteration bounds
    check on each read subscript `arr[c + i]` with ONE range check before the
    loop. This is exactly the proof `HOTLOOP` already performs (I.H.iii(f)), run
    automatically on loops nobody annotated, with three differences forced by
    the fact that nobody asked for it.

    THE PROOF (shared verbatim with hotloop_diagnostics — same `_collect`, same
    `_affine_offset`, so the two provers cannot drift apart):
      • the loop is counted and the loop variable is not otherwise assigned, so
        `i` runs over `[start, n)` with unit stride;
      • the bound is loop-invariant, so `n` at the check is `n` in the guard;
      • the index is affine with unit stride, `c + i`, and `c` is loop-invariant;
      • the array appears in the body ONLY as the object of a read subscript —
        never written, reassigned, method-called or passed as an argument, any
        of which could change its length and stale the hoisted check.
    Then every index touched lies in `[c + start, c + n)` and the single up-front
    check covers all of them.

    THE THREE DIFFERENCES FROM HOTLOOP, all narrowing:

    (1) PER-SUBSCRIPT, NOT ALL-OR-NOTHING. HOTLOOP must answer yes or no to the
        whole loop because it has to reject; here an unprovable subscript simply
        keeps its check while its provable siblings lose theirs.

    (2) THE SUBSCRIPT MUST BE UNCONDITIONALLY EXECUTED — a direct statement of
        the loop body, not nested inside an IF / nested loop / WHEN arm — and the
        body must contain no BREAK, CONTINUE, RETURN or THROW. This is the one
        real hazard the automatic form has and the annotated form does not: an
        up-front check is EAGER, so a loop that would have exited before reaching
        a bad index now panics at the top. The canonical shape

            WHILE i < n { IF arr.length <= i { BREAK } … arr[i] … }

        is correct today and would panic under a naive hoist. Requiring straight-
        line, exit-free execution excludes it by construction.

        Residual, stated plainly: a top-level statement BEFORE the subscript can
        still exit abnormally by throwing from inside a call. Tripping that needs
        a loop whose declared range already runs past its array — a program one
        iteration away from an OOB panic either way — and it converts a caught
        exception into an OOB panic. Excluding it would mean banning calls from
        the body, which would leave the rule reaching almost nothing.

    (3) BOUND AND OFFSET MUST BE SIDE-EFFECT-FREE, because both are RE-EVALUATED
        at the check site. HOTLOOP inherits the same obligation but the developer
        wrote the annotation; here the loop's author never opted in, so a
        duplicated call is not a cost they agreed to pay.

    The emitted check is range-exact (`start < bound && …`) — see
    `_emit_hoist_checks`. A loop that runs zero times touches nothing and must
    not panic.
    """
    # Every primitive comes from hotloop_diagnostics. Its GENERIC
    # (dataclass-field-driven) block walk is now this module's ONLY walk —
    # imported at module scope — because restrictions (2) below are only as
    # sound as the walk that finds nested blocks and early exits, and a block
    # reached under an attribute name nobody listed is a silent hole.
    from compiler.analyze.hotloop_diagnostics import (
        _collect,
        _var_names,
        _offset_key,
        _NOT_AFFINE,
        _array_key,
        _calls_on_self,
        _prove_offset_add,
    )

    _blocks = _stmt_child_blocks
    from compiler.common.ast_nodes import ForStmt, restamp_nids
    import copy

    body = getattr(s, "body", None) or []
    own = False  # A2-own: see the block below
    if isinstance(s, ForStmt):
        # The shape hotloop proves: `FOR i = 0 UNTIL n`, start 0, no STEP.
        # A2-own relaxes the start (below); the exclusive bound and unit step stay.
        if not (getattr(s, "exclusive", False) and getattr(s, "step", None) is None):
            return
        var, bound = s.var, s.to_expr
        start = s.from_expr
        own = not _is_zero_lit(start)
    elif isinstance(s, WhileStmt):
        var, bound = _counted_guard(s.cond)
        if var is None:
            return
        start = stamp_like(VarRef(var), s.cond)
    else:
        return
    if getattr(s, "hoist_plan", None) or getattr(s, "nd_hoist_plan", None):
        return  # already planned (hotloop, or a re-walk)
    if not _pure(bound, types):
        _why(
            s,
            "A2: the loop bound is not side-effect-free, so it cannot be "
            "re-evaluated at the hoisted check",
        )
        return
    # ── A2-own — a FOR bounded by the array's OWN length ─────────
    # The up-front check is EAGER, which is why plain A2 wants a zero start and an
    # exit-free body: a loop that would have stopped short must not panic at the
    # top. A scan-until loop — `FOR i = from UNTIL arr.length { c = arr[i] … BREAK }`
    # — needs both relaxed, and it can have them when the guard cannot fire for an
    # index the loop would not have read:
    #   • UPPER END: the bound IS the array's length (`arr.length`, or a local that
    #     cached it with nothing in between — D2(a′)), the index is exactly the loop
    #     variable, and the array is not changed in the body (the `unsafe` and
    #     self-call tests below, unchanged). So `i + 0 <= arr.length` always: that
    #     half of the guard is statically false, early exit or not.
    #   • LOWER END: the start may be any side-effect-free expression the body does
    #     not assign, so it may be negative. The guard then fires for `start < 0` —
    #     and so does the original program, ON ITS FIRST ITERATION, provided that
    #     iteration reaches the read before anything else can happen. So the read
    #     must be the initializer of a top-level declaration, `T c = arr[i]`, with
    #     every statement before it free of calls and exits. Iteration one runs that
    #     prefix (pure), then reads `arr[start]`: the same OOB panic, at the same
    #     point in observable behaviour.
    # Only reads meeting both are elided; a zero start with no exits stays plain A2.
    exits = _has_early_exit(body, _blocks)
    if exits:
        if not isinstance(s, ForStmt):
            _why(
                s,
                "A2: the body can exit early (BREAK/CONTINUE/RETURN/THROW), so an "
                "up-front check could fire for an index the loop never reaches",
            )
            return
        own = True
    if own and not _pure(start, types):
        _why(
            s,
            "A2-own: the start is not side-effect-free, so it cannot be "
            "re-evaluated at the hoisted check",
        )
        return

    # unsafe / written are computed over the WHOLE body — a nested write to the
    # array or the loop variable disqualifies it however deeply it is buried.
    unsafe: set = set()
    written: set = set()
    for st in body:
        _collect(st, var, [], unsafe, written)
    if isinstance(s, ForStmt):
        if var in written:
            return  # loop variable reassigned: no provable range
    else:
        if not _only_increment_writes(body, var, []):
            return
    if _var_names(bound) & written:
        _why(s, "A2: the loop bound is modified in the body")
        return
    if own and (_var_names(start) & written):
        _why(s, "A2-own: the start is modified in the body")
        return

    # Subscripts are collected from UNCONDITIONAL top-level statements only —
    # difference (2). A statement carrying its own nested block is skipped whole.
    subs: list = []
    if own:
        # A2-own: only `T c = arr[i]` declarations in the call-free, exit-free
        # prefix of the body — the reads iteration one is certain to reach.
        for st in body:
            if any(True for _ in _blocks(st)) or _has_early_exit([st], _blocks) or _has_call(st):
                break
            init = getattr(st, "init", None)
            if (
                isinstance(st, VarDecl)
                and isinstance(init, IndexExpr)
                and isinstance(init.index, VarRef)
                and init.index.name == var
            ):
                _collect(st, var, subs, set(), set())
    else:
        for st in body:
            # A WHILE's guard bounds `var` only until the first increment: a read after it can
            # be `arr[n]`. The hoisted check covers [start, n), so the reads it licenses stop
            # there. (A ForStmt's body never writes `var`; it returned above.)
            if isinstance(s, WhileStmt):
                steps: list = []
                if _only_increment_writes([st], var, steps) and steps:
                    break
            if any(True for _ in _blocks(st)):
                continue
            _collect(st, var, subs, set(), set())

    plan: list = []
    seen: set = set()
    for ix, arr_ref, off in subs:
        # `_collect` now yields FIELD-PATH arrays (`.data[i]`) as well as bare
        # names, so the identity comes from `_array_key` — reading `.name` off a
        # FieldAccess is an AttributeError, and the two passes share this
        # collector precisely so they cannot disagree about what a candidate is.
        _akey = _array_key(arr_ref)
        if off is _NOT_AFFINE or _akey is None or _akey in unsafe:
            continue
        # A field can be mutated by a call that never names it, so any call on
        # SELF disqualifies the loop. Same condition hotloop applies, and for the
        # same reason: this rule licenses REMOVING a check, so it fails CLOSED.
        if _akey.startswith(".") and _calls_on_self(body):
            continue
        # The receiver must be a REAL array. `arr[i]` on a class (String,
        # ByteBuffer, Array[T]) is an `__op_index__` call, not a buffer read: it
        # has no `.length()` at the C++ receiver form the hoist check emits, and
        # its bounds are the class's business, not ours. hotloop_diagnostics never
        # needed this test because a HOTLOOP is hand-placed on loops the developer
        # already knew were over raw arrays; running automatically over the whole
        # kernel finds the class-indexed shape immediately.
        if not _is_array_type(resolved_of(types, arr_ref)):
            continue
        # `_bound_names`: an offset naming a local DECLARED in the body cannot be
        # hoisted above that declaration — the guard would read a name not yet in
        # scope (E9039 at build_ir, as on `xs[i + k]` with
        # `int64 k = 1` in the body). The same fail-closed test A2-nd applies.
        if (_var_names(off) & (written | _bound_names(body))) or not _pure(off):
            continue
        if getattr(ix, "unchecked", False):
            continue  # never contradict an existing verdict
        if own and not (
            const_int(off) == 0
            and (
                _is_length_of(bound, _akey)
                or (isinstance(bound, VarRef) and _cached_length_of(bound.name, _akey, prev))
            )
        ):
            continue  # A2-own: the bound must be this array's length
        ix.unchecked = True
        _prove_offset_add(ix, var, types)
        # EXPLAIN-SITE bounds-elision a2-read ELIDED — this read's per-element check
        # is replaced by the loop's one up-front range check for (array, offset).
        key = (_akey, _offset_key(off))
        if key not in seen:
            seen.add(key)
            _shape = (
                None
                if own and not _is_zero_lit(start)
                else _discharged_1d(s, arr_ref, _akey, off, bound, types, prev)
            )
            if _shape is not None:
                # EXPLAIN-SITE bounds-elision d2-static DISCHARGED — the up-front
                # check could never fire (`_shape`: own-length / cached-length /
                # fixed-shape), so it is not emitted; the read stays elided.
                _why(
                    s, "D2: guard on `%s` is statically false (%s) — not emitted" % (_akey, _shape)
                )
                continue
            # INDEPENDENT copies with fresh nids: the plan is lowered at a second
            # site, so sharing the body's nodes would double-count them in the
            # nid-uniqueness walk.
            plan.append((restamp_nids(copy.deepcopy(arr_ref)), restamp_nids(copy.deepcopy(off))))
    nd_plan = _a2_nd_range(s, var, bound, body, written, types)
    if not plan and not nd_plan:
        return
    s.hoist_plan = plan
    s.nd_hoist_plan = nd_plan
    if isinstance(s, WhileStmt):
        s.hoist_start = start
        s.hoist_bound = restamp_nids(copy.deepcopy(bound))
    _why(
        s,
        "A2: ELIDED %d bounds check site(s) over %d array range(s), %d N-D axis guard(s)"
        % (len(subs), len(plan), len(nd_plan)),
    )


# ── C3-fill — a fresh array filled once per iteration ────
def _rule_c3_fill(s, prev=()) -> None:
    """Does:    turns `dst[dst.length] = e`, in a counted loop over `[0, n)` that fills an array
             created by `CREATE(n)` just above it, into a write to slot `i` through
             `_ev_write_proven_at`, with the length set ONCE, to `n`, after the loop.
    When:    _walk_stmts, for every statement, HOTLOOP or not.
    Expects: s: the statement. prev: the statements before `s` in its block.
    Returns: nothing.
    Mutates: s.fill_plan; each proven write's `fill_index`; stderr, through _why, under
             EV_LOOP_ELISION_REPORT=1.
    Fails:   does nothing under EV_LOOP_FILL=0, for a loop already planned, and for any shape the
             proof does not cover; an unproven write keeps the grow-on-write proxy, which is correct
             for every shape.
    Errors:  never.

    THE PROOF. Every condition fails CLOSED — an unproven write keeps the
    grow-on-write proxy, which is correct for every shape.
      • The loop is `FOR i = 0 UNTIL n` or `FOR (T i = 0; i < n; i++)` (`++i`,
        `i = i + 1`), with `n` a plain name. Neither `i` nor `n` is assigned in
        the body, passed bare to any call (a MUTABLE REFERENCE parameter could
        move it), and `n` is not otherwise named there. So `i` takes every value
        of `[0, n)` once, in order.
      • `dst` is declared in the SAME block, above the loop, as a local `T[]` of a
        plain primitive, by `CREATE(n)` with the loop's own bound; nothing between
        the declaration and the loop names `dst` or `n`. So on entry the length
        is 0 and the storage holds `n + 1` slots (`_ValueArray(int64_t)`).
      • The write is a top-level statement of the body, the body has no early
        exit, and it is the body's ONLY mention of `dst`. So iteration `i` runs
        the write exactly once, at the slot the proxy would have chosen: `i`.
    Then every write lands inside existing storage, and after the loop the
    length is `n` — which `_ev_set_filled` sets (value elements only; it clamps
    to the capacity, so a wrong `n` cannot make an unwritten slot live).

    A panic part-way through leaves the length at 0: the written slots are never
    live, and `dst` is a local of a block the panic has already left.
    """
    if not _FILL_ENABLED or getattr(s, "fill_plan", None):
        return
    var, bound = _fill_loop_shape(s)
    if var is None:
        return
    body = getattr(s, "body", None) or []
    if _has_early_exit(body, _stmt_child_blocks):
        _why(s, "C3-fill: the body can exit early")
        return
    from compiler.analyze.hotloop_diagnostics import _collect
    from compiler.common.ast_nodes import restamp_nids
    import copy

    unsafe: set = set()
    written: set = set()
    for st in body:
        _collect(st, var, [], unsafe, written)
    if var in written or bound.name in written:
        _why(s, "C3-fill: the loop variable or the bound is assigned in the body")
        return
    if _count_refs(body, bound.name) or _passed_bare(body, var):
        _why(s, "C3-fill: the bound is named in the body, or the loop variable is passed to a call")
        return
    plan: list = []
    for st in body:
        if not isinstance(st, IndexedAssignStmt) or st.op != "=":
            continue
        tgt = st.target
        if not isinstance(tgt, IndexExpr) or not isinstance(tgt.obj, VarRef):
            continue
        dst = tgt.obj.name
        if not _is_length_of(tgt.index, dst) or getattr(tgt, "unchecked", False):
            continue
        # Exactly two mentions: the write's array and its own `.length`.
        if _count_refs(body, dst) != 2:
            _why(s, "C3-fill: `%s` is named elsewhere in the body" % dst)
            continue
        if not _fresh_fill_target(dst, bound.name, prev):
            _why(
                s, "C3-fill: `%s` is not a fresh CREATE(%s) local of this block" % (dst, bound.name)
            )
            continue
        # EXPLAIN-SITE bounds-elision c3-fill ELIDED — slot `var` of storage that
        # CREATE(n) already reserved; the length is set once after the loop.
        st.fill_index = stamp_like(VarRef(var), tgt.index)
        plan.append((restamp_nids(copy.deepcopy(tgt.obj)), restamp_nids(copy.deepcopy(bound))))
    if plan:
        s.fill_plan = plan
        _why(s, "C3-fill: ELIDED the grow-on-write of %s" % ", ".join(d.name for (d, _c) in plan))


def _fill_loop_shape(s):
    """Does:    recognises the two counted shapes C3-fill proves: `FOR i = 0 UNTIL n` and `FOR (T i
             = 0; i < n; <unit step>)`.
    When:    _rule_c3_fill.
    Expects: s: a statement.
    Returns: (loop variable, bound VarRef); (None, None) for any other shape.
    Mutates: nothing.
    Fails:   returns (None, None) when the shape does not match.
    Errors:  never.
    """
    from compiler.common.ast_nodes import CStyleForStmt

    if isinstance(s, ForStmt):
        if (
            _is_zero_lit(getattr(s, "from_expr", None))
            and getattr(s, "exclusive", False)
            and getattr(s, "step", None) is None
            and isinstance(s.to_expr, VarRef)
        ):
            return s.var, s.to_expr
        return None, None
    if isinstance(s, CStyleForStmt):
        init = getattr(s, "init", None)
        if not (isinstance(init, VarDecl) and _is_zero_lit(getattr(init, "init", None))):
            return None, None
        var, bound = _counted_guard(getattr(s, "cond", None))
        if var != init.name or not isinstance(bound, VarRef):
            return None, None
        if not _is_unit_step(getattr(s, "step", None), var):
            return None, None
        return var, bound
    return None, None


def _is_unit_step(st, var: str) -> bool:
    """Does:    tells whether a C-style step advances by exactly one: `i++`, `++i` or `i = i + 1`.
    When:    _fill_loop_shape.
    Expects: st: the step statement or expression. var: the loop variable.
    Returns: True for those three forms.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    e = getattr(st, "expr", None) if type(st).__name__ == "ExprStmt" else st
    if (
        isinstance(e, UnaryExpr)
        and e.op in ("++post", "++pre")
        and isinstance(e.expr, VarRef)
        and e.expr.name == var
    ):
        return True
    if isinstance(st, AssignStmt) and st.name == var and not st.chain and st.op == "=":
        x = st.expr
        return (
            isinstance(x, BinaryExpr)
            and x.op == "+"
            and isinstance(x.left, VarRef)
            and x.left.name == var
            and const_int(x.right) == 1
        )
    return False


def _fresh_fill_target(dst: str, n: str, prev) -> bool:
    """Does:    tells whether `dst` is declared in `prev` (this block, above the loop) as a local
             `T[]` of a plain primitive by `CREATE(n)`, and no later statement of `prev` names `dst`
             or `n`.
    When:    _rule_c3_fill.
    Expects: dst: the array's name. n: the bound's name. prev: the statements before the loop.
    Returns: True when all of that holds; False when the nearest declaration of `dst` fails it or
             there is none.
    Mutates: nothing.
    Fails:   returns False when it cannot show it.
    Errors:  never.
    """
    from compiler.common.ast_nodes import CreateExpr
    from compiler.common.primitives import pod_primitive_names

    for k in range(len(prev) - 1, -1, -1):
        d = prev[k]
        if not (isinstance(d, VarDecl) and d.name == dst):
            continue
        t = d.type
        if not (
            getattr(t, "is_array", False)
            and not getattr(t, "is_sso", False)
            and not (getattr(t, "fixed_dims", None) or [])
            and not getattr(t, "is_ndarray", False)
            and not getattr(t, "is_reference", False)
            and not getattr(t, "is_mutable_reference", False)
            and getattr(t, "namespace", None) is None
            and t.name in pod_primitive_names()
        ):
            return False
        c = d.init
        if not (
            isinstance(c, CreateExpr)
            and not c.class_name
            and len(c.args) == 1
            and isinstance(c.args[0], VarRef)
            and c.args[0].name == n
        ):
            return False
        return not any(_count_refs(x, dst) or _count_refs(x, n) for x in prev[k + 1 :])
    return False


def _count_refs(node, name: str) -> int:
    """Does:    counts the VarRefs named `name` in a subtree, skipping the plan fields this pass
             stamps.
    When:    _rule_c3_fill, _fresh_fill_target, _rule_a4_dominated_writes and _rule_window_scan;
             itself.
    Expects: node: a node, a list, or anything else. name: the name.
    Returns: the count; 0 for a non-dataclass.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    if isinstance(node, list):
        return sum(_count_refs(x, name) for x in node)
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return 0
    n = 1 if (isinstance(node, VarRef) and node.name == name) else 0
    for f in dataclasses.fields(node):
        if f.name in (
            "fill_plan",
            "fill_index",
            "hoist_plan",
            "nd_hoist_plan",
            "hoist_start",
            "hoist_bound",
            "name_ref",
        ):
            continue
        n += _count_refs(getattr(node, f.name, None), name)
    return n


def _passed_bare(node, name: str) -> bool:
    """Does:    tells whether `name` is a bare call argument anywhere in the subtree: the one way a
             callee could reassign it without an assignment the body shows.
    When:    _rule_c3_fill and _rule_window_scan; itself.
    Expects: node: a node, a list, or anything else. name: the name.
    Returns: True when some node's `args` holds a VarRef of that name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    if isinstance(node, list):
        return any(_passed_bare(x, name) for x in node)
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return False
    args = getattr(node, "args", None)
    if isinstance(args, list) and any(isinstance(a, VarRef) and a.name == name for a in args):
        return True
    return any(
        _passed_bare(getattr(node, f.name, None), name)
        for f in dataclasses.fields(node)
        if f.name != "name_ref"
    )


# ── D2 — static discharge of a hoisted guard ─────────────────────────────────
def _is_length_of(e, akey) -> bool:
    """Does:    tells whether an expression reads the length of the array keyed `akey`:
             `arr.length`, `arr->size()` or `arr->length()`.
    When:    _rule_a2_read, _rule_c3_fill, _cached_length_of and _discharged_1d.
    Expects: e: an expression. akey: the array's key (`_array_key`).
    Returns: True for those three forms on that array.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.analyze.hotloop_diagnostics import _array_key

    if isinstance(e, FieldAccess) and e.field == "length":
        return _array_key(e.obj) == akey
    if isinstance(e, MethodCallExpr) and e.method in ("size", "length") and not e.args:
        return _array_key(e.obj) == akey
    return False


def _has_call(node) -> bool:
    """Does:    tells whether any call or CREATE appears anywhere in a node.
    When:    _rule_a2_read (A2-own), _cached_length_of and _rule_a4_dominated_writes; itself.
    Expects: node: a node, a list, or None.
    Returns: True when any node's class name ends in CallExpr or starts with Create; False for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    D2(a′) refuses a call between the cached length and the loop rather than modelling what it might
    reach.
    """
    import dataclasses

    if node is None:
        return False
    if isinstance(node, list):
        return any(_has_call(x) for x in node)
    n = type(node).__name__
    if n.endswith("CallExpr") or n.startswith("Create"):
        return True
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return any(_has_call(getattr(node, f.name, None)) for f in dataclasses.fields(node))
    return False


def _cached_length_of(name, akey, prev) -> bool:
    """Does:    tells whether `name` caches the array's length (D2(a′)): `int64 n = arr.length` (or
             `arr->size()`) is an earlier statement of the loop's own block, and nothing between it
             and the loop writes `n`, touches `arr` other than by a read subscript, or makes any
             call at all.
    When:    _rule_a2_read (A2-own) and _discharged_1d.
    Expects: name: the bound's name. akey: the array's key. prev: the statements before the loop.
    Returns: True when all of that holds.
    Mutates: nothing.
    Fails:   returns False when the nearest declaration of `name` is not such a cache, or there is
             none.
    Errors:  never.
    """
    from compiler.analyze.hotloop_diagnostics import _collect

    for k in range(len(prev) - 1, -1, -1):
        st = prev[k]
        if isinstance(st, VarDecl) and st.name == name:
            if st.op != "=" or not _is_length_of(getattr(st, "init", None), akey):
                return False
            between = list(prev[k + 1 :])
            unsafe: set = set()
            written: set = set()
            _collect(between, "\x00", [], unsafe, written)
            return name not in written and akey not in unsafe and not _has_call(between)
    return False


def _discharged_1d(s, arr_ref, akey, off, bound, types, prev):
    """Does:    finds the D2 shape under which a 1-D hoisted guard `start < bound && (off+start < 0
             || off+bound > arr.length())` can never fire.
    When:    _rule_a2_read, for each new (array, offset) pair; hotloop_diagnostics.
    Expects: s: the loop. arr_ref: the array expression. akey: its key. off: the offset. bound: the
             loop bound. types: the resolved expression types. prev: the statements before the loop.
    Returns: `fixed-shape` (a 1-D fixed array whose literal range fits), `own-length` or
             `cached-length` (offset 0 and the bound is the array's length); None otherwise.
    Mutates: nothing.
    Fails:   returns None for a WHILE, whose start is wherever `i` already is, and for a negative or
             non-literal offset.
    Errors:  never.

    FOR only: its start is the literal 0.
    """
    if not isinstance(s, ForStmt):
        return None
    o = const_int(off)
    if o is None or o < 0:
        return None
    arr_t = resolved_of(types, arr_ref)
    fd = array_dims(arr_t) if is_fixed_array(arr_t) else ()
    b = const_int(bound)
    if len(fd) == 1 and isinstance(fd[0].value, int) and b is not None:
        return "fixed-shape" if o + b <= fd[0].value else None
    if o != 0:
        return None
    if _is_length_of(bound, akey):
        return "own-length"
    if isinstance(bound, VarRef) and _cached_length_of(bound.name, akey, prev):
        return "cached-length"
    return None


# ── A2-nd — N-D subscripts ───────────────────────────────────────────────────
def _is_nd(t) -> bool:
    """Does:    tells whether a type is an N-D array.
    When:    _rule_a2_nd_coord, _a2_nd_range and _extent_read.
    Expects: t: a ResolvedType, or None.
    Returns: type_reading.is_ndarray's answer.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return is_ndarray(t)


def _nd_collect(node, reads, unsafe, written) -> None:
    """Does:    collects, as hotloop's `_collect` does for 1-D: every N-D read `a[i, j, …]` over an
             array name or field path; every array used any other way except as the target of an
             element WRITE; every scalar assigned or incremented.
    When:    _rule_a2_nd_coord and _a2_nd_range; itself.
    Expects: node: a node, a list, or None. reads: the list to append reads to. unsafe: the set of
             array keys used unsafely. written: the set of scalar names written.
    Returns: nothing.
    Mutates: reads, unsafe and written.
    Fails:   never.
    Errors:  never.

    An element write is not unsafe: an N-D array has no growth policy, so writing a cell cannot
    change an extent.
    """
    import dataclasses
    from compiler.analyze.hotloop_diagnostics import (
        _array_key,
        _self_field_key,
        _dataclass_children,
    )

    if node is None:
        return
    if isinstance(node, list):
        for x in node:
            _nd_collect(x, reads, unsafe, written)
        return
    if isinstance(node, MultiIndexExpr):
        if _array_key(node.obj) is not None:
            reads.append(node)
        else:
            _nd_collect(node.obj, reads, unsafe, written)
        _nd_collect(list(node.indices), reads, unsafe, written)
        return
    if isinstance(node, IndexedAssignStmt):
        tgt = node.target
        if isinstance(tgt, MultiIndexExpr) and _array_key(tgt.obj) is not None:
            _nd_collect(list(tgt.indices), reads, unsafe, written)
        else:
            _nd_collect(tgt, reads, unsafe, written)
        _nd_collect(getattr(node, "expr", None), reads, unsafe, written)
        return
    if isinstance(node, SelfAssignStmt):
        unsafe.add(_self_field_key(node.field, getattr(node, "chain", None)))
        _nd_collect(getattr(node, "expr", None), reads, unsafe, written)
        return
    if isinstance(node, FieldAccess):
        _fk = _array_key(node)
        if _fk is not None:
            unsafe.add(_fk)
        else:
            _nd_collect(node.obj, reads, unsafe, written)
        return
    if isinstance(node, AssignStmt):
        unsafe.add(node.name)
        written.add(node.name)
        _nd_collect(getattr(node, "expr", None), reads, unsafe, written)
        return
    if isinstance(node, MultiAssignStmt):
        for nm in [getattr(node, "name", None)] + list(getattr(node, "extra_names", []) or []):
            if nm:
                unsafe.add(nm)
                written.add(nm)
        _nd_collect(getattr(node, "rhs", None), reads, unsafe, written)
        return
    if isinstance(node, UnaryExpr) and getattr(node, "op", None) in ("++", "--"):
        tgt = getattr(node, "expr", None)
        if isinstance(tgt, VarRef):
            written.add(tgt.name)
        _nd_collect(tgt, reads, unsafe, written)
        return
    if isinstance(node, VarRef):
        unsafe.add(node.name)
        return
    if dataclasses.is_dataclass(node):
        for child in _dataclass_children(node):
            _nd_collect(child, reads, unsafe, written)


def _bound_names(node) -> set:
    """Does:    collects every name BOUND inside a node: declared locals and the variables of nested
             loops (`var`, `index_var`, coordinates).
    When:    _rule_a2_read, _rule_a2_nd_coord and _a2_nd_range.
    Expects: node: a node or list.
    Returns: the set of names.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A hoisted guard is evaluated before the loop, where none of them exist yet, so a coordinate or
    offset that mentions one cannot be hoisted — and a coordinate walk whose names are rebound
    inside cannot trust `g[i, j]`.
    """
    import dataclasses

    out: set = set()

    def _w(n):
        """Does:    adds the names bound in one node and walks its fields.
        When:    _bound_names; itself.
        Expects: n: a node, a list, or anything else.
        Returns: nothing.
        Mutates: the enclosing set of names.
        Fails:   never.
        Errors:  never.
        """
        if isinstance(n, list):
            for x in n:
                _w(x)
            return
        if not dataclasses.is_dataclass(n) or isinstance(n, type):
            return
        if isinstance(n, VarDecl):
            out.add(n.name)
        for attr in ("var", "index_var"):
            v = getattr(n, attr, None)
            if isinstance(v, str):
                out.add(v)
        for c in getattr(n, "coords", None) or []:
            if isinstance(c, str):
                out.add(c)
        for f in dataclasses.fields(n):
            _w(getattr(n, f.name, None))

    _w(node)
    return out


def _rule_a2_nd_coord(s, types, hot: bool = False) -> int:
    """Does:    marks unchecked each read `a[c0, …, cR-1]` inside `FOR (c0, …, cR-1) IN a` — the
             same array, the coordinates in declaration order — which is in range by construction:
             the walk's bounds ARE `a.dim(k)`.
    When:    _apply_rules, for an NdForEachStmt; hotloop_diagnostics, with hot=True.
    Expects: s: the NdForEachStmt. types: the resolved expression types. hot: True when HOTLOOP
             asks, which only changes the report's tag.
    Returns: the number of reads stamped.
    Mutates: each proven read's `unchecked`; stderr, through _why, under EV_LOOP_ELISION_REPORT=1.
    Fails:   returns 0 when the receiver is not a named N-D array, or the body could change its
             extents or rebinds a coordinate.
    Errors:  never.

    No guard is emitted, so the body may be conditional or exit early. It holds while nothing in the
    body can change `a`'s extents: `a` not reassigned, passed, method-called (`reshapeTo`) or used
    other than by subscript; for a field array, no call on SELF; and no coordinate name is assigned
    or rebound.
    """
    from compiler.analyze.hotloop_diagnostics import _array_key, _calls_on_self

    coords = list(getattr(s, "coords", None) or [])
    recv = getattr(s, "iterable", None)
    key = _array_key(recv)
    tag = "hotloop-nd-coord" if hot else "a2-nd-coord"
    if key is None or not coords or not _is_nd(resolved_of(types, recv)):
        # EXPLAIN-SITE bounds-elision a2-nd-coord KEPT-CHECKS — the walked array
        # is not a plain N-D name or field path (or its type is unknown).
        _why(s, "%s: receiver is not a named N-D array — checks kept" % tag)
        return 0
    reads: list = []
    unsafe: set = set()
    written: set = set()
    body = getattr(s, "body", None) or []
    _nd_collect(body, reads, unsafe, written)
    if (
        key in unsafe
        or (key.startswith(".") and _calls_on_self(body))
        or (set(coords) & (written | _bound_names(body)))
    ):
        # EXPLAIN-SITE bounds-elision a2-nd-coord KEPT-CHECKS — the body could
        # change the array's extents, or rebinds a coordinate.
        _why(
            s,
            "%s: `%s` may change shape in the body, or a coordinate is "
            "rebound — checks kept" % (tag, key),
        )
        return 0
    n = 0
    for mi in reads:
        if getattr(mi, "unchecked", False) or _array_key(mi.obj) != key:
            continue
        idx = list(mi.indices)
        if len(idx) != len(coords) or not all(
            isinstance(ix, VarRef) and ix.name == c for ix, c in zip(idx, coords)
        ):
            continue
        mi.unchecked = True
        n += 1
    # EXPLAIN-SITE bounds-elision a2-nd-coord ELIDED — `n` reads of the walked
    # array at exactly its own coordinates read unchecked, with no guard at all.
    _why(s, "%s: ELIDED %d coordinate read(s) of `%s`" % (tag, n, key))
    return n


def _a2_nd_range(s, var, bound, body, written, types) -> list:
    """Does:    proves each N-D read `a[e0, …]` directly in a counted loop's body, axis by axis: a
             RANGE axis (affine `c + var`) or a POINT axis (does not mention `var`; pure, unwritten,
             bound outside the loop).
    When:    _rule_a2_read; hotloop_diagnostics, for an N-D HOTLOOP.
    Expects: s: the loop. var: the loop variable. bound: the loop bound. body: its statements.
             written: the scalars the body writes. types: the resolved expression types.
    Returns: the per-axis obligations `(array, axis, coord, kind)` still to guard, minus those D2(b)
             discharges on a fixed shape; empty when nothing is proven.
    Mutates: each fully provable read's `unchecked`.
    Fails:   a read with an impure, written, locally bound or unstable coordinate, or a non-affine
             use of the loop variable, keeps its checks.
    Errors:  never.

    The caller has already required a pure, invariant bound and an exit-free body; the reads are
    taken from the body's unconditional top-level statements only, as for 1-D.
    """
    from compiler.analyze.hotloop_diagnostics import (
        _array_key,
        _calls_on_self,
        _affine_offset,
        _NOT_AFFINE,
        _var_names,
        _mentions,
        _offset_key,
    )
    from compiler.common.ast_nodes import restamp_nids
    import copy

    nd_unsafe: set = set()
    _nd_collect(body, [], nd_unsafe, set())
    local = _bound_names(body)
    reads: list = []
    for st in body:
        if any(True for _ in _stmt_child_blocks(st)):
            continue
        _nd_collect(st, reads, set(), set())
    plan: list = []
    seen: set = set()
    for mi in reads:
        if getattr(mi, "unchecked", False):
            continue
        key = _array_key(mi.obj)
        t = resolved_of(types, mi.obj)
        if key is None or key in nd_unsafe or not _is_nd(t):
            continue
        if key.startswith(".") and _calls_on_self(body):
            continue
        axes: list = []
        ok = True
        for k, ix in enumerate(mi.indices):
            off = _affine_offset(ix, var)
            if off is not _NOT_AFFINE:
                if (
                    not _pure(off)
                    or (_var_names(off) & (written | local))
                    or not _fields_stable(off, nd_unsafe, body)
                ):
                    ok = False
                    break
                axes.append((k, off, "range"))
            elif _mentions(ix, var):
                ok = False  # non-affine in the loop variable
                break
            else:
                if (
                    not _pure(ix)
                    or (_var_names(ix) & (written | local))
                    or not _fields_stable(ix, nd_unsafe, body)
                ):
                    ok = False
                    break
                axes.append((k, ix, "point"))
        if not ok or not axes:
            continue
        mi.unchecked = True
        # EXPLAIN-SITE bounds-elision a2-nd-range ELIDED — this N-D read's per-axis
        # checks are replaced by one guard per axis before the loop.
        for k, coord, kind in axes:
            sk = (key, k, kind, _offset_key(coord))
            if sk in seen:
                continue
            seen.add(sk)
            if _discharged_nd(s, t, k, coord, kind, bound, key, types):
                # EXPLAIN-SITE bounds-elision d2-static DISCHARGED — a fixed-shape
                # axis whose literal range fits its extent: no guard emitted.
                continue
            plan.append(
                (restamp_nids(copy.deepcopy(mi.obj)), k, restamp_nids(copy.deepcopy(coord)), kind)
            )
    return plan


def _fields_stable(e, unsafe, body) -> bool:
    """Does:    tells whether a coordinate evaluated before the loop means the same thing inside it.
    When:    _a2_nd_range, for each coordinate.
    Expects: e: the coordinate expression. unsafe: the array keys used unsafely in the body. body:
             the loop body.
    Returns: True when it reads no field, or when the body makes no call on SELF and every field it
             reads is a keyed path not used unsafely.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A field it reads (`.k`) can be reassigned in the body, or changed by any call on SELF without
    being named — either one fails the proof.
    """
    import dataclasses
    from compiler.analyze.hotloop_diagnostics import _array_key, _calls_on_self

    fields: list = []

    def _w(n):
        """Does:    collects the field reads in an expression.
        When:    _fields_stable; itself.
        Expects: n: a node, a list, or anything else.
        Returns: nothing.
        Mutates: the enclosing list of fields.
        Fails:   never.
        Errors:  never.
        """
        if isinstance(n, FieldAccess):
            fields.append(n)
            return
        if dataclasses.is_dataclass(n) and not isinstance(n, type):
            for f in dataclasses.fields(n):
                _w(getattr(n, f.name, None))
        elif isinstance(n, list):
            for x in n:
                _w(x)

    _w(e)
    if not fields:
        return True
    if _calls_on_self(body):
        return False
    return all(_array_key(f) is not None and _array_key(f) not in unsafe for f in fields)


def _discharged_nd(s, t, axis, coord, kind, bound, key=None, types=None) -> bool:
    """Does:    decides D2 for one N-D axis: whether its hoisted guard can never fire.
    When:    _a2_nd_range, for each new axis obligation.
    Expects: s: the loop. t: the array's type. axis: the axis. coord: the coordinate or offset.
             kind: `range` or `point`. bound: the loop bound. key: the array's key, or None. types:
             the resolved expression types, or None.
    Returns: True for (a) FOR only, start 0: a RANGE axis at offset 0 whose bound is this array's
             own `dim(axis)`; (b) a fixed shape `T[d0, d1, …]`: a literal point in `[0, d)`, or —
             FOR only — a literal range `[c, c + bound)` inside it.
    Mutates: nothing.
    Fails:   returns False when the axis is not fixed or the coordinate is not a literal.
    Errors:  never.
    """
    if (
        kind == "range"
        and isinstance(s, ForStmt)
        and const_int(coord) == 0
        and types is not None
        and _extent_read(bound, types) == ("dim", key, axis)
    ):
        return True
    dims = array_dims(t) if is_ndarray(t) else ()
    if axis >= len(dims) or not isinstance(dims[axis].value, int):
        return False
    d = dims[axis].value
    c = const_int(coord)
    if c is None:
        return False
    if kind == "point":
        return 0 <= c < d
    b = const_int(bound)
    return isinstance(s, ForStmt) and b is not None and c >= 0 and c + b <= d


def _is_array_type(t) -> bool:
    """Does:    tells whether a type is a raw `T[]` / `T[N]` / `T[N+]` array — the forms that lower
             to a backing buffer with `.length()`.
    When:    _rule_a2_read and _extent_read.
    Expects: t: a ResolvedType, or None.
    Returns: True for a dynamic array or a one-axis fixed array.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    An N-D array (`fixed_dims` longer than one axis) is excluded: its subscript is a MultiIndexExpr
    with a different range obligation per axis, which this rule does not prove.
    """
    if is_dynamic_array(t):
        return True
    return is_fixed_array(t) and len(array_dims(t)) == 1


def _pure(e, types=None) -> bool:
    """Does:    tells whether an expression can be re-evaluated at the hoisted check with no
             observable effect: literals, plain names, field reads, and arithmetic over those.
    When:    _rule_a2_read and _a2_nd_range; hotloop_diagnostics; itself.
    Expects: e: an expression, or None. types: the resolved expression types, or None.
    Returns: True for those forms, and — only when `types` is given — for `_extent_read`, an array's
             own extent (`a->dim(k)`, `xs->size()`), which is what an N-D nest counts to; False for
             None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Calls, CREATEs and subscripts are all rejected — a subscript because evaluating it early could
    itself panic.
    """
    if e is None:
        return False
    n = type(e).__name__
    if n in (
        "IntLit",
        "BinaryLit",
        "VarRef",
        "SelfExpr",
    ):  # a BinaryLit is an integer literal by value
        return True
    if n == "FieldAccess":
        return _pure(getattr(e, "obj", None), types)
    if n == "UnaryExpr":
        return _pure(getattr(e, "expr", None), types)
    if n == "BinaryExpr":
        return _pure(getattr(e, "left", None), types) and _pure(getattr(e, "right", None), types)
    if n == "MethodCallExpr" and types is not None:
        return _extent_read(e, types) is not None
    return False


def _extent_read(e, types):
    """Does:    recognises a native, side-effect-free read of an array's own shape.
    When:    _pure and _discharged_nd.
    Expects: e: an expression. types: the resolved expression types.
    Returns: ("dim", key, k) for `a->dim(k)` on an N-D array with k a non-negative literal; ("len",
             key, 0) for `xs->size()` / `xs->length()` on a raw 1-D array; None otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A user class's `dim()` is not such a read, which is why the receiver's TYPE decides.
    """
    from compiler.analyze.hotloop_diagnostics import _array_key

    if not isinstance(e, MethodCallExpr):
        return None
    key = _array_key(e.obj)
    if key is None:
        return None
    t = resolved_of(types, e.obj)
    args = list(e.args or [])
    if e.method == "dim" and len(args) == 1 and _is_nd(t):
        k = const_int(args[0])
        return ("dim", key, k) if k is not None and k >= 0 else None
    if e.method in ("size", "length") and not args and _is_array_type(t):
        return ("len", key, 0)
    return None


_EXIT_TYPES = ("BreakStmt", "ContStmt", "ReturnStmt", "PanicStmt")


def _has_early_exit(stmts, blocks) -> bool:
    """Does:    tells whether a block, or any block nested in it, holds a BREAK, CONTINUE, RETURN or
             PANIC.
    When:    _rule_a2_read, _rule_c3_fill and _rule_a4_dominated_writes; hotloop_diagnostics;
             itself.
    Expects: stmts: the statements. blocks: the function that yields a statement's nested blocks.
    Returns: True when one is found.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for st in stmts:
        if type(st).__name__ in _EXIT_TYPES:
            return True
        for block in blocks(st):
            if _has_early_exit(block, blocks):
                return True
    return False


# ── A4 — dominated in-bounds writes (the insertion-sort shift) ─────────────────
def _rule_a4_dominated_writes(stmts, types) -> None:
    """Does:    finds the insertion-sort shift — a checked read of `a[i]`, `j = i - 1`, a `WHILE j
             >= 0 AND …` loop that shifts `a[j + 1] = …`, then `a[j + 1] = e2` — and marks every
             such write the PROVEN cell instead of the growing write.
    When:    _walk_stmts, on every block.
    Expects: stmts: the block's statements. types: the resolved expression types.
    Returns: nothing.
    Mutates: each proven write target's `unchecked`; stderr, through _why, under
             EV_LOOP_ELISION_REPORT=1.
    Fails:   any condition of the proof that does not hold leaves every write in that window
             growing.
    Errors:  never.

    Four consecutive statements of one block,

        S1  T x = a[i]                       // a checked read, so 0 <= i < a.length
        S2  int j = i - 1
        S3  WHILE (j >= 0) AND <cond> DO { … a[j + 1] = e … j = j - 1 … }
        S4  a[j + 1] = e2

    → every `a[j + 1] = …` in S3's body and S4 itself writes a slot that already
    exists, so its target is the PROVEN cell (`unchecked`, lowered by build_ir to
    IrProvenReadAt — the in-bounds store, no grow, no length store) instead of the
    growing write. The subscript's own `j + 1` keeps its overflow check.

    THE PROOF. Every condition fails CLOSED.
      • Length floor. S1 completed, so `0 <= i < a.length`. From S1 to the end of
        S4 `a` is named ONLY as the object of a subscript (a read, or a write
        target) — no method, no field but nothing, no argument, no reassignment —
        and the four statements make NO call or CREATE at all, so nothing else can
        reach `a` either. A subscript write never shrinks the length, so
        `i < a.length` holds through S4. `i` is written nowhere in S2–S4.
      • Upper bound. `j` starts at `i - 1` and its ONLY write in S2–S4 is one
        top-level `j = j - 1` in S3's body, so `j <= i - 1` throughout, and
        `j + 1 <= i < a.length`.
      • Lower bound in S3's body. The guard's first conjunct is `j >= 0`, nothing
        else in the guard writes, and the body decrements `j` exactly once — so at
        any point of the body `j >= -1`, and `j + 1 >= 0`.
      • Lower bound at S4. `j` starts at `i - 1 >= -1`. The loop is left only when
        the guard is false (no BREAK, CONTINUE, RETURN or PANIC in its body): either
        it never ran (`j` unchanged) or the last iteration entered with `j >= 0`
        and decremented once. Either way `j >= -1`, and `j + 1 >= 0`.
      • `a` is a 1-D native array (`T[]`), not a fixed or N-D one, and every write
        is a plain `=` at the top level of its block.
    Under `-DEV_VERIFY_ELISION` the proven cell re-checks `0 <= j + 1 < length`
    and counts a violation, so `run_elision_verify.sh` sees a wrong proof.
    """
    for k in range(len(stmts) - 3):
        s1, s2, s3, s4 = stmts[k : k + 4]
        a, i = _a4_read_decl(s1, types)
        if a is None:
            continue
        j = _a4_counter_decl(s2, i)
        if j is None or not isinstance(s3, WhileStmt) or getattr(s3, "hot", False):
            continue
        if not _a4_is_shift_target(s4, a, j):
            continue
        region = [s2, s3, s4]
        if _has_call([s1] + region):
            _why(s3, "A4: a call between the read and the last write")
            continue
        if _count_refs([s1] + region, a) != _a4_subscript_refs([s1] + region, a):
            _why(s3, "A4: `%s` is named other than as a subscript" % a)
            continue
        if _a4_writes(region, i):
            _why(s3, "A4: `%s` is written after the read" % i)
            continue
        body = getattr(s3, "body", None) or []
        if _has_early_exit(body, _stmt_child_blocks):
            _why(s3, "A4: the shift loop can exit early")
            continue
        if (
            not _a4_guard_floor(s3.cond, j)
            or _a4_writes([s3.cond], j)
            or _a4_writes([s3.cond], a)
            or _has_call(s3.cond)
        ):
            _why(s3, "A4: the guard does not start with `%s >= 0`, or writes" % j)
            continue
        decs = [st for st in body if _a4_is_unit_decrement(st, j)]
        if (
            len(decs) != 1
            or _a4_writes([st for st in body if st is not decs[0]], j)
            or _a4_writes([s4], j)
        ):
            _why(s3, "A4: `%s` is not decremented exactly once per iteration" % j)
            continue
        inner = [st for st in body if _a4_is_shift_target(st, a, j)]
        # Every write to `a` must be one of the proven shapes, at the top level.
        if _a4_count_writes(body, a) != len(inner):
            _why(s3, "A4: another write to `%s` in the shift loop" % a)
            continue
        for st in inner + [s4]:
            # EXPLAIN-SITE bounds-elision a4-write ELIDED — the slot `j + 1` exists:
            # 0 <= j + 1 <= i < a.length, dominated by the checked read of a[i].
            st.target.unchecked = True
        _why(s3, "A4: ELIDED the grow-on-write of %d write(s) to `%s`" % (len(inner) + 1, a))


def _a4_read_decl(st, types):
    """Does:    recognises A4's S1: `T x = a[i]` with `a` a 1-D native array and `i` a plain name.
    When:    _rule_a4_dominated_writes.
    Expects: st: a statement. types: the resolved expression types.
    Returns: (a, i); (None, None) for any other statement.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not isinstance(st, VarDecl) or getattr(st, "op", "=") not in ("=", ":="):
        return None, None
    e = getattr(st, "init", None)
    if not (isinstance(e, IndexExpr) and isinstance(e.obj, VarRef) and isinstance(e.index, VarRef)):
        return None, None
    if not is_dynamic_array(resolved_of(types, e.obj)):
        return None, None
    return e.obj.name, e.index.name


def _a4_counter_decl(st, i):
    """Does:    recognises A4's S2: `int j = i - 1`.
    When:    _rule_a4_dominated_writes.
    Expects: st: a statement. i: S1's index name.
    Returns: j; None for any other statement.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not isinstance(st, VarDecl) or getattr(st, "op", "=") != "=":
        return None
    e = getattr(st, "init", None)
    if (
        isinstance(e, BinaryExpr)
        and e.op == "-"
        and isinstance(e.left, VarRef)
        and e.left.name == i
        and const_int(e.right) == 1
    ):
        return st.name
    return None


def _a4_is_shift_target(st, a, j) -> bool:
    """Does:    recognises `a[j + 1] = e`: a plain store, index exactly `j + 1`.
    When:    _rule_a4_dominated_writes.
    Expects: st: a statement. a: the array's name. j: the counter's name.
    Returns: True for that store.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not (isinstance(st, IndexedAssignStmt) and st.op == "="):
        return False
    t = st.target
    if not (isinstance(t, IndexExpr) and isinstance(t.obj, VarRef) and t.obj.name == a):
        return False
    x = t.index
    return (
        isinstance(x, BinaryExpr)
        and x.op == "+"
        and isinstance(x.left, VarRef)
        and x.left.name == j
        and const_int(x.right) == 1
    )


def _a4_is_unit_decrement(st, j) -> bool:
    """Does:    recognises a unit decrement of `j`: `j = j - 1`, `j--` or `--j`.
    When:    _rule_a4_dominated_writes.
    Expects: st: a statement. j: the counter's name.
    Returns: True for any of the three.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _unit_step(st, j, "-") is not None


def _a4_guard_floor(cond, j) -> bool:
    """Does:    tells whether a guard is `j >= 0`, or an AND chain whose FIRST conjunct is `j >= 0`.
    When:    _rule_a4_dominated_writes.
    Expects: cond: the WHILE condition. j: the counter's name.
    Returns: True for those forms.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    while isinstance(cond, BinaryExpr) and cond.op in ("&&", "AND", "and"):
        cond = cond.left
    return (
        isinstance(cond, BinaryExpr)
        and cond.op == ">="
        and isinstance(cond.left, VarRef)
        and cond.left.name == j
        and const_int(cond.right) == 0
    )


def _a4_subscript_refs(node, a) -> int:
    """Does:    counts the IndexExprs in a subtree whose object is the bare name `a`, skipping the
             plan fields this pass stamps.
    When:    _rule_a4_dominated_writes and _rule_window_scan; itself.
    Expects: node: a node, a list, or anything else. a: the array's name.
    Returns: the count.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    if isinstance(node, list):
        return sum(_a4_subscript_refs(x, a) for x in node)
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return 0
    n = (
        1
        if (isinstance(node, IndexExpr) and isinstance(node.obj, VarRef) and node.obj.name == a)
        else 0
    )
    for f in dataclasses.fields(node):
        if f.name in (
            "fill_plan",
            "fill_index",
            "hoist_plan",
            "nd_hoist_plan",
            "hoist_start",
            "hoist_bound",
            "name_ref",
        ):
            continue
        n += _a4_subscript_refs(getattr(node, f.name, None), a)
    return n


def _a4_count_writes(node, a) -> int:
    """Does:    counts the IndexedAssignStmts anywhere in a subtree that store into `a[...]`,
             skipping the plan fields this pass stamps.
    When:    _rule_a4_dominated_writes and _rule_window_scan; itself.
    Expects: node: a node, a list, or anything else. a: the array's name.
    Returns: the count.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    if isinstance(node, list):
        return sum(_a4_count_writes(x, a) for x in node)
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return 0
    n = 0
    if isinstance(node, IndexedAssignStmt):
        root = node.target
        while isinstance(root, (IndexExpr, MultiIndexExpr, FieldAccess)):
            root = root.obj
        n = 1 if (isinstance(root, VarRef) and root.name == a) else 0
    for f in dataclasses.fields(node):
        if f.name in (
            "fill_plan",
            "fill_index",
            "hoist_plan",
            "nd_hoist_plan",
            "hoist_start",
            "hoist_bound",
            "name_ref",
        ):
            continue
        n += _a4_count_writes(getattr(node, f.name, None), a)
    return n


def _a4_writes(node, name) -> bool:
    """Does:    tells whether anything in a subtree assigns `name`: `=`, `:=`, `=@`, a compound
             assignment, a multi-assign slot, `++`/`--`, or a declaration that shadows it.
    When:    _rule_a4_dominated_writes, _rule_window_scan, _window_shape and _window_start_ok;
             itself.
    Expects: node: a node, a list, or anything else. name: the name.
    Returns: True when such a write is found.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    if isinstance(node, list):
        return any(_a4_writes(x, name) for x in node)
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return False
    if isinstance(node, AssignStmt) and node.name == name:
        return True
    if isinstance(node, VarDecl) and node.name == name:
        return True
    if isinstance(node, MultiAssignStmt) and (
        node.first_name == name or name in (node.extra_names or [])
    ):
        return True
    if (
        isinstance(node, UnaryExpr)
        and node.op in ("++post", "++pre", "--post", "--pre")
        and isinstance(node.expr, VarRef)
        and node.expr.name == name
    ):
        return True
    return any(
        _a4_writes(getattr(node, f.name, None), name)
        for f in dataclasses.fields(node)
        if f.name != "name_ref"
    )


# ── A5 — the window scan's read (substring search) ─────────────────────────────
def _rule_window_scan(stmts, types) -> None:
    """Does:    finds the naive substring scan and marks each read `hay[i + j]` in its inner loop
             the proven cell (A5): statically in bounds, with no up-front check.
    When:    _walk_stmts, on every block.
    Expects: stmts: the block's statements. types: the resolved expression types.
    Returns: nothing.
    Mutates: each proven read's `unchecked`; stderr, through _why, under EV_LOOP_ELISION_REPORT=1.
    Fails:   any condition of the proof that does not hold leaves the reads checked.
    Errors:  never.

    The naive substring scan, in one block:

        T n = hay.length                     // P: cached before the loop
        …                                    // nothing here names `hay`; `n` not written
        int32 i = 0                          // literal >= 0, not written before the loop
        WHILE i <= (n - nl) DO {             // OUTER (`<` too); `n`, `nl` invariant
            …
            int32 j = 0
            WHILE j < nl DO {                // INNER
                … hay[i + j] …               // reads, before the increment
                j = j + 1                    // the LAST statement, j's only write
            }
            …
            i = i + 1                        // i's only write, after INNER
        }

    A5 — the read `hay[i + j]` is IN BOUNDS, statically (no up-front check, so a
    BREAK in either loop is harmless — unlike A2-read, whose check runs eagerly).
      0 <= i (a literal start, only ever incremented, and an increment that would
      wrap PANICs instead) and i <= n - nl (the outer guard, re-tested before every
      body; i changes only after INNER); 0 <= j < nl at the read (the inner guard;
      j changes only in the last statement). So 0 <= i + j <= n - 1 < hay.length:
      `n` is the length cached at P, and from P to the end of OUTER `hay` is named
      only as a read subscript — never written, method-called or passed — so its
      length is the length P read.
    → the read is the proven cell (`unchecked` → IrProvenReadAt). The adds keep
    their overflow checks: proving those needs a runtime test (a versioned loop),
    which is separate work. Under `-DEV_VERIFY_ELISION` the
    proven cell re-checks its bounds.
    """
    for p, dp in enumerate(stmts):
        if not (isinstance(dp, VarDecl) and getattr(dp, "op", "=") == "="):
            continue
        ln = getattr(dp, "init", None)
        if not (
            isinstance(ln, FieldAccess) and ln.field == "length" and isinstance(ln.obj, VarRef)
        ):
            continue
        hay, n = ln.obj.name, dp.name
        if not is_dynamic_array(resolved_of(types, ln.obj)):
            continue
        for q in range(p + 1, len(stmts)):
            outer = stmts[q]
            if not isinstance(outer, WhileStmt) or getattr(outer, "hot", False):
                continue
            shape = _window_shape(outer, n)
            if shape is None:
                continue
            i, bound, nl, inner, reads, i_incs, j_inc = shape
            between = stmts[p + 1 : q]
            if _count_refs(between, hay) or _a4_writes(between, n):
                _why(outer, "window: `%s` is named, or `%s` written, before the loop" % (hay, n))
                continue
            if not _window_start_ok(between, i):
                _why(outer, "window: `%s` does not start at a literal >= 0" % i)
                continue
            if (
                _count_refs(outer, hay) != _a4_subscript_refs(outer, hay)
                or _a4_count_writes(outer, hay)
                or _passed_bare(outer, hay)
            ):
                _why(outer, "window: `%s` is used other than as a read subscript" % hay)
                continue
            hay_reads = [r for r in reads if isinstance(r.obj, VarRef) and r.obj.name == hay]
            for r in hay_reads:
                # EXPLAIN-SITE bounds-elision a5-window ELIDED — 0 <= i + j <= n - 1.
                r.unchecked = True
            if hay_reads:
                _why(
                    outer,
                    "A5: ELIDED the bounds check of %d window read(s) of `%s`"
                    % (len(hay_reads), hay),
                )


def _window_shape(outer, n):
    """Does:    recognises the window scan's loops over a bound `n - nl`.
    When:    _rule_window_scan, for each WHILE after the cached length.
    Expects: outer: the outer WhileStmt. n: the name caching the haystack's length.
    Returns: (i, the bound, nl, (inner loop, j), the `hay[i + j]`-shaped reads, i's increment
             expressions, j's increment expression); None when the shape does not match.
    Mutates: nothing.
    Fails:   returns None for any other shape.
    Errors:  never.
    """
    c = outer.cond
    if not (isinstance(c, BinaryExpr) and c.op in ("<=", "<") and isinstance(c.left, VarRef)):
        return None
    i, bound = c.left.name, c.right
    if not (
        isinstance(bound, BinaryExpr)
        and bound.op == "-"
        and isinstance(bound.left, VarRef)
        and bound.left.name == n
        and isinstance(bound.right, VarRef)
    ):
        return None
    nl = bound.right.name
    body = getattr(outer, "body", None) or []
    if _a4_writes(body, n) or _a4_writes(body, nl):
        return None
    # INNER: `int32 j = 0` then `WHILE j < nl`, both top-level statements of OUTER.
    for k, st in enumerate(body):
        if not (
            isinstance(st, WhileStmt)
            and isinstance(st.cond, BinaryExpr)
            and st.cond.op == "<"
            and isinstance(st.cond.left, VarRef)
            and isinstance(st.cond.right, VarRef)
            and st.cond.right.name == nl
        ):
            continue
        j = st.cond.left.name
        decl = [d for d in body[:k] if isinstance(d, VarDecl) and d.name == j]
        if len(decl) != 1 or not _is_zero_lit(getattr(decl[0], "init", None)):
            continue
        after_decl = body[body.index(decl[0]) + 1 : k]
        if _a4_writes(after_decl, j) or _a4_writes(body[k + 1 :], j):
            continue
        ib = getattr(st, "body", None) or []
        if not ib or not _a4_is_unit_increment(ib[-1], j) or _a4_writes(ib[:-1], j):
            continue
        if _a4_writes(ib, i):
            continue
        # i: written only after INNER, only as `i = i + 1`, at OUTER's top level.
        if _a4_writes(body[: k + 1], i):
            continue
        incs: list = []
        if not _only_increment_writes(body[k + 1 :], i, incs) or len(incs) != 1:
            continue
        if any(_a4_writes(x, i) for x in body[k + 1 :] if _unit_increment(x, i) is None):
            continue
        reads: list = []
        for x in ib[:-1]:
            _window_reads(x, i, j, reads)
        if not reads:
            continue
        return i, bound, nl, (st, j), reads, incs, _unit_increment(ib[-1], j)
    return None


def _a4_is_unit_increment(st, v) -> bool:
    """Does:    recognises a unit increment of `v`: `v = v + 1`, `v++` or `++v`.
    When:    _window_shape.
    Expects: st: a statement. v: the variable's name.
    Returns: True for any of the three.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _unit_increment(st, v) is not None


def _window_reads(node, i, j, out) -> None:
    """Does:    collects every IndexExpr over a plain-name array whose index is exactly `i + j`,
             skipping the plan fields this pass stamps.
    When:    _window_shape; itself.
    Expects: node: a node, a list, or anything else. i, j: the two loop variables. out: the list to
             append to.
    Returns: nothing.
    Mutates: out.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    if isinstance(node, list):
        for x in node:
            _window_reads(x, i, j, out)
        return
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return
    if isinstance(node, IndexExpr) and isinstance(node.obj, VarRef):
        x = node.index
        if (
            isinstance(x, BinaryExpr)
            and x.op == "+"
            and isinstance(x.left, VarRef)
            and isinstance(x.right, VarRef)
            and x.left.name == i
            and x.right.name == j
        ):
            out.append(node)
    for f in dataclasses.fields(node):
        if f.name in (
            "fill_plan",
            "fill_index",
            "hoist_plan",
            "nd_hoist_plan",
            "hoist_start",
            "hoist_bound",
            "name_ref",
        ):
            continue
        _window_reads(getattr(node, f.name, None), i, j, out)


def _window_start_ok(between, i) -> bool:
    """Does:    tells whether `i` is declared in `between` with an integer literal >= 0 and not
             written after.
    When:    _rule_window_scan.
    Expects: between: the statements between the cached length and the loop. i: the outer variable.
    Returns: True when that holds; False when `i` is not declared there.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for k, d in enumerate(between):
        if isinstance(d, VarDecl) and d.name == i:
            v = const_int(getattr(d, "init", None))
            return v is not None and v >= 0 and not _a4_writes(between[k + 1 :], i)
    return False


# ── A3-ACC — the loop accumulator ────────────────────────────────────────────
def _a3_census(s, ctx) -> None:
    """Does:    prints one `A3CENSUS` line per (loop, accumulator) on stderr: how many accumulate
             SITES the variable has in this body, and the distinct addends.
    When:    _rule_a3_accumulator, under EV_A3_CENSUS=1.
    Expects: s: the WHILE loop. ctx: accumulator name -> declaration.
    Returns: nothing.
    Mutates: stderr.
    Fails:   never.
    Errors:  never.

    One `A3CENSUS` line per (loop, accumulator) on stderr: how many accumulate
    SITES the variable has in this body, and the distinct addends. Uses the
    prover's own `_accumulates`, so the census cannot be more generous than the
    thing it measures. Off unless EV_A3_CENSUS=1.

    Answers the question the A3 proof now turns on: a multi-site
    accumulator is proven against the SUM of its addends, so a change that
    silently grows the site count changes what must be proven. Measured
    on the corpus: 808 records, 803 single-site, 5 multi-site, of which
    2 had differing addends (DateTime `i` x8, UTFCodec `i` x2).
    """
    import sys
    from collections import defaultdict

    sites: dict = defaultdict(list)
    for acc, addend in _accumulates(getattr(s, "body", None) or [], ctx):
        sites[acc].append(_fmt_addend(addend))
    for acc, adds in sorted(sites.items()):
        print("A3CENSUS\t%s\t%d\t%s" % (acc, len(adds), ",".join(adds)), file=sys.stderr)


def _fmt_addend(e) -> str:
    """Does:    labels an addend expression briefly and stably: the literal when it is a constant,
             else the node kind — enough to see whether sites agree.
    When:    _a3_census.
    Expects: e: the addend expression.
    Returns: the literal as text, or `<Kind>`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    c = const_int(e)
    return str(c) if c is not None else "<%s>" % type(e).__name__


def _rule_a3_accumulator(s: WhileStmt, types, ctx: dict, n_enclosing: int = 1) -> None:
    """Does:    proves an accumulate `total = total + E` in `WHILE i < n DO { … }` cannot overflow
             `total`'s declared width across EVERY iteration, and marks every site of it unchecked.
    When:    _apply_rules, for a WhileStmt.
    Expects: s: the WhileStmt. types: the resolved expression types. ctx: accumulator name -> its
             local declaration. n_enclosing: the product of the enclosing loops' trip bounds.
    Returns: nothing.
    Mutates: each proven accumulate's `unchecked`; stderr, through _why, under
             EV_LOOP_ELISION_REPORT=1; stderr under EV_A3_CENSUS=1.
    Fails:   leaves every check when the guard is not counted, the bound is not a positive integer,
             the accumulator is not a local scalar of this body, is written by anything else, or an
             addend mentions it, or the result escapes the width.
    Errors:  never.

    THE PROOF. Let N bound the loop's trip count and E the per-iteration addend.
    After k <= N iterations `total` lies in
        [ lo(total0) + N*lo(E),  hi(total0) + N*hi(E) ]
    computed in exact integers. Elide when that whole interval fits T_total.
    A single int32-bounded loop over int32-valued addends gives 2^31 * 2^31 =
    2^62, inside int64 — so an int64 accumulator over int32 values ELIDES, and
    an int32 accumulator never does. Both are the honest answers.

    PRECONDITION A does the heavy lifting: the accumulator must be a plain LOCAL
    SCALAR declared in this method. That single requirement discharges aliasing
    entirely — scalars cannot alias in Envzn (the invariant hotloop_diagnostics
    already relies on) and no callee can reach a local scalar, which is why
    MODIFY calls in the body need no analysis here.

    The trip bound is the PRODUCT across enclosing loops and the addend the SUM across sites in one
    body: both over-approximations, the conservative direction.
    """
    var, bound = _counted_guard(s.cond)
    if var is None:
        return
    # N — the trip bound. `i` starts wherever, but the guard caps it at `bound`,
    # so the loop runs at most hi(RANGE(bound)) times. A non-integer bound gives
    # no N at all.
    bw = width_bounds(resolved_of(types, bound))
    if bw is None:
        return
    n_hi = value_range(bound, types).hi
    if n_hi <= 0:
        return
    # SOUNDNESS: the accumulate runs (enclosing loops) x (this loop) times. Using
    # only this loop's bound proved L2's `sum` elidable at N=2^31 when the true
    # count is rows*cols ~ 2^62 — an elision that would have dropped a real
    # overflow PANIC. The product is an over-approximation, hence conservative.
    n_hi = n_enclosing * n_hi
    if _A3_CENSUS:
        _a3_census(s, ctx)
    # SOUNDNESS: group by ACCUMULATOR, not by site. An accumulator may
    # be written at SEVERAL accumulate sites in one body — `DateTime` advances
    # `i` at eight, with addends 4/3/2/2/2/2/2/1 — and `_only_accumulate_writes`
    # admits that, because every write there IS an accumulate. Proving one site
    # in isolation and then stamping a node found by NAME (`_accum_expr` returned
    # the first `acc = acc + <anything>`, never matching the addend) could
    # discharge a bound computed for `+1` onto the node that adds `+4`. The
    # per-iteration delta is therefore the SUM over every site: control may pass
    # through any subset of them, so Sum(E_i) is the worst case. Exclusive
    # branches make that an over-approximation — the conservative direction, and
    # the same choice already made for nested loops (the PRODUCT of trip bounds).
    _sites: dict = {}
    for acc, addend in _accumulates(s.body, ctx):
        _sites.setdefault(acc, []).append(addend)
    for acc, addends in _sites.items():
        decl = ctx.get(acc)
        if decl is None:
            _why(s, "`%s` is not a local scalar declared in this method" % acc)
            continue
        tb = declared_width_bounds(getattr(decl, "type", None))
        if tb is None:
            continue
        # The accumulator must not be written by anything except the accumulate.
        if not _only_accumulate_writes(s.body, acc):
            _why(s, "`%s` is written in the body by something other than the accumulate" % acc)
            continue
        # E must not mention the accumulator (else the recurrence is not linear).
        if any(_mentions(a, acc) for a in addends):
            _why(s, "an addend mentions `%s`" % acc)
            continue
        _ranges = [value_range(a, types) for a in addends]
        e_lo = sum(r.lo for r in _ranges)
        e_hi = sum(r.hi for r in _ranges)
        s0 = value_range(decl.init, types) if decl.init is not None else None
        if s0 is None:
            continue
        lo = s0.lo + n_hi * e_lo
        hi = s0.hi + n_hi * e_hi
        if lo >= tb[0] and hi <= tb[1]:
            # Stamp EVERY site: the proof covers their combined contribution, so
            # each is individually safe. Stamping only one left the others
            # checked while the proof silently claimed to cover them.
            _stamped = 0
            for _node in _accum_exprs(s.body, acc):
                _node.unchecked = True
                _stamped += 1
            if _stamped:
                _why(
                    s,
                    "ELIDED accumulate `%s` (N<=%d, %d site(s), summed "
                    "addend in [%d,%d], result in [%d,%d] fits %s)"
                    % (acc, n_hi, _stamped, e_lo, e_hi, lo, hi, tb),
                )
        else:
            _why(s, "accumulate `%s` NOT proven: result in [%d,%d] escapes %s" % (acc, lo, hi, tb))


def _accumulates(stmts, ctx):
    """Does:    yields (name, addend) for every `x = x + E` in a block, and (name, 1) for every
             `x++`, STOPPING at a nested loop.
    When:    _rule_a3_accumulator and _a3_census; itself.
    Expects: stmts: the block's statements. ctx: unused here.
    Returns: a generator of pairs.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A nested loop is walked separately and its accumulates are proven against the multiplied trip
    bound. Recursing past it here would prove them against this loop's bound alone, which is the
    unsound reading.
    """
    for st in stmts:
        if _is_loop(st):
            continue
        if (
            isinstance(st, AssignStmt)
            and not st.chain
            and st.op == "="
            and isinstance(st.expr, BinaryExpr)
            and st.expr.op == "+"
            and isinstance(st.expr.left, VarRef)
            and st.expr.left.name == st.name
        ):
            yield (st.name, st.expr.right)
        x = getattr(st, "expr", None) if type(st).__name__ == "ExprStmt" else None
        if isinstance(x, UnaryExpr) and _unit_increment(st, getattr(x.expr, "name", "")):
            yield (x.expr.name, IntLit(value=1, text="1", bits=1))  # `acc++` adds one
        for block in _stmt_child_blocks(st):
            yield from _accumulates(block, ctx)


def _accum_exprs(stmts, acc):
    """Does:    yields EVERY `acc + E` BinaryExpr, and every `acc++` UnaryExpr, for accumulator
             `acc`: one per site.
    When:    _rule_a3_accumulator, stamping a proven accumulator; itself.
    Expects: stmts: the block's statements. acc: the accumulator's name.
    Returns: a generator of BinaryExpr and UnaryExpr nodes.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Replaces the singular `_accum_expr`, which returned the FIRST match. Matching is by
    accumulator NAME only, so with several sites the node returned need not be the one whose addend
    was proved; the caller now proves the summed contribution and stamps them all, which makes
    name-matching unambiguous again.
    """
    for st in stmts:
        if (
            isinstance(st, AssignStmt)
            and st.name == acc
            and not st.chain
            and st.op == "="
            and isinstance(st.expr, BinaryExpr)
            and st.expr.op == "+"
        ):
            yield st.expr
        inc = _unit_increment(st, acc)
        if isinstance(inc, UnaryExpr):
            yield inc  # `acc++`, the accumulate of one
        for block in _stmt_child_blocks(st):
            yield from _accum_exprs(block, acc)


def _only_accumulate_writes(stmts, acc: str) -> bool:
    """Does:    tells whether every statement named `acc` in a block, nested blocks included, is the
             accumulate `acc = acc + E` or `acc++`, and no other `++` / `--` touches `acc`.
    When:    _rule_a3_accumulator.
    Expects: stmts: the block's statements. acc: the accumulator's name.
    Returns: True when no other write is found.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for st in stmts:
        if isinstance(_unit_increment(st, acc), UnaryExpr):
            continue  # `acc++` is the accumulate `acc = acc + 1` (#705)
        # A `--`, or a `++` inside an expression, has no `name` and changes the accumulator
        # outside the proven sum.
        if _incdec_of(_own_parts(st), acc):
            return False
        if getattr(st, "name", None) == acc:
            if not (
                isinstance(st, AssignStmt)
                and not st.chain
                and st.op == "="
                and isinstance(st.expr, BinaryExpr)
                and st.expr.op == "+"
                and isinstance(st.expr.left, VarRef)
                and st.expr.left.name == acc
            ):
                return False
        for block in _stmt_child_blocks(st):
            if not _only_accumulate_writes(block, acc):
                return False
    return True


def _mentions(e, name: str) -> bool:
    """Does:    tells whether an expression mentions `name`, through its operands, object, index and
             call arguments.
    When:    _rule_a3_accumulator, testing each addend; itself.
    Expects: e: an expression. name: the name.
    Returns: True when a VarRef of that name is found.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(e, VarRef) and e.name == name:
        return True
    for attr in ("left", "right", "expr", "obj", "index"):
        c = getattr(e, attr, None)
        if c is not None and not isinstance(c, (str, int, float, bool)) and _mentions(c, name):
            return True
    for c in getattr(e, "args", None) or []:
        if _mentions(c, name):
            return True
    return False


# ── A1 — the induction-variable increment ────────────────────────────────────
def _rule_a1_induction_increment(s: WhileStmt, types) -> None:
    """Does:    proves the induction increment `i = i + 1` under `WHILE i < n` cannot overflow, and
             marks it unchecked.
    When:    _apply_rules, for a WhileStmt.
    Expects: s: the WhileStmt. types: the resolved expression types.
    Returns: nothing.
    Mutates: each proven increment's `unchecked`; stderr, through _why, under
             EV_LOOP_ELISION_REPORT=1.
    Fails:   leaves the check when the guard is not `i < n`, the bound has no integer-primitive
             type, `i` is written otherwise, there is no increment, or the increment's width
             differs from the bound's.
    Errors:  never.

    THE PROOF, and why it is restricted to `<`:
      reaching the increment means the guard held, so `i < n`, i.e. `i <= n - 1`.
      `n` is an integer primitive, so `n <= T.max`, giving `i <= T.max - 1` and
      therefore `i + 1 <= T.max`. Exact, no width arithmetic involved.

    `i <= n` IS NOT PROVABLE and is deliberately rejected: there the guard only
    gives `i <= n <= T.max`, so `i + 1` can be `T.max + 1` — which must still
    PANIC. That is not conservatism, it is the correct answer; a `<=` loop whose
    bound really is T.max overflows on its final increment and the developer is
    entitled to the panic. (It is also why s03's `WHILE i <= (n - nl)` does not
    elide. Reaching that shape soundly needs loop versioning — a pre-loop
    `bound < T.max` test that selects an unchecked body — which is later work,
    not a relaxation of this rule.)

    Only `c == 1` is admitted for now. A general positive literal `c` needs
    `i + c <= T.max`, i.e. `n - 1 + c <= T.max`, which holds only for `c <= 1`
    without bounding `n` further.
    """
    var, bound = _counted_guard(s.cond)
    if var is None:
        _why(
            s,
            "guard is not `i < n` (a bare var on the left, `<`, at line %s)"
            % getattr(s, "line", "?"),
        )
        return
    # The bound must be an integer primitive for `n <= T.max` to mean anything,
    # and the increment is proven against THAT width.
    wb = width_bounds(resolved_of(types, bound))
    if wb is None:
        _why(s, "loop bound has no integer-primitive type in expr_types")
        return
    # The loop variable must not be reassigned anywhere in the body other than by
    # the increment itself — any other write breaks the `i <= n - 1` fact.
    incs: list = []
    looped: list = []
    if not _only_increment_writes(s.body, var, incs, looped):
        _why(s, "`%s` is written in the body by something other than a unit increment" % var)
        return
    if not incs:
        _why(s, "no `%s = %s + 1` / `%s++` increment found in the body" % (var, var, var))
        return
    # ONE increment per iteration. The guard bounds `i` before the first; a second runs
    # from `i <= n` and can pass T.max (`i = i + 1  i = i + 1` at i = n - 1 = T.max - 1).
    # One inside a nested loop runs any number of times.
    if len(incs) != 1 or looped:
        _why(s, "`%s` is incremented more than once per iteration" % var)
        return
    (inc,) = incs
    # The increment's own result width must match the bound's, or the
    # `i <= n - 1 <= T.max - 1` chain is about a different T. A `++` has its operand's width.
    iw = width_bounds(resolved_of(types, inc.expr if isinstance(inc, UnaryExpr) else inc))
    if iw != wb:
        _why(s, "increment width %s != bound width %s" % (iw, wb))
        return
    inc.unchecked = True
    _why(s, "ELIDED the increment of `%s` (guard `%s < bound`, width %s)" % (var, var, wb))


def _rule_a1c_cstyle_step(s, types) -> None:
    """Does:    proves the step `i++` / `++i` / `i = i + 1` of a C-style `FOR (T i = …; i < n; i++)`
             cannot overflow, and marks it unchecked (#705).
    When:    _apply_rules, for a CStyleForStmt.
    Expects: s: the CStyleForStmt. types: the resolved expression types.
    Returns: nothing.
    Mutates: the step's `unchecked` (the `++` UnaryExpr, carried by build_ir as
             IrUnary.overflow_proven, or the `i + 1` BinaryExpr, as IrBinary.overflow_proven);
             stderr, through _why, under EV_LOOP_ELISION_REPORT=1.
    Fails:   leaves the check when the guard is not `i < n` on the declared variable, the bound
             has no integer-primitive type or a different width from `i`, the step is not a
             unit increment of `i`, or the condition or body writes `i`.
    Errors:  never.

    A1's proof, for the step instead of an in-body increment: the step runs only after a body
    entered with `i < n` held (a CONTINUE goes to the step from inside that body), and nothing
    else writes `i`, so `i <= n - 1 <= T.max - 1` and `i + 1 <= T.max`. `<=` is refused at
    _counted_guard, as for A1.
    """
    init = getattr(s, "init", None)
    var, bound = _counted_guard(getattr(s, "cond", None))
    if not isinstance(init, VarDecl) or var is None or var != init.name:
        _why(s, "C-style FOR guard is not `i < n` on its own variable")
        return
    e = _unit_increment(getattr(s, "step", None), var)
    if e is None:
        _why(s, "C-style FOR step is not `%s++`, `++%s` or `%s = %s + 1`" % (var, var, var, var))
        return
    wb = width_bounds(resolved_of(types, bound))
    if wb is None or width_bounds(resolved_of(types, getattr(e, "expr", None) or e)) != wb:
        _why(s, "C-style FOR bound has no integer type of `%s`'s width" % var)
        return
    incs: list = []
    if _incdec_of(s.cond, var) or not _only_increment_writes(s.body, var, incs) or incs:
        _why(s, "`%s` is written in the C-style FOR's condition or body" % var)
        return
    e.unchecked = True
    _why(s, "ELIDED the step of `%s` (guard `%s < bound`, width %s)" % (var, var, wb))


def _unit_step(st, var: str, sign: str):
    """Does:    recognises a statement that moves `var` by exactly one: `var = var + 1`, `var++`,
             `++var` for sign "+"; `var = var - 1`, `var--`, `--var` for sign "-". Each spelling is
             one rule (#705): proven, or checked, as the others are.
    When:    _unit_increment; _a4_is_unit_decrement.
    Expects: st: a statement. var: the variable's name. sign: "+" or "-".
    Returns: the node a proof stamps `unchecked` on: the `var ± 1` BinaryExpr, or the step
             UnaryExpr; None for any other statement.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(st, AssignStmt):
        e = st.expr
        if (
            st.name == var
            and not st.chain
            and st.op == "="
            and isinstance(e, BinaryExpr)
            and e.op == sign
            and isinstance(e.left, VarRef)
            and e.left.name == var
            and const_int(e.right) == 1
        ):
            return e
        return None
    u = getattr(st, "expr", None) if type(st).__name__ == "ExprStmt" else None
    if (
        isinstance(u, UnaryExpr)
        and u.op in (sign * 2 + "post", sign * 2 + "pre")
        and isinstance(u.expr, VarRef)
        and u.expr.name == var
    ):
        return u
    return None


def _unit_increment(st, var: str):
    """Does:    recognises a statement that adds exactly one to `var`: `var = var + 1`, `var++` or
             `++var`. The three are one rule (#705): each is proven, or checked, as the others are.
             _unit_step(st, var, "+").
    When:    _only_increment_writes, _only_accumulate_writes, _accumulates, _accum_exprs,
             _rule_a1c_cstyle_step, _window_shape and _a4_is_unit_increment.
    Expects: st: a statement. var: the variable's name.
    Returns: the node a proof stamps `unchecked` on: the `var + 1` BinaryExpr, or the `++`
             UnaryExpr; None for any other statement.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _unit_step(st, var, "+")


def _own_parts(st) -> list:
    """Does:    lists a statement's own field values, leaving out its nested blocks.
    When:    _only_increment_writes and _only_accumulate_writes, so _incdec_of reads only the
             statement's own expressions and leaves the nested statements to their recursion.
    Expects: st: a statement.
    Returns: every dataclass field value of `st` that is not one of the blocks _stmt_child_blocks
             yields for it (a statement list, or a field holding a statement with a body).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not _dc.is_dataclass(st) or isinstance(st, type):
        return []
    blocks = list(_stmt_child_blocks(st))
    out = []
    for f in _dc.fields(st):
        v = getattr(st, f.name, None)
        if not any(v is b or (len(b) == 1 and v is b[0]) for b in blocks):
            out.append(v)
    return out


def _incdec_of(node, var: str) -> bool:
    """Does:    tells whether a `++` / `--` on `var` appears under a node.
    When:    _only_increment_writes and _only_accumulate_writes, for each statement's own
             expressions; _rule_a1c_cstyle_step, on the condition.
    Expects: node: an AST node, a list of them, or any field value. var: the variable.
    Returns: True when a UnaryExpr `++` / `--` (prefix or postfix) of the bare VarRef `var` is
             found under it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(node, UnaryExpr):
        if (
            node.op in ("++post", "++pre", "--post", "--pre")
            and isinstance(node.expr, VarRef)
            and node.expr.name == var
        ):
            return True
    if isinstance(node, (list, tuple)):
        return any(_incdec_of(x, var) for x in node)
    if not _dc.is_dataclass(node) or isinstance(node, type):
        return False
    return any(_incdec_of(getattr(node, f.name, None), var) for f in _dc.fields(node))


def _why(s, msg: str) -> None:
    """Does:    reports a proof outcome on stderr, under EV_LOOP_ELISION_REPORT=1.
    When:    every rule in this file, on success and on failure.
    Expects: s: the statement, for its line. msg: the outcome.
    Returns: nothing.
    Mutates: stderr.
    Fails:   says nothing unless the switch is on.
    Errors:  never.

    The automatic pass never speaks on failure (unprovable is the normal case), but a developer
    asking "why did this loop not get optimized?" needs an answer, and that question is exactly what
    the drafted hotloop-report design exists to serve.
    """
    if _REPORT:
        import sys

        print("loop_elision: line %s: %s" % (getattr(s, "line", "?"), msg), file=sys.stderr)


def _counted_guard(cond):
    """Does:    reads a counted guard `i < n`.
    When:    _rule_a2_read, _fill_loop_shape, _rule_a3_accumulator, _rule_a1_induction_increment,
             _trip_bound and _survey_a2.
    Expects: cond: a condition, or None.
    Returns: (name, bound expression); (None, None) for anything else.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `<=` is rejected here, at the single place the guard is interpreted, so no later rule can
    accidentally inherit the weaker fact.
    """
    if not isinstance(cond, BinaryExpr) or cond.op != "<":
        return (None, None)
    if not isinstance(cond.left, VarRef):
        return (None, None)
    return (cond.left.name, cond.right)


def _only_increment_writes(
    stmts, var: str, out: list, looped: list | None = None, _in_loop: bool = False
) -> bool:
    """Does:    tells whether every write to `var` in a block is a unit increment (`var = var + 1`,
             `var++` or `++var`), collecting those increments.
    When:    _rule_a2_read, _rule_a1_induction_increment, _rule_a1c_cstyle_step, _window_shape and
             _survey_a2; itself.
    Expects: stmts: the block's statements. var: the loop variable. out: the list to append each
             increment's node to (see _unit_increment). looped: when given, the list to append
             each increment that sits inside a nested loop to (it may run many times per
             iteration). _in_loop: internal, True below a nested loop.
    Returns: True when no other write is found.
    Mutates: out; looped.
    Fails:   returns False for any other assignment, a `--`, a `++` inside an expression
             (`a[i++]`), or any nested-scope write: a reassigned loop variable has no provable
             range.
    Errors:  never.
    """
    for s in stmts:
        inc = _unit_increment(s, var)
        if inc is not None:
            out.append(inc)
            if _in_loop and looped is not None:
                looped.append(inc)
            continue
        if isinstance(s, AssignStmt) and s.name == var and not s.chain:
            return False  # some other write to the loop variable
        # Compound self-assignment forms are not the proven shape.
        if getattr(s, "name", None) == var and type(s).__name__ in (
            "SelfAssignStmt",
            "MultiAssignStmt",
        ):
            return False
        # A `--`, or a `++` inside an expression, has no `name`: any one on `var` in this
        # statement's own expressions is a write the proof does not model (#705).
        if _incdec_of(_own_parts(s), var):
            return False
        inner = _in_loop or _is_loop(s)
        for block in _stmt_child_blocks(s):
            if not _only_increment_writes(block, var, out, looped, inner):
                return False
    return True


# `_stmt_child_blocks` is imported from hotloop_diagnostics at the top of this
# module, not defined here. See the note there.


def _local_scalar_decls(stmts):
    """Does:    yields every VarDecl in a body, at any nesting depth, whose declared type is an
             integer primitive and whose binding op is a plain `=`.
    When:    elide_loops, building the accumulator candidates; itself.
    Expects: stmts: the body's statements.
    Returns: a generator of VarDecl nodes.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `:=` (move / deep copy) and `=@` (non-owning bind) are excluded: neither is a plain scalar value
    slot.
    """
    for st in stmts:
        if (
            isinstance(st, VarDecl)
            and st.op == "="
            and declared_width_bounds(getattr(st, "type", None))
        ):
            yield st
        for block in _stmt_child_blocks(st):
            yield from _local_scalar_decls(block)


_LOOP_TYPES = (
    "WhileStmt",
    "ForStmt",
    "CStyleForStmt",
    "ForInStmt",
    "ForEachStmt",
    "DoWhileStmt",
    "RepeatStmt",
    "UntilStmt",
    "LoopIterStmt",
    "NdForEachStmt",
)


def _is_loop(s) -> bool:
    """Does:    tells whether a statement is a loop.
    When:    _accumulates and _trip_bound.
    Expects: s: a statement.
    Returns: True for any loop statement kind in _LOOP_TYPES.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return type(s).__name__ in _LOOP_TYPES


def _trip_bound(s, types) -> int:
    """Does:    bounds from above how many times a statement's body runs, for the enclosing product.
    When:    _walk_stmts, on entering each statement's blocks.
    Expects: s: a statement. types: the resolved expression types.
    Returns: 1 for a non-loop; hi(RANGE(n)) for a counted `WHILE i < n` with a positive integer
             bound; 2^63 for any other loop, which saturates the product so every enclosing proof
             fails closed.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not _is_loop(s):
        return 1
    if isinstance(s, WhileStmt):
        var, bound = _counted_guard(s.cond)
        if var is not None and width_bounds(resolved_of(types, bound)) is not None:
            hi = value_range(bound, types).hi
            if hi > 0:
                return hi
    return 1 << 63  # unbounded: saturates the product, fails closed


# ── A2 survey (measurement only — stamps nothing) ────────────────────────────
def _survey_a2(s) -> None:
    """Does:    tallies the bounds-elision candidates at one loop, stamping nothing.
    When:    _apply_rules, under EV_LOOP_ELISION_SURVEY=1.
    Expects: s: a statement.
    Returns: nothing.
    Mutates: stderr: one `A2SURVEY` line per counted loop.
    Fails:   prints nothing for a statement that is not a counted loop or whose loop variable is
             reassigned.
    Errors:  never.

    A candidate is a subscript READ whose index is affine in the loop variable
    over an array that is never written / aliased / method-called in the body —
    the same four conditions hotloop_diagnostics._prove_for enforces, reused
    verbatim so the survey cannot be more optimistic than the real prover.

    Emits one `A2SURVEY` line per loop on stderr; the caller aggregates.
    """
    import sys
    from compiler.analyze.hotloop_diagnostics import (
        _collect,
        _NOT_AFFINE,
        _array_key,
    )
    from compiler.common.ast_nodes import ForStmt

    var = None
    kind = ""
    if isinstance(s, ForStmt):
        # the shape hotloop already proves: `FOR i = 0 UNTIL n`
        if (
            _is_zero_lit(getattr(s, "from_expr", None))
            and getattr(s, "exclusive", False)
            and getattr(s, "step", None) is None
        ):
            var, kind = s.var, "FOR"
    elif isinstance(s, WhileStmt):
        v, _b = _counted_guard(s.cond)
        if v is not None:
            var, kind = v, "WHILE"
    if var is None:
        return

    subs: list = []
    unsafe: set = set()
    written: set = set()
    for st in getattr(s, "body", None) or []:
        _collect(st, var, subs, unsafe, written)
    # A WHILE loop's increment IS a write to the loop variable, so `written`
    # always contains it — checking membership blindly (as a FOR loop can) threw
    # away every WHILE loop and reported zero. Accept exactly the increment.
    if kind == "WHILE":
        incs: list = []
        if not _only_increment_writes(getattr(s, "body", None) or [], var, incs):
            return
    elif var in written:
        return  # loop variable reassigned: no provable range

    ok = 0
    blocked_affine = 0
    blocked_mutated = 0
    for _ix, arr_ref, off in subs:
        if off is _NOT_AFFINE:
            blocked_affine += 1
        elif (_array_key(arr_ref) or "\x00") in unsafe:
            blocked_mutated += 1
        else:
            ok += 1
    print(
        "A2SURVEY kind=%s ok=%d nonaffine=%d mutated=%d"
        % (kind, ok, blocked_affine, blocked_mutated),
        file=sys.stderr,
    )


def _is_zero_lit(e) -> bool:
    """Does:    tells whether an expression is the integer constant 0.
    When:    _rule_a2_read, _fill_loop_shape, _window_shape and _survey_a2.
    Expects: e: an expression, or None.
    Returns: True when const_int gives 0.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return const_int(e) == 0
