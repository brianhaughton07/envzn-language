# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/hotloop_diagnostics.py — HOTLOOP bounds-check-hoisting proof.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A `HOTLOOP FOR i = 0 UNTIL n { … }` (I.H) asks the compiler to HOIST the
#   per-element array bounds checks in the body to ONE up-front range check per
#   array. This pass proves that is sound and, on success, annotates the AST
#   (`IndexExpr.unchecked` on each hoistable subscript + `ForStmt.hoist_plan`)
#   for build_ir. If it cannot prove soundness, nothing is hoisted: the loop
#   compiles with every check, marked `hotloop_unproven` so the automatic rules
#   (loop_elision) treat it as unannotated. HOTLOOP IS A SUGGESTION: an
#   unprovable one is SILENT, not an error — the reason is for the future
#   `evc --explain` (the EXPLAIN-SITE markers).
#   The memory-safety floor is never traded either way: an unproven loop keeps
#   its checks, and a proof stamps NOTHING unless every read in the loop passes.
#
#   MAXIMALLY CONSERVATIVE by design (sound over permissive — a wrong ACCEPT is
#   an OOB hole; an over-reject only keeps a check). A subscript is hoistable only when:
#     • the loop is a simple counted range `i = 0 UNTIL n` (start 0, UNTIL, no STEP);
#     • the loop variable `i` is never assigned in the body;
#     • the index is affine in `i` with unit stride — `i`, `c + i`, or `i + c`
#       where `c` does not mention `i`;
#     • the array is a bare local/param name (a `VarRef`) that appears in the body
#       ONLY as the object of such a read subscript — never written (`arr[j] = …`),
#       reassigned, used as a `.field`/method receiver, or passed as a call arg
#       (any of which could change its length and stale the hoisted check).
#   Everything else is unproven. Non-unit stride and WHILE / C-style HOTLOOP are
#   deferred (unproven) in V1.
#
#   N-D works the same way: `HOTLOOP FOR (i, j) IN g` and N-D reads in a hot
#   counted FOR are proven by loop_elision's A2-nd rules, and what they cannot
#   prove KEEPS ITS CHECK — no E5027. HOTLOOP there is a suggestion; memory
#   safety is never what gives.
#   Each such decision carries an `EXPLAIN-SITE` marker for a future --explain.
# ─────────────────────────────────────────────────────────────────────────────
"""HOTLOOP hoist proof, I.H — a suggestion: what it cannot prove keeps its checks."""

from __future__ import annotations

import copy
import dataclasses

from compiler.analyze.control_flow_scope import executable_bodies, index_for

from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.type_reading import head_name, is_dynamic_array
from compiler.common.spans import stamp_like
from compiler.common.ast_nodes import (
    INTEGER_LITERALS,
    ForStmt,
    IndexExpr,
    IndexedAssignStmt,
    AssignStmt,
    MultiAssignStmt,
    BinaryExpr,
    UnaryExpr,
    VarRef,
    IntLit,
    restamp_nids,
    FieldAccess,
    SelfRef,
    SelfAssignStmt,
    MethodCallExpr,
    NdForEachStmt,
)


def _array_key(obj):
    """Does:    names the array an IndexExpr subscripts, as a canonical key.
    When:    _collect and _prove_for in this pass; loop_elision's proofs, which share it.
    Expects: obj: the subscripted object expression.
    Returns: a bare `VarRef`'s name; a field path as a dotted key, rooted at SELF
             (`.data`, `.a.b`) or at a local (`v.data`); None for any other shape.
    Mutates: nothing.
    Fails:   returns None for a shape this pass will not reason about.
    Errors:  never.

    Field-backed arrays are 137 of the kernel's 266 HOTLOOP subscripts (VarRef is the other
    129), and every text/binary class keeps its payload in `.data`, so refusing them left the
    majority of hot loops silently unoptimised: `subs` came back empty, which is neither a
    rejection nor a proof — the loop was invisible to the pass.
    """
    if isinstance(obj, VarRef):
        return obj.name
    parts: list = []
    node = obj
    while isinstance(node, FieldAccess):
        parts.append(node.field)
        node = node.obj
    if not parts:
        return None
    if node is None or isinstance(node, SelfRef):
        return "." + ".".join(reversed(parts))
    if isinstance(node, VarRef):
        return node.name + "." + ".".join(reversed(parts))
    return None


def _self_field_key(field: str, chain) -> str:
    """Does:    spells a `SelfAssignStmt` target the way _array_key spells a field path:
             `.field.chain…`.
    When:    _collect, marking a written self field unsafe; loop_elision.
    Expects: field: the first field name. chain: the further names, or None.
    Returns: the dotted key.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return "." + ".".join([field] + [c for c in (chain or [])])


def _calls_on_self(node) -> bool:
    """Does:    tests whether a subtree calls a method on SELF, explicitly or implicitly.
    When:    _prove_for, for a field-backed array; loop_elision; itself, recursively.
    Expects: node: an AST node, a list, or None.
    Returns: True when any MethodCallExpr has no receiver or a SelfRef receiver.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    THE EXTRA CONDITION FIELD-BACKED ARRAYS NEED. The proof leans on "scalars cannot alias in
    Envzn, so a `written` check is sound" — true for a LOCAL array, because any mutation must
    NAME it. It is NOT true for a self field: `->append(x)` can grow `.data` without ever
    mentioning it, so a range hoisted before the loop would go stale and the unchecked reads
    would run off the end. An analysis that licenses REMOVING a check must fail CLOSED, so any
    call reachable from SELF disqualifies the loop rather than being modelled.
    """
    if node is None:
        return False
    if isinstance(node, list):
        return any(_calls_on_self(x) for x in node)
    if isinstance(node, MethodCallExpr):
        recv = getattr(node, "obj", None)
        if recv is None or isinstance(recv, SelfRef):
            return True
    for child in _dataclass_children(node):
        if _calls_on_self(child):
            return True
    return False


# Sentinel: an index expression that is not affine-in-`i` with unit stride.
_NOT_AFFINE = object()


def diagnose_hotloops(program, src: str | None = None, index=None) -> None:
    """Does:    proves every HOTLOOP in every executable body; an unprovable one keeps its
             checks.
    When:    the analyzer pipeline's `hotloop` pass (pipeline_definition); tests
             (test_performance_family_reach, test_proven_at_elision, test_proven_fill,
             test_a4_dominated_writes).
    Expects: program: the analyzed Program. src: unused; each class's own file is passed on.
             index: the pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: the loops and subscripts it proves or gives up on, through _walk_stmts.
    Fails:   an unprovable HOTLOOP is silent: it is marked `hotloop_unproven` and keeps every
             check (HOTLOOP is a suggestion, never an error).
    Errors:  never.

    Scope is `control_flow_scope.executable_bodies` — METHOD, INIT, extra INIT, CONVERSIONS
    operator and CLEANUP. A HOTLOOP in a body this skipped would fail SAFE — elision is gated
    on the obligations a proof writes, so the loop would keep every check — but the annotation,
    and the automatic rules, would never reach it. The resolved type table feeds only the N-D
    rules; without it they prove nothing and keep every check.
    """
    # The nid-keyed resolved type table. The 1-D proof never needed it; the N-D
    # rules do (is this receiver an N-D array, what is its fixed shape). Absent →
    # the N-D rules prove nothing and keep every check.
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    types = resolved_table(program, index) or {}
    for _owner, c, body in executable_bodies(index):
        _walk_stmts(body, getattr(c, "source_file", "") or "", types)


def _walk_stmts(stmts, src: str, types=None) -> None:
    """Does:    proves each HOTLOOP in a statement list and its nested blocks.
    When:    diagnose_hotloops, for each body; itself, for each nested block.
    Expects: stmts: a statement list. src: the class's file. types: the resolved type table,
             or None.
    Returns: nothing.
    Mutates: a hot counted FOR, through _prove_for, or its `hotloop_unproven` when the proof
             fails; a WHILE / C-style HOTLOOP's `hotloop_unproven` (not provable in V1); an
             N-D coordinate walk, through loop_elision's _rule_a2_nd_coord.
    Fails:   a failed proof is caught and leaves the loop with every check, handed to the
             automatic rules (loop_elision) as if it were not annotated.
    Errors:  never.
    """
    for k, s in enumerate(stmts):
        # A hot FOR is proven here; anything hot that is not a counted FOR range
        # is out of scope in V1 and rejected.
        if getattr(s, "hot", False):
            if isinstance(s, ForStmt):
                try:
                    _prove_for(s, src, types or {}, stmts[:k])
                except _Unproven:
                    # HOTLOOP IS A SUGGESTION: a loop the proof
                    # cannot establish compiles, keeps every check, and is handed
                    # back to the automatic rules as if it were not annotated
                    # (`loop_elision` reads this mark). Why it was not proven is
                    # for the future `evc --explain`, not an error.
                    # EXPLAIN-SITE bounds-elision hotloop KEPT-CHECKS
                    s.hotloop_unproven = True
            elif isinstance(s, NdForEachStmt):
                # HOTLOOP over the coordinate walk. A SUGGESTION:
                # what the proof cannot establish keeps its check — no E5027.
                # EXPLAIN-SITE bounds-elision hotloop-nd-coord ELIDED|KEPT-CHECKS —
                # the developer asked; `_rule_a2_nd_coord` decides and says which.
                from compiler.analyze.loop_elision import _rule_a2_nd_coord

                _rule_a2_nd_coord(s, types or {}, hot=True)
            else:
                # A WHILE / C-style HOTLOOP is not provable in V1 — the same
                # suggestion, kept checks, no error.
                # EXPLAIN-SITE bounds-elision hotloop KEPT-CHECKS — not a counted FOR
                s.hotloop_unproven = True
        # Recurse into every nested statement block so a HOTLOOP inside an IF /
        # loop / block is still reached.
        for block in _stmt_child_blocks(s):
            _walk_stmts(block, src, types)


def _prove_for(s: ForStmt, src: str, types=None, prev=()) -> None:
    """Does:    proves a hot counted FOR's 1-D reads can run behind one up-front range check
             per array, and stamps them; then tries its N-D reads.
    When:    _walk_stmts, for each FOR marked hot.
    Expects: s: the ForStmt. src: its file. types: the resolved type table, or None. prev:
             the statements before it in its block.
    Returns: nothing.
    Mutates: on success, each read IndexExpr's `unchecked` (and its `c + i` sum's, through
             _prove_offset_add) and `s.hoist_plan`, a list of independent (array, offset)
             copies with fresh nids; `s.nd_hoist_plan` when the bound is pure and the body
             cannot exit early. With EV_HOT2 set, prints its reasoning to stderr.
    Fails:   raises _Unproven, through _reject, before stamping anything, when: the range is
             not `0 UNTIL n` with no STEP; the loop variable, the bound or an offset is
             written in the body; an index is not affine with unit stride; an array is used
             other than as a read subscript; or an array is a field and the body calls a
             method on SELF.
    Errors:  _Unproven, which _walk_stmts catches.

    All or nothing: every read must pass before any is stamped, since a failed proof no longer
    stops the build, and a read stamped `unchecked` before a later one failed would run with
    no range check behind it. A range check loop_elision proves can never fire
    (d2-static) is left out of the plan. The N-D part is a suggestion too: an N-D read it
    cannot prove keeps its check.
    """
    var = s.var
    if not (
        _is_zero(s.from_expr)
        and getattr(s, "exclusive", False)
        and getattr(s, "step", None) is None
    ):
        _reject(
            s,
            src,
            "HOTLOOP requires a simple counted range `i = 0 UNTIL n` "
            "(start 0, UNTIL, no STEP) so the index range is provable",
        )
    subs: list = []  # (IndexExpr, VarRef array, offset_ast | _NOT_AFFINE)
    unsafe: set = set()  # array names used in any non-read-subscript position
    written: set = set()  # scalar names actually assigned / ++ / -- in the body
    for st in s.body:
        _collect(st, var, subs, unsafe, written)
    # (2) the loop variable must not be reassigned — else its range is not [0, n).
    if var in written:
        _reject(
            s,
            src,
            f"the loop variable `{var}` is assigned in the body, so its "
            f"range would no longer be `[0, n)`",
        )
    # (3) the bound must be loop-invariant — the C++ `i < n` re-evaluates `n` every
    # iteration, so a growing `n` would run past what the up-front check covered.
    if _var_names(s.to_expr) & written:
        _reject(
            s,
            src,
            "the loop bound is modified in the body, so the number of "
            "iterations is not fixed and the hoisted range is not sound",
        )
    import os as _o

    if _o.environ.get("EV_HOT2"):
        print(
            f"[hot2] prove_for subs={len(subs)} keys={[_array_key(a) for (_i, a, _o2) in subs]} "
            f"unsafe={sorted(unsafe)[:5]}",
            file=__import__("sys").stderr,
        )
    # PHASE 1 — every read must pass before ANY is stamped. A failed proof is not
    # an error that stops the build (HOTLOOP is a suggestion), so a read stamped
    # `unchecked` before a later one failed would be left
    # unchecked with no hoisted range check behind it: an out-of-bounds read.
    # All or nothing.
    for ix, arr_ref, off in subs:
        if _o.environ.get("EV_HOT2"):
            _k = _array_key(arr_ref)
            print(
                f"[hot2] iter key={_k} affine={off is not _NOT_AFFINE} "
                f"offWritten={bool(_var_names(off) & written)} "
                f"inUnsafe={_k in unsafe} "
                f"selfCall={_calls_on_self(s.body) if (_k or '').startswith('.') else 'n/a'}",
                file=__import__("sys").stderr,
            )
        if off is _NOT_AFFINE:
            _reject(
                s,
                src,
                "an indexed access is not an affine `arr[i]` / `arr[c + i]` "
                "in the loop variable, so its range cannot be hoisted",
            )
        # (4a) the offset must be loop-invariant (scalars cannot alias in Envzn, so a
        # `written` check is sound); (4b) the array must not be mutated / aliased.
        if _var_names(off) & written:
            _reject(
                s,
                src,
                "the index offset is modified in the body, so the access "
                "range is not fixed and cannot be hoisted",
            )
        _akey = _array_key(arr_ref)
        if _akey in unsafe:
            _reject(
                s,
                src,
                f"the array `{_akey}` is written or used non-read in "
                f"the body, so its length may change and the hoisted check "
                f"would be stale",
            )
        # A FIELD-BACKED array can be mutated by a call that never names it, so
        # any call on SELF disqualifies the loop. Fails CLOSED: an over-reject
        # only leaves the check standing, which is where this shape already was.
        if _akey.startswith(".") and _calls_on_self(s.body):
            _reject(
                s,
                src,
                f"the array `{_akey}` is a field and the body calls a method "
                f"on SELF, which could change its length without naming it — "
                f"so the hoisted range cannot be proven stable",
            )
    # PHASE 2 — the proof holds for every read: stamp them and build the plan.
    plan: list = []
    seen: set = set()
    for ix, arr_ref, off in subs:
        _akey = _array_key(arr_ref)
        ix.unchecked = True
        _prove_offset_add(ix, var, types)
        # EXPLAIN-SITE bounds-elision hotloop ELIDED — the developer asked and the
        # proof holds: this read runs unchecked behind the loop's up-front check.
        if _o.environ.get("EV_HOT2"):
            print(
                f"[hot2] STAMPED {_akey} nid={getattr(ix, 'nid', None)}",
                file=__import__("sys").stderr,
            )
        key = (_akey, _offset_key(off))
        if key not in seen:
            seen.add(key)
            from compiler.analyze.loop_elision import _discharged_1d

            if _discharged_1d(s, arr_ref, _akey, off, s.to_expr, types or {}, prev) is not None:
                # EXPLAIN-SITE bounds-elision d2-static DISCHARGED — the up-front
                # check could never fire, so it is not emitted.
                continue
            # Store INDEPENDENT copies (fresh nids) — the plan is lowered by
            # build_ir at a second site (the hoist check), so referencing the
            # body's own nodes would double-count them in the nid-uniqueness walk.
            plan.append((restamp_nids(copy.deepcopy(arr_ref)), restamp_nids(copy.deepcopy(off))))
    # A HOTLOOP with no hoistable subscript is harmless (no floor concern) — leave
    # it with an empty plan (build_ir emits it as an ordinary loop).
    s.hoist_plan = plan
    # N-D reads in a hot counted FOR (D5): the automatic A2-nd-range proof, under
    # the same restrictions (pure bound, exit-free body, unconditional reads).
    # A SUGGESTION, unlike the 1-D proof above: an N-D read it cannot prove keeps
    # its checks — no E5027.
    from compiler.analyze.loop_elision import (
        _a2_nd_range,
        _has_early_exit,
        _pure,
    )

    if _pure(s.to_expr, types or {}) and not _has_early_exit(s.body, _stmt_child_blocks):
        # EXPLAIN-SITE bounds-elision hotloop-nd-range ELIDED|KEPT-CHECKS — each
        # N-D read `_a2_nd_range` proves is stamped; the rest keep their checks.
        s.nd_hoist_plan = _a2_nd_range(s, var, s.to_expr, s.body, written, types or {})
    # else: EXPLAIN-SITE bounds-elision hotloop-nd-range KEPT-CHECKS — the bound
    # is not side-effect-free or the body can exit early, so no N-D read is hoisted.


# ── the body walk ────────────────────────────────────────────────────────────
def _collect(node, var, subs, unsafe, written) -> None:
    """Does:    classifies every name in a loop body by how it is used.
    When:    _prove_for, over the body; loop_elision; itself, recursively.
    Expects: node: an AST node, a list, or None. var: the loop variable. subs, unsafe,
             written: the collections to fill.
    Returns: nothing.
    Mutates: subs, one (IndexExpr, array object, offset) per read subscript over a bare name
             or field path; unsafe, every array name or field path in any other position
             (written, reassigned, a receiver, an argument), since its length may change;
             written, every scalar assigned or `++` / `--`.
    Fails:   never.
    Errors:  never.

    The one safe position is the `obj` of a read IndexExpr.
    """
    if node is None:
        return
    if isinstance(node, list):
        for x in node:
            _collect(x, var, subs, unsafe, written)
        return

    if isinstance(node, IndexExpr):
        obj, idx = node.obj, node.index
        # A leaf read subscript over a bare array NAME or a FIELD PATH — a hoist
        # candidate either way. (Chained `arr[i][j]` is illegal (E2124); N-D is
        # MultiIndexExpr, not this node — so the obj here is always a 1-D
        # value/object array.)
        if _array_key(obj) is not None:
            subs.append((node, obj, _affine_offset(idx, var)))
        else:
            _collect(obj, var, subs, unsafe, written)  # complex obj → its refs are "used"
        _collect(idx, var, subs, unsafe, written)
        return

    if isinstance(node, IndexedAssignStmt):
        # A WRITE subscript `arr[…] = …` — the array is mutated (a HWM write can
        # grow it), so its name is unsafe.
        tgt = node.target
        if isinstance(tgt, IndexExpr) and (_tk := _array_key(tgt.obj)) is not None:
            unsafe.add(_tk)
            _collect(tgt.index, var, subs, unsafe, written)
        else:
            _collect(tgt, var, subs, unsafe, written)
        _collect(getattr(node, "expr", None), var, subs, unsafe, written)
        return

    if isinstance(node, SelfAssignStmt):
        # `.field = …` / `.field.sub = …` — the field may be a reassigned array.
        unsafe.add(_self_field_key(node.field, getattr(node, "chain", None)))
        _collect(getattr(node, "expr", None), var, subs, unsafe, written)
        return
    if isinstance(node, FieldAccess):
        # A field path in any NON-subscript position: its length may change.
        _fk = _array_key(node)
        if _fk is not None:
            unsafe.add(_fk)
        else:
            _collect(node.obj, var, subs, unsafe, written)
        return
    if isinstance(node, AssignStmt):
        unsafe.add(node.name)  # an assigned name may be a reassigned array too
        written.add(node.name)
        _collect(getattr(node, "expr", None), var, subs, unsafe, written)
        return

    if isinstance(node, MultiAssignStmt):
        for nm in [getattr(node, "name", None)] + list(getattr(node, "extra_names", []) or []):
            if nm:
                unsafe.add(nm)
                written.add(nm)
        _collect(getattr(node, "rhs", None), var, subs, unsafe, written)
        return

    if isinstance(node, UnaryExpr) and getattr(node, "op", None) in ("++", "--"):
        tgt = getattr(node, "expr", None)
        if isinstance(tgt, VarRef):
            written.add(tgt.name)
        _collect(tgt, var, subs, unsafe, written)
        return

    if isinstance(node, VarRef):
        unsafe.add(node.name)
        return

    for child in _dataclass_children(node):
        _collect(child, var, subs, unsafe, written)


def _var_names(node) -> set:
    """Does:    collects the VarRef names in a subtree.
    When:    _prove_for, testing the bound and each offset for loop invariance against the
             `written` set; loop_elision.
    Expects: node: an AST node, a list, or None.
    Returns: the set of names; empty when there are none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: set = set()

    def _w(n):
        """Does:    adds the VarRef names under one node to the enclosing `out`.
        When:    _var_names; itself, recursively.
        Expects: n: an AST node, a list, or any other value.
        Returns: nothing.
        Mutates: _var_names' `out` set.
        Fails:   never.
        Errors:  never.
        """
        if isinstance(n, VarRef):
            out.add(n.name)
        elif isinstance(n, list):
            for x in n:
                _w(x)
        elif dataclasses.is_dataclass(n):
            for f in dataclasses.fields(n):
                _w(getattr(n, f.name, None))

    _w(node)
    return out


def _dataclass_children(node):
    """Does:    yields a node's child nodes and lists, field by field.
    When:    _calls_on_self and _collect, for kinds with no branch of their own; loop_elision.
    Expects: node: any value.
    Returns: a generator of the dataclass-valued and list-valued fields; nothing for a value
             that is not a dataclass.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not dataclasses.is_dataclass(node):
        return
    for f in dataclasses.fields(node):
        v = getattr(node, f.name, None)
        if isinstance(v, list) or dataclasses.is_dataclass(v):
            yield v


def _stmt_child_blocks(s):
    """Does:    yields a statement's nested statement lists (the bodies of IF, loops, blocks,
             TRY, MATCH arms, …) so the HOTLOOP walk reaches nested loops.
    When:    _walk_stmts; _prove_for, for loop_elision's early-exit test; loop_elision;
             tests/test_stmt_walk_reach.py, tests/test_stmt_walk_attrs.py.
    Expects: s: a statement.
    Returns: a generator of lists: each non-empty list field whose items all look like
             statements, and each dataclass field with a `body`, wrapped in a list.
    Mutates: nothing.
    Fails:   yields nothing for a value that is not a dataclass.
    Errors:  never.
    """
    if not dataclasses.is_dataclass(s):
        return
    for f in dataclasses.fields(s):
        v = getattr(s, f.name, None)
        if (
            isinstance(v, list)
            and v
            and all(dataclasses.is_dataclass(x) and _looks_like_stmt(x) for x in v)
        ):
            yield v
        elif dataclasses.is_dataclass(v) and hasattr(v, "body"):
            yield [v]


def _looks_like_stmt(x) -> bool:
    # Cheap heuristic: statements carry a body / expr / a line; expressions carry
    # nid but no body. Good enough to steer the nested-block recursion (a false
    # positive only means we scan an extra list harmlessly).
    #
    # `Decl` IS statement position. `VarDecl` is
    # a statement here but its name ends in `Decl`, and the caller gates on
    # `all(_looks_like_stmt(x) for x in v)` — so ONE declaration would make the whole
    # block invisible. That is not cosmetic: loop_elision imports this walk, and
    # two of its consumers prove a NEGATIVE, so
    #     IF sum > 100 THEN { int32 tmp = 5   i = i - 100 }
    # would hide the disqualifying write and re-license the elided `a[i]` — an
    # out-of-bounds read, opened by adding a local. Widening is safe by this
    # function's own contract: a false positive only costs an extra scanned list.
    """Does:    guesses whether a node is in statement position.
    When:    _stmt_child_blocks, gating a list on every item.
    Expects: x: a dataclass node.
    Returns: True when it has a `body` or its kind ends in `Stmt` or `Decl`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A cheap heuristic: a false positive only means an extra list is scanned harmlessly.
    `Decl` IS statement position: `VarDecl` is a statement, and were it not counted, ONE
    declaration would make a whole block invisible. That is not cosmetic: loop_elision imports
    this walk, and two of its consumers prove a NEGATIVE, so
    `IF sum > 100 THEN { int32 tmp = 5   i = i - 100 }` would hide the disqualifying write
    and re-license the elided `a[i]`, an out-of-bounds read.
    """
    n = type(x).__name__
    return hasattr(x, "body") or n.endswith("Stmt") or n.endswith("Decl")


# ── affine index classification ──────────────────────────────────────────────
def _affine_offset(idx, var):
    """Does:    reads an index as `c + i` with unit stride and returns `c`.
    When:    _collect, for each read subscript; loop_elision; _prove_offset_add.
    Expects: idx: the index expression. var: the loop variable.
    Returns: `c` for `c + i` or `i + c` where `c` does not mention `i`; a new `IntLit(0)`,
             spanned like idx, for a bare `i`; _NOT_AFFINE for anything else.
    Mutates: nothing outside the new literal.
    Fails:   returns _NOT_AFFINE for a shape it does not accept.
    Errors:  never.

    The zero is written after expr_typing ran, so no type stamp can exist for it; it is
    marked `authored_after_typing` so the literal-fallback census counts it as AUTHORED
    (this pass decided: an offset of 0), not as a hole.
    """
    if isinstance(idx, VarRef) and idx.name == var:
        zero = stamp_like(IntLit(0), idx)
        # Written AFTER expr_typing ran, so no stamp can exist for it; the
        # literal-fallback census counts it as AUTHORED (this pass decided:
        # an offset of 0), not as a hole.
        zero.authored_after_typing = True
        return zero
    if isinstance(idx, BinaryExpr) and idx.op == "+":
        left, right = idx.left, idx.right
        if isinstance(right, VarRef) and right.name == var and not _mentions(left, var):
            return left
        if isinstance(left, VarRef) and left.name == var and not _mentions(right, var):
            return right
    return _NOT_AFFINE


def _prove_offset_add(ix, var, types) -> None:
    """Does:    stamps the `c + i` inside an elided read `arr[c + i]` overflow-proven.
    When:    _prove_for and loop_elision, on a read they have already stamped `unchecked`,
             so the range check exists.
    Expects: ix: the IndexExpr. var: the loop variable. types: the resolved type table, or
             None.
    Returns: nothing.
    Mutates: the sum's `unchecked`, set True.
    Fails:   does nothing unless the index is an affine `+`, not already stamped, and typed
             int64.
    Errors:  never.

    The loop's hoisted range check has proven `0 <= c + start` and `c + bound <= arr.length()`,
    each sum computed without overflow; and `i` runs in `[start, bound)`. So `c + i` lies
    between two representable int64 values and cannot overflow either. The proof is in int64,
    so only an int64 sum qualifies: an int32 `c + i` could still pass INT32_MAX below a length
    that is itself above it. A discharged check (`d2-static`) was proven at compile time to
    hold, which is the same fact. Under -DEV_VERIFY_ELISION the sum is re-checked and counted
    (`_ev_proven_add`).
    """
    idx = getattr(ix, "index", None)
    if not (isinstance(idx, BinaryExpr) and idx.op == "+"):
        return
    if _affine_offset(idx, var) is _NOT_AFFINE or getattr(idx, "unchecked", False):
        return
    t = resolved_of(types or {}, idx)
    tname = t if isinstance(t, str) else head_name(t)
    if tname != "int64" or is_dynamic_array(t):
        return
    idx.unchecked = True


def _mentions(node, var) -> bool:
    """Does:    tests whether a subtree reads a given name.
    When:    _affine_offset, checking that `c` does not mention the loop variable;
             loop_elision.
    Expects: node: an AST node, a list, or any other value. var: the name.
    Returns: True when some VarRef under it has that name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(node, VarRef):
        return node.name == var
    if isinstance(node, list):
        return any(_mentions(x, var) for x in node)
    if dataclasses.is_dataclass(node):
        return any(_mentions(getattr(node, f.name, None), var) for f in dataclasses.fields(node))
    return False


def _is_zero(e) -> bool:
    """Does:    tests whether an expression is the integer literal 0.
    When:    _prove_for, checking the range starts at 0.
    Expects: e: an expression.
    Returns: True for an integer literal of value 0.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return isinstance(e, INTEGER_LITERALS) and e.value == 0


def _offset_key(off):
    """Does:    builds the dedup key for one offset in the hoist plan.
    When:    _prove_for, so each (array, offset) pair is checked once; loop_elision.
    Expects: off: the offset expression.
    Returns: ("int", value) for an integer literal, ("var", name) for a VarRef, and
             ("node", id) for anything else, so two such offsets never merge.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(off, INTEGER_LITERALS):
        return ("int", off.value)
    if isinstance(off, VarRef):
        return ("var", off.name)
    return ("node", id(off))


class _Unproven(Exception):
    """A HOTLOOP proof failed. Caught by `_walk_stmts`, which leaves the loop with
    every check and hands it to the automatic rules; `args[0]` is the reason, kept
    for the future `evc --explain`."""


def _reject(s, src: str, detail: str) -> None:
    # EXPLAIN-SITE bounds-elision hotloop KEPT-CHECKS — `detail` is what the
    # explanation will say. Not an error: HOTLOOP is a suggestion.
    """Does:    gives up on a HOTLOOP proof with a reason.
    When:    _prove_for, at each failed condition.
    Expects: s: the ForStmt. src: its file. detail: the reason, kept for the future
             `evc --explain`.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  _Unproven carrying detail, which _walk_stmts catches. Not an error: HOTLOOP is a
             suggestion; E5027 was retired with that ruling.
    """
    raise _Unproven(detail)
