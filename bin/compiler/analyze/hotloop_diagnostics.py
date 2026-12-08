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
#   (loop_elision) treat it as unannotated. HOTLOOP IS A SUGGESTION (Brian,
#   2026-10-09): an unprovable one is SILENT, not an error — the reason is for the
#   future `evc --explain` (the EXPLAIN-SITE markers). Until then it was E5027.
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
#   N-D (2026-09-24, proven-at-elision-design D5) was the first suggestion:
#   `HOTLOOP FOR (i, j) IN g` and N-D reads in a hot counted FOR are proven by
#   loop_elision's A2-nd rules, and what they cannot prove KEEPS ITS CHECK — no
#   E5027. HOTLOOP there is a suggestion; memory safety is never what gives.
#   Each such decision carries an `EXPLAIN-SITE` marker for a future --explain.
# ─────────────────────────────────────────────────────────────────────────────
"""HOTLOOP hoist proof, I.H — a suggestion: what it cannot prove keeps its checks."""

from __future__ import annotations

import copy
import dataclasses

from compiler.analyze.control_flow_scope import executable_bodies, index_for

# DEAD-CANDIDATE 2026-10-09 — `ces` reported E5027, retired: from compiler.common import ces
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
    """A canonical identity for the ARRAY an IndexExpr subscripts, or None when
    the shape is one this pass will not reason about.

    A bare `VarRef` gives its name. A FIELD PATH — `.data`, `.a.b` — gives a
    dotted key rooted at SELF. Field-backed arrays are 137 of the kernel's 266
    HOTLOOP subscripts (VarRef is the other 129), and every text/binary class
    keeps its payload in `.data`, so refusing them left the majority of hot
    loops silently unoptimised: `subs` came back empty, which is neither a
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
    """The `_array_key` spelling of a `SelfAssignStmt` target — `.field.chain…`."""
    return "." + ".".join([field] + [c for c in (chain or [])])


def _calls_on_self(node) -> bool:
    """Does this subtree call a method on SELF (explicitly or implicitly)?

    THE EXTRA CONDITION FIELD-BACKED ARRAYS NEED. The existing proof leans on
    "scalars cannot alias in Envzn, so a `written` check is sound" — true for a
    LOCAL array, because any mutation must NAME it. It is NOT true for a self
    field: `->append(x)` can grow `.data` without ever mentioning it, so a range
    hoisted before the loop would go stale and the unchecked reads would run off
    the end. Per this pass's governing rule an analysis that licenses REMOVING a
    check must fail CLOSED, so any call reachable from SELF disqualifies the
    loop rather than being modelled.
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
    """Walk every executable body and prove each HOTLOOP; an unprovable one keeps
    its checks (HOTLOOP is a suggestion — no error since 2026-10-09).

    Scope is `control_flow_scope.executable_bodies` — METHOD, INIT, extra INIT,
    CONVERSIONS operator and CLEANUP (Phase 7 of 11, step 15). Operators and
    CLEANUP were never walked, so a HOTLOOP there was never proven: it failed
    SAFE — elision is gated on the obligations a proof writes, so the loop kept
    every check — but the annotation, and the automatic rules, never reached it."""
    # The nid-keyed resolved type table. The 1-D proof never needed it; the N-D
    # rules do (is this receiver an N-D array, what is its fixed shape). Absent →
    # the N-D rules prove nothing and keep every check.
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    types = resolved_table(program, index) or {}
    for _owner, c, body in executable_bodies(index):
        _walk_stmts(body, getattr(c, "source_file", "") or "", types)
    # DEAD-CANDIDATE 2026-10-09 — the METHOD-and-INIT loop replaced above.
    # for c in getattr(program, "classes", []):
    #     source_file = getattr(c, "source_file", "") or ""
    #     inits = ([c.init] if getattr(c, "init", None) else [])
    #     inits += list(getattr(c, "extra_inits", []) or [])
    #     for m in inits + list(getattr(c, "methods", []) or []):
    #         _walk_stmts(getattr(m, "body", None) or [], source_file, types)


def _walk_stmts(stmts, src: str, types=None) -> None:
    for k, s in enumerate(stmts):
        # A hot FOR is proven here; anything hot that is not a counted FOR range
        # is out of scope in V1 and rejected.
        if getattr(s, "hot", False):
            if isinstance(s, ForStmt):
                try:
                    _prove_for(s, src, types or {}, stmts[:k])
                except _Unproven:
                    # HOTLOOP IS A SUGGESTION (Brian, 2026-10-09): a loop the proof
                    # cannot establish compiles, keeps every check, and is handed
                    # back to the automatic rules as if it were not annotated
                    # (`loop_elision` reads this mark). Why it was not proven is
                    # for the future `evc --explain`, not an error.
                    # EXPLAIN-SITE bounds-elision hotloop KEPT-CHECKS
                    s.hotloop_unproven = True
            elif isinstance(s, NdForEachStmt):
                # HOTLOOP over the coordinate walk (D5, 2026-09-24). A SUGGESTION:
                # what the proof cannot establish keeps its check — no E5027.
                # EXPLAIN-SITE bounds-elision hotloop-nd-coord ELIDED|KEPT-CHECKS —
                # the developer asked; `_rule_a2_nd_coord` decides and says which.
                from compiler.analyze.loop_elision import _rule_a2_nd_coord

                _rule_a2_nd_coord(s, types or {}, hot=True)
            else:
                # A WHILE / C-style HOTLOOP is not provable in V1 — the same
                # suggestion, kept checks, no error (it was E5027 until 2026-10-09).
                # EXPLAIN-SITE bounds-elision hotloop KEPT-CHECKS — not a counted FOR
                s.hotloop_unproven = True
        # Recurse into every nested statement block so a HOTLOOP inside an IF /
        # loop / block is still reached.
        for block in _stmt_child_blocks(s):
            _walk_stmts(block, src, types)


def _prove_for(s: ForStmt, src: str, types=None, prev=()) -> None:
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
    # PHASE 1 — every read must pass before ANY is stamped. A failed proof is no
    # longer an error that stops the build (HOTLOOP is a suggestion, 2026-10-09),
    # so a read stamped `unchecked` before a later one failed would be left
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
    """Classify every VarRef by context. `unsafe` = ARRAY names in any non-read-
    subscript position (possibly length-mutated / aliased). `written` = SCALAR
    names actually assigned or ++/-- in the body (for loop-var / bound / offset
    invariance). The ONE safe position is the `obj` of a read `IndexExpr`."""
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
    """The set of VarRef names appearing in `node` (used for bound / offset
    loop-invariance against the `written` set)."""
    out: set = set()

    def _w(n):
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
    if not dataclasses.is_dataclass(node):
        return
    for f in dataclasses.fields(node):
        v = getattr(node, f.name, None)
        if isinstance(v, list) or dataclasses.is_dataclass(v):
            yield v


def _stmt_child_blocks(s):
    """Yield the nested statement lists of a statement (bodies of IF / loops /
    blocks / TRY / MATCH arms / …) so the HOTLOOP walk reaches nested loops."""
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
    # `Decl` IS statement position (gh #155 follow-on, 2026-08-03). `VarDecl` is
    # a statement here but its name ends in `Decl`, and the caller gates on
    # `all(_looks_like_stmt(x) for x in v)` — so ONE declaration made the whole
    # block invisible. That is not cosmetic: loop_elision imports this walk, and
    # two of its consumers prove a NEGATIVE, so
    #     IF sum > 100 THEN { int32 tmp = 5   i = i - 100 }
    # hid the disqualifying write and re-licensed the elided `a[i]` that gh #155
    # was opened to close — the same out-of-bounds read, reopened by adding a
    # local. Widening is safe by this function's own contract: a false positive
    # only costs an extra scanned list.
    n = type(x).__name__
    return hasattr(x, "body") or n.endswith("Stmt") or n.endswith("Decl")


# ── affine index classification ──────────────────────────────────────────────
def _affine_offset(idx, var):
    """Offset `c` such that the index equals `c + i` (unit stride), as an AST
    expr; `IntLit(0)` for a bare `i`; `_NOT_AFFINE` otherwise."""
    if isinstance(idx, VarRef) and idx.name == var:
        zero = stamp_like(IntLit(0), idx)
        # Written AFTER expr_typing ran, so no stamp can exist for it; the
        # literal-fallback census counts it as AUTHORED (this pass decided:
        # an offset of 0), not as a hole (Phase 6, 2026-09-10).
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
    """Stamp the `c + i` inside an elided read `arr[c + i]` overflow-proven.

    The loop's hoisted range check (`_emit_hoist_checks`) has proven
    `0 <= c + start` and `c + bound <= arr.length()`, each sum computed without
    overflow; and `i` runs in `[start, bound)`. So `c + i` lies between two
    representable int64 values and cannot overflow either. The proof is in int64,
    so only an int64 sum qualifies: an int32 `c + i` could still pass INT32_MAX
    below a length that is itself above it. A discharged check (`d2-static`) was
    proven at compile time to hold, which is the same fact. Called only on a
    read the caller has already stamped `unchecked`, so the range check exists.
    Under -DEV_VERIFY_ELISION the sum is re-checked and counted (`_ev_proven_add`)."""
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
    if isinstance(node, VarRef):
        return node.name == var
    if isinstance(node, list):
        return any(_mentions(x, var) for x in node)
    if dataclasses.is_dataclass(node):
        return any(_mentions(getattr(node, f.name, None), var) for f in dataclasses.fields(node))
    return False


def _is_zero(e) -> bool:
    return isinstance(e, INTEGER_LITERALS) and e.value == 0


def _offset_key(off):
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
    # explanation will say. Not an error: HOTLOOP is a suggestion (2026-10-09).
    raise _Unproven(detail)
    # DEAD-CANDIDATE 2026-10-09 — E5027 retired with the rule that a HOTLOOP the
    # compiler cannot prove is a compile error (Brian: silent, for `--explain`).
    # line = getattr(s, "line", 0) or 0
    # if ces._ces:
    #     ces._ces.report_fatal(5027, src or "", line, 0, detail=detail)
    # raise ValueError(f"{src}:{line}: HOTLOOP not provable — {detail}")
