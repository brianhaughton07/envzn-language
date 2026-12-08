# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/recovery_flow.py — flow-sensitive concrete-type recovery.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The FLOW-SENSITIVE half of the "identity" model:
#   of concrete-type recovery. The analyze-phase straight-line fast-path
#   (analyze/recovery_diagnostics.py) fires only the LOCALLY-provable-wrong case
#   (E2126); it defers everything it cannot decide straight-line — a control-flow
#   join, a reassignment, an opaque source — to this pass. Here provenance is
#   re-derived over the IR CFG with proper branch joins, so the two conservatism
#   points the straight-line walk over-approximates become PRECISE:
#     • a join whose arms AGREE on the concrete type now COMPILES
#       (`IF c: a:=CREATE X ELSE: a:=CREATE X` then `X z:=a`);
#     • a join whose arms DISAGREE (or a genuinely opaque source) fires E2127
#       (use `WHEN … IS`); a join that flow proves is a NON-subtype fires E2126.
#
#   ESCALATE-THE-RESIDUE, ADDITIVE — mirrors verify/escape_flow / loan_flow over
#   analyze's structural passes. This pass never revokes a straight-line accept;
#   it only decides the residue the fast-path downgraded. The recovery pattern is
#   absent from the corpus (0 sites), and the per-method walk is skipped entirely
#   for any body with no recovery-flagged IrLet, so a clean build does zero work
#   here → golden stays byte-identical.
#
#   It runs POST-build_ir / PRE-emit from verify/driver.py. A fired E2126/E2127
#   is a hard error (report_fatal) that stops the build before emit — so the
#   `static_cast` build_ir marked on a recovery IrLet is only ever emitted for a
#   recovery THIS pass proved sound. Handles BOTH the move recovery (`C z := a`,
#   Phase 3a) and the reference recovery (`REFERENCE C r =@ a`, Phase 3b) — same
#   provenance model; a borrow does not change its source's concrete type.
#
#   Design: docs/specifications-drafted/whole-program-memory-safety-design.md
#   (verify-phase layering) + the "identity" plan (DESIGN_QUEUE #12).
# ─────────────────────────────────────────────────────────────────────────────
"""verify Phase 3a/3b — flow-sensitive concrete-type recovery (E2126 / E2127)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..evir import nodes as ir
from compiler.evir.shape_peel import peel as _peel  # see through #48 shape transitions
from compiler.common.resolved_type import TypeKind
from .dataflow import run_forward
from .ir_cfg import build_module_ir_cfgs

if TYPE_CHECKING:
    from ..evir.module import EvIR
    from compiler.common.type_universe import TypeUniverse


# UNKNOWN provenance — a distinct sentinel so "proven to some concrete type" and
# "not statically known" never alias. A local absent from the state is treated as
# UNKNOWN at a check site too (a parameter, a not-yet-seen name).
_UNKNOWN = object()


# ── is-a over the frozen universe (the IR analog of TypeHierarchy) ───────────
def _class_is_or_extends(u: "TypeUniverse", sub, anc) -> bool:
    """Does:    tests whether class `sub` is `anc` or transitively EXTENDS it (cycle-safe).
    When:    find_recovery_violations, deciding whether a proven concrete type satisfies a
             recovery's target.
    Expects: u: the frozen TypeUniverse. sub, anc: concrete CLASS TypeIds.
    Returns: True when the EXTENDS chain from `sub` reaches `anc` (or `sub` is `anc`).
    Mutates: nothing.
    Fails:   False when the chain reaches a class the universe does not know, or loops.
    Errors:  never.

    Recovery target and proven provenance are both concrete CLASS TypeIds, so a
    pure class→class EXTENDS walk decides legality — mirrors build_ir's
    `_class_extends_to` + the equality case.
    """
    seen: set = set()
    cur = sub
    while cur is not None and cur not in seen:
        if cur == anc:
            return True
        seen.add(cur)
        ci = u.classes.get(cur)
        if ci is None:
            return False
        cur = ci.extends
    return False


# ── the provenance lattice ───────────────────────────────────────────────────
@dataclass
class ProvState:
    """Concrete-type provenance at a CFG point: `local name → TypeId | _UNKNOWN`.
    A name absent from the dict has no reaching definition yet (bottom)."""

    prov: dict = field(default_factory=dict)

    def copy(self) -> "ProvState":
        """Does:    makes an independent copy of this provenance state.
        When:    _transfer_prov and find_recovery_violations, before applying a block.
        Expects: nothing.
        Returns: a new ProvState over a fresh copy of `prov`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return ProvState(dict(self.prov))


def merge_prov(states: list) -> ProvState:
    """Does:    joins the provenance states of a block's predecessors.
    When:    run_forward (verify/dataflow.py), as the merge of find_recovery_violations,
             and find_recovery_violations itself, rebuilding each block's in-state.
    Expects: states: the predecessors' out-states.
    Returns: a new ProvState: a name is proven to a concrete type ONLY when every reaching
             path agrees on the SAME type. Disagreement, or presence on some paths but not
             all, gives _UNKNOWN (the recovery is then checked at run time). Empty for an
             empty list.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    This is the branch-join precision the straight-line fast-path could not compute.
    """
    out: dict = {}
    names: set = set()
    for s in states:
        names.update(s.prov.keys())
    for name in names:
        vals = [s.prov[name] for s in states if name in s.prov]
        if len(vals) < len(states):
            out[name] = _UNKNOWN  # not defined on every path → unknown
        elif all(v is not _UNKNOWN and v == vals[0] for v in vals):
            out[name] = vals[0]  # all paths agree on one type
        else:
            out[name] = _UNKNOWN
    return ProvState(out)


def _prov_of(expr, st: ProvState):
    """Does:    finds the concrete-type provenance an rvalue confers.
    When:    _apply_prov, for a local declaration or a bare-local reassignment.
    Expects: expr: an IR expression, seen through #48 shape transitions. st: the current
             state.
    Returns: a CREATE's concrete class TypeId; a bare local's current provenance (or
             _UNKNOWN when the state has none).
    Mutates: nothing.
    Fails:   anything else (a method return, a field read, an index read) is opaque and
             answers _UNKNOWN.
    Errors:  never.
    """
    expr = _peel(expr)  # a `=@` alias bound through a #48 transition keeps its provenance
    if isinstance(expr, ir.IrCreate):
        return expr.cls
    if isinstance(expr, ir.IrVarRef) and expr.binding == ir.Binding.LOCAL:
        return st.prov.get(expr.name, _UNKNOWN)
    return _UNKNOWN


def _apply_prov(st: ProvState, stmt) -> None:
    """Does:    applies one statement's effect on provenance.
    When:    _transfer_prov and find_recovery_violations, statement by statement.
    Expects: st: the state being advanced. stmt: one IR statement.
    Returns: nothing.
    Mutates: st.prov: an IrLet or a bare-local IrAssign (no self root, no chain) rebinds
             that name's provenance from its rvalue.
    Fails:   any other statement does nothing.
    Errors:  never.

    A REFBIND `=@` binds a borrow — its provenance is still the source's concrete type,
    so the same rule applies; recover on a REFBIND is Phase 3b.
    """
    if isinstance(stmt, ir.IrLet):
        st.prov[stmt.name] = _prov_of(stmt.init, st)
    elif isinstance(stmt, ir.IrAssign) and not stmt.self_root and not stmt.chain:
        st.prov[stmt.name] = _prov_of(stmt.value, st)


# ── recovery-site detection ──────────────────────────────────────────────────
def _recovery_target(stmt):
    """Does:    names the concrete class a recovery site narrows to.
    When:    find_recovery_violations, at each statement; _has_recovery, pre-scanning.
    Expects: stmt: one IR statement.
    Returns: the target class TypeId of a `recover`-flagged IrLet (its declared type) or of
             a recover-flagged narrowing field store `.f := v` (an IrAssign with a self root
             and no chain; its target type). A REFERENCE target is unwrapped to its
             referent class.
    Mutates: nothing.
    Fails:   None when `stmt` is not a recovery site or its target is not a declared CLASS.
    Errors:  never.

    build_ir set `recover=True` on the downcast SHAPE (target class is a proper subtype
    of the init's static type); this pass decides whether flow PROVES that downcast
    sound. Handles BOTH the move recovery (`C z := a`, target kind CLASS) and the
    REFERENCE recovery (`REFERENCE C r =@ a`, Phase 3b — target kind REFERENCE): the
    provenance question is identical.
    """
    if not getattr(stmt, "recover", False):
        return None
    if isinstance(stmt, ir.IrLet):
        t = stmt.type
    elif isinstance(stmt, ir.IrAssign) and stmt.self_root and not stmt.chain:
        t = stmt.target_type  # a narrowing field store `.f := v`
    else:
        return None
    if t is not None and t.kind is TypeKind.REFERENCE:
        t = t.inner  # REFERENCE C → referent C
    if t is not None and t.kind is TypeKind.CLASS and t.decl is not None:
        return t.decl
    return None


def _source_prov(stmt, st: ProvState):
    """Does:    reads the proven provenance of a recovery's source.
    When:    find_recovery_violations, at a recovery site.
    Expects: stmt: a recovery IrLet (its `init`) or IrAssign (its `value`). st: the state
             just before it.
    Returns: the source's TypeId when it is a bare local or a parameter the state knows.
    Mutates: nothing.
    Fails:   _UNKNOWN for any other init shape, or a name with no provenance.
    Errors:  never.

    Recovery lowers a bare-local init (`C z := a` / `REFERENCE C r =@ a`). A parameter
    has provenance only inside a `WHEN p IS C` arm (_apply_narrow).
    """
    init = _peel(
        stmt.init if isinstance(stmt, ir.IrLet) else stmt.value
    )  # see through the #48 reference-source transition
    # A PARAMETER carries no provenance of its own, but a runtime `WHEN p IS C`
    # arm gives it one (`_apply_narrow`), so it is read the same way as a local.
    if isinstance(init, ir.IrVarRef) and init.binding in (ir.Binding.LOCAL, ir.Binding.PARAM):
        return st.prov.get(init.name, _UNKNOWN)
    return _UNKNOWN


# ── the flow-sensitive check ─────────────────────────────────────────────────
def find_recovery_violations(cfg, u: "TypeUniverse") -> list:
    """Does:    checks every recovery site in one method against its flow provenance.
    When:    diagnose_module_recovery, per body that has a recovery site.
    Expects: cfg: one method's IrCfg. u: the TypeUniverse, for the is-a relation.
    Returns: `[(node, code, target, proven)]` for every recovery site whose provenance
             does NOT prove the downcast: proven and NOT a subtype -> code 2126 (provably
             wrong); provenance _UNKNOWN -> code 0 with `proven` None (legal, checked at run
             time: the verdict "stamp `checked`", not a diagnostic). A proven subtype is
             silent and absent. Empty when nothing fails.
    Mutates: nothing.
    Fails:   never.
    Errors:  never; it reports nothing (run_verify fires 2126 as E2126).

    Point-wise, over the fixpoint out-states (same shape as loan_flow). Before the
    checked-narrowing change (LENS_LOWERING_DESIGN.md Q15–Q19) an unknown provenance
    was E2127 (use `WHEN … IS`).
    """
    out_states = run_forward(cfg, bottom=ProvState, transfer=_transfer_prov, merge=merge_prov)
    reachable = cfg.reachable_from_entry()
    violations: list = []
    for bid in reachable:
        block = cfg.blocks[bid]
        preds = [e.src for e in cfg.predecessors(bid) if e.src in reachable]
        if bid == cfg.entry or not preds:
            st = ProvState()
        else:
            st = merge_prov([out_states[p] for p in preds])
        st = st.copy()
        _apply_narrow(st, block)
        for stmt in block.stmts:
            target = _recovery_target(stmt)
            if target is not None:
                proven = _source_prov(stmt, st)
                if proven is _UNKNOWN:
                    # Not proven: legal, and checked at run time (Q15–Q19). Code 0
                    # is the verdict "stamp `checked`", not a diagnostic.
                    violations.append((stmt, 0, target, None))
                elif not _class_is_or_extends(u, proven, target):
                    violations.append((stmt, 2126, target, proven))
                # else: flow proves the downcast — legal, silent (emit static_casts)
            _apply_prov(st, stmt)
    return violations


def _apply_narrow(st: ProvState, block) -> None:
    """Does:    records the narrowing a runtime `WHEN x IS C` THEN-arm proves on entry.
    When:    _transfer_prov and find_recovery_violations, at the start of each block.
    Expects: st: the block's in-state. block: an IrCfg block, whose `narrow` is
             `(name, TypeId)` or None.
    Returns: nothing.
    Mutates: st.prov[name], set to the narrowed class.
    Fails:   does nothing for a block with no `narrow`.
    Errors:  never.

    The arm is reached only when the test passed. Without this every recovery inside
    the arm — the one place the constitution sends a developer for one (E2127's own
    remedy) — read the subject's provenance as unknown and fired E2127.
    """
    narrow = getattr(block, "narrow", None)
    if narrow is not None:
        st.prov[narrow[0]] = narrow[1]


def _transfer_prov(in_state: ProvState, block) -> ProvState:
    """Does:    applies one block's effect on provenance: its narrowing, then each statement.
    When:    run_forward (verify/dataflow.py), as the transfer of find_recovery_violations.
    Expects: in_state: the block's in-state. block: an IrCfg block.
    Returns: the block's out-state, a new ProvState.
    Mutates: nothing; `in_state` is copied first.
    Fails:   never.
    Errors:  never.
    """
    st = in_state.copy()
    _apply_narrow(st, block)
    for stmt in block.stmts:
        _apply_prov(st, stmt)
    return st


def _has_recovery(body) -> bool:
    """Does:    tests whether a body contains any recovery site, nested bodies included.
    When:    diagnose_module_recovery, over a CFG's flattened block statements, before it
             runs the fixpoint.
    Expects: body: a sequence of IR statements, or None.
    Returns: True at the first statement _recovery_target accepts; False when there is none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Skipping the fixpoint for bodies with none keeps the pass free on the whole
    (recovery-less) corpus.
    """
    stack = list(body or ())
    while stack:
        s = stack.pop()
        if _recovery_target(s) is not None:
            return True
        for attr in ("body", "then_body", "else_body", "stmts", "arms", "clauses", "cases"):
            v = getattr(s, attr, None)
            if isinstance(v, (list, tuple)):
                stack.extend(v)
        # clause/arm objects carry their own bodies one level down
        for attr in ("arms", "clauses", "cases"):
            for el in getattr(s, attr, None) or ():
                inner = getattr(el, "body", None)
                if isinstance(inner, (list, tuple)):
                    stack.extend(inner)
    return False


def diagnose_module_recovery(evir: "EvIR", cfgs: dict | None = None) -> list:
    """Does:    checks every recovery site in every body of `evir.root` that has one.
    When:    verify/driver.py run_verify, which fires code 2126 as E2126 and stamps code 0
             sites `checked`; tests/test_recovery_flow.py.
    Expects: evir: the EvIR; `evir.types` supplies the is-a relation (the universe lives on
             the EvIR, not the IrModule). cfgs: the shared `{MethodId: IrCfg}` cache the
             verify driver builds ONCE (over `evir.root`) and threads in (#5), or None (the
             standalone test path), in which case it builds its own.
    Returns: `[(owner, method_name, node, code, target, proven)]`, owner and method_name
             read from each MethodId; empty when no body has a recovery site. verify's own
             result; nothing serialized.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; it reports nothing, and an error building a CFG propagates.
    """
    u = evir.types
    if cfgs is None:
        cfgs = build_module_ir_cfgs(evir.root)
    out: list = []
    # The cfg map is keyed by `MethodId` since Phase 3 — the old
    # `(class_id, method_name)` tuple silently overwrote overloads, losing 27
    # kernel CFGs. Unpack from the id rather than from a tuple shape.
    for _mid, cfg in cfgs.items():
        cid, mname = _mid.owner, _mid.name
        block_stmts: list = []
        for b in cfg.blocks.values():
            block_stmts.extend(b.stmts)
        if not _has_recovery(block_stmts):
            continue
        for node, code, target, proven in find_recovery_violations(cfg, u):
            out.append((cid, mname, node, code, target, proven))
    return out


# ── checked narrowing: the verdict travels on the node ──────────────────────
def narrowing_key(node) -> tuple:
    """Does:    names a recovery site's identity across copies of the statement.
    When:    verify/driver.py run_verify, collecting the sites to stamp; stamp_checked,
             matching them.
    Expects: node: a recovery IrLet or IrAssign, with `name` and `span`.
    Returns: `(node class name, name, file, line, col)`.
    Mutates: nothing.
    Fails:   never.
    Errors:  AttributeError when `node` has no `name` or `span`.

    The verifier's CFG holds its own copies of the statements, so a site is matched by
    kind, name and source place.
    """
    sp = node.span
    return (type(node).__name__, node.name, sp.file, sp.line, sp.col)


def stamp_checked(node, targets: set):
    """Does:    marks `checked=True` on every recovery site whose `narrowing_key` is in
             `targets` — the narrowings flow left unproven, which the emitter realises as
             a run-time check (LENS_LOWERING_DESIGN.md Q15–Q19).
    When:    verify/driver.py run_verify, over `evir.root`, when any site went unproven;
             _stamp_field, recursing.
    Expects: node: an EvIR node or IrModule (anything else is returned as is). targets:
             narrowing keys.
    Returns: a copy of `node` rebuilt only along the paths that change; everything else is
             returned by identity.
    Mutates: nothing; changed nodes are replaced, never edited.
    Fails:   returns `node` unchanged when no target is under it.
    Errors:  never.
    """
    import dataclasses

    if (
        getattr(node, "recover", False)
        and isinstance(node, (ir.IrLet, ir.IrAssign))
        and narrowing_key(node) in targets
    ):
        return dataclasses.replace(node, checked=True)
    # Every EvIR dataclass — the nodes, and the IrModule that holds them.
    if not (
        dataclasses.is_dataclass(node)
        and type(node).__module__ in ("compiler.evir.nodes", "compiler.evir.module")
    ):
        return node
    changes = {}
    for f in dataclasses.fields(node):
        v = getattr(node, f.name)
        nv = _stamp_field(v, targets)
        if nv is not v:
            changes[f.name] = nv
    return dataclasses.replace(node, **changes) if changes else node  # type: ignore[type-var]


def _stamp_field(v, targets: set):
    """Does:    stamps one field value of an EvIR dataclass, recursing into tuples.
    When:    stamp_checked, for each field of a node.
    Expects: v: a field value. targets: narrowing keys.
    Returns: a rebuilt tuple when any element changed, else `v` itself; any other value
             goes through stamp_checked.
    Mutates: nothing.
    Fails:   a list or dict is not walked: stamp_checked returns it unchanged.
    Errors:  never.
    """
    if isinstance(v, tuple):
        parts = tuple(_stamp_field(x, targets) for x in v)
        return parts if any(a is not b for a, b in zip(parts, v)) else v
    return stamp_checked(v, targets)
