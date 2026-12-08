# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/escape_flow.py — OFA Layer 2: the escape / outlives analysis.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The temporal-safety core of the whole-program memory-safety design: for a
#   reference that ESCAPES its creation scope, does its referent OUTLIVE the
#   holder? Escape is the one region structural AST-shape rules provably cannot
#   decide (it is a flow/instance fact) — so the guarantee has a hole exactly at
#   escapes unless they are walked (design §F).
#
#   THIS increment: shape (1) FIELD-STORE only — `.field =@ src`, a single
#   `IrAssign(kind=REFBIND, self_root=True)`. The holder is `self` (the field
#   lives as long as the object); the question is whether `src`'s referent
#   outlives self. Return-by-ref / task-capture / SHARED-promotion (shapes 2–4)
#   are later parts. The INTER-PROCEDURAL "does the INIT arg outlive the object?"
#   question (a param-rooted referent) is whole-program / sidecar-gated — first-
#   party classifies it PARAM and leaves the structural verdict untouched.
#
#   INERT (Part A): computes + records a lifetime classification per escape site;
#   fires NO diagnostic. Mirrors ownership_flow's inert move lattice — running it
#   on every real build proves the classifier survives the whole corpus (kernel +
#   every module), which the pass-unit tests cannot. The CLEAR (Part B) and REJECT
#   (Part C) dispositions consume this classification; neither is wired yet.
#
#   The classifier CONSUMES ownership_flow's move lattice: a method-local that is
#   `:=`-MOVED into a self-field in the same method co-lives with self
#   (MOVED_LOCAL, safe) — distinct from a local that merely dies at method exit
#   (METHOD_LOCAL, a would-dangle). This is the borrow/move ↔ escape synergy.
#
#   Design: docs/specifications-drafted/whole-program-memory-safety-design.md.
# ─────────────────────────────────────────────────────────────────────────────
"""OFA Layer 2 — escape / outlives classification for field-store escapes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..evir import nodes as ir
from .ir_cfg import IrCfg, build_module_ir_cfgs
from .ownership_flow import MOVED_DEFINITELY, analyze_cfg_moves

if TYPE_CHECKING:
    from ..evir.module import IrModule


# ── the referent lifetime classes (a field-store's `src` outlives `self`?) ────
SELF_ROOTED = "self_rooted"  # referent owned by / reachable from self → outlives self
PARAM = "param"  # param-rooted → INTER-PROCEDURAL, undecidable first-party
MOVED_LOCAL = "moved_local"  # a local `:=`-moved into a self-field in-scope → co-lives
METHOD_LOCAL = "method_local"  # a local NOT moved into self → dies at method exit → would dangle
UNKNOWN = "unknown"  # unresolved source shape → conservative (treated like PARAM)
BORROWED_RETURN = "borrowed_return"
# A call result whose CALLEE returns a reference — the value stored into the field
# is a borrow of storage the callee does not own. Storing it in a field makes the
# field outlive the borrow's owner unless that owner is `self`.
#
# This used to be UNKNOWN, which lumped it with "we could not see the shape". The
# difference matters: UNKNOWN is an admission, BORROWED_RETURN is a FINDING. The
# kernel marks 49 methods `return_escapes` and they are the iterator/view family —
# `ArrayIterator`, `StringView`, `ByteBufferView`, `StringIterator`,
# `LinkedListIterator` — so this is the canonical dangle (`negatives/viewOwnerDeath`):
# a view kept past the life of the thing it views.


@dataclass(frozen=True)
class EscapeSite:
    """One field-store escape (`.field =@ src`) and the outlives verdict for its
    source. `lifetime` is one of the classes above; `source_key` is the provenance
    key of `src` (for the eventual Part-B/C disposition + diagnostic)."""

    node: ir.IrAssign
    field_path: str
    lifetime: str
    source_key: str | None


# ── provenance helpers ───────────────────────────────────────────────────────
from compiler.evir.shape_peel import peel as _peel  # see through #48 shape transitions


def _root_name(expr) -> str | None:
    """Does:    names the leading local or parameter of an access chain (`x.a.b` -> `x`,
             `items[0].f` -> `items`).
    When:    classify_cfg_escapes and classify_cfg_ref_returns, for self-moves and each site's
             `source_key`; holder_flow.holder_bindings and _iter_field_origins.
    Expects: expr: an IR expression.
    Returns: the root IrVarRef's name, seen through shape transitions and field and index
             reads; None when the chain roots at SELF or at any other leaf.
    Mutates: nothing.
    Fails:   returns None for a chain it cannot root at a named variable.
    Errors:  never.
    """
    cur = expr
    while True:
        cur = _peel(cur)
        if isinstance(cur, ir.IrVarRef):
            return cur.name
        if isinstance(cur, ir.IrFieldRead):
            cur = cur.obj
        elif isinstance(cur, (ir.IrIndex, ir.IrMultiIndex, ir.IrProvenReadAt, ir.IrProvenWriteAt)):
            cur = cur.obj
        else:
            return None


def _is_field_store(stmt) -> bool:
    """Does:    tests whether a statement is a field-store escape site: `.field =@ src`, a
             `=@` rebind whose left side roots at self.
    When:    classify_cfg_escapes, collecting its sites.
    Expects: stmt: an IR statement.
    Returns: True for an IrAssign with `self_root` and kind REFBIND; False otherwise. A
             bare-local `=@` binds a borrow (loan_flow's concern), not an escape, and a value
             `=` / `:=` is not a reference escape.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return isinstance(stmt, ir.IrAssign) and stmt.self_root and stmt.kind == ir.AssignKind.REFBIND


def _field_path(stmt: ir.IrAssign) -> str:
    """Does:    spells a field-store target as a `self.` path.
    When:    classify_cfg_escapes, for each site's `field_path`.
    Expects: stmt: an IrAssign with `name` and `chain`.
    Returns: `self.<name>.<chain...>`, e.g. `self.a.b`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return "self." + ".".join([stmt.name, *stmt.chain])


# ── the classifier ───────────────────────────────────────────────────────────
def _classify(
    src,
    *,
    let_defs: dict,
    moved_into_self: set,
    moved_set: set,
    seen: frozenset = frozenset(),
    returns_ref=None,
    assign_defs: dict | None = None,
    owned_params: frozenset = frozenset(),
) -> str:
    """Does:    classifies a source's referent lifetime relative to its holder (self for a
             field store, the call for a reference return).
    When:    classify_cfg_escapes and classify_cfg_ref_returns, per site; _classify_local,
             for an alias or a write; itself, for a field or element read;
             tests/test_borrowed_return_escape.py.
    Expects: src: the stored or returned expression. let_defs: name to defining IrLet.
             moved_into_self: names syntactically moved into a self-field. moved_set: names
             the move lattice says are definitely moved. seen: names already followed.
             returns_ref: make_returns_ref's predicate, or None. assign_defs: name to the
             values written to it, or None. owned_params: names of OWNED parameters.
    Returns: SELF_ROOTED for SELF or a self-field; PARAM for a non-owned parameter;
             MOVED_LOCAL for an owned local or owned parameter moved into self; METHOD_LOCAL
             for one that is not; BORROWED_RETURN for a call whose callee returns a
             reference; UNKNOWN for any other call or shape (a CREATE temp, say).
    Mutates: nothing.
    Fails:   answers UNKNOWN, never a safe verdict, for a shape it cannot root and for a call
             whose callee `returns_ref` cannot identify (it answers None): an honest admission
             rather than a finding invented from a failed lookup.
    Errors:  never.

    An OWNED parameter (plain non-blittable; param-modes Phase 2) is a local of this body:
    dropped when it returns, unless it was moved into self.
    """
    src = _peel(src)  # see through the #48 reference-source / shape transitions
    if isinstance(src, ir.IrSelf):
        return SELF_ROOTED
    if isinstance(src, ir.IrCall):
        # ONE PREDICATE, BOTH DIRECTIONS. `returns_ref` answers for a first-party
        # callee out of this module's own facts and for a dependency out of its
        # `.evir` contract; the classifier does not know or care which, which is
        # the point of having merged the tiers. A callee it cannot identify
        # answers None and the site stays UNKNOWN — an honest admission rather
        # than a finding invented from a failed lookup.
        verdict = returns_ref(src) if returns_ref is not None else None
        if verdict:
            return BORROWED_RETURN
        return UNKNOWN
    if isinstance(src, ir.IrFieldRead):
        return _classify(
            src.obj,
            let_defs=let_defs,
            moved_into_self=moved_into_self,
            moved_set=moved_set,
            seen=seen,
            returns_ref=returns_ref,
            assign_defs=assign_defs,
            owned_params=owned_params,
        )
    if isinstance(src, (ir.IrIndex, ir.IrMultiIndex, ir.IrProvenReadAt, ir.IrProvenWriteAt)):
        return _classify(
            src.obj,
            let_defs=let_defs,
            moved_into_self=moved_into_self,
            moved_set=moved_set,
            seen=seen,
            returns_ref=returns_ref,
            assign_defs=assign_defs,
            owned_params=owned_params,
        )
    if isinstance(src, ir.IrVarRef):
        if src.binding == ir.Binding.SELF_FIELD:
            return SELF_ROOTED
        if src.binding == ir.Binding.PARAM:
            if src.name not in owned_params:
                return PARAM
            # An OWNED parameter (plain non-blittable; param-modes
            # Phase 2) is a local of this body: dropped when it returns, unless
            # it was moved into self.
            if src.name in moved_into_self and src.name in moved_set:
                return MOVED_LOCAL
            return METHOD_LOCAL
        return _classify_local(
            src.name,
            let_defs=let_defs,
            moved_into_self=moved_into_self,
            moved_set=moved_set,
            seen=seen,
            assign_defs=assign_defs,
            returns_ref=returns_ref,
            owned_params=owned_params,
        )
    return UNKNOWN


def _classify_local(
    name: str,
    *,
    let_defs: dict,
    moved_into_self: set,
    moved_set: set,
    seen: frozenset,
    assign_defs: dict | None = None,
    returns_ref=None,
    owned_params: frozenset = frozenset(),
) -> str:
    """Does:    classifies a local by what defines it: its IrLet, else every write to it.
    When:    _classify, for an IrVarRef that is neither a self-field nor a parameter.
    Expects: name: the local's name. The other arguments are _classify's.
    Returns: for a `=@` alias, the verdict of what it borrows; for an owned local,
             MOVED_LOCAL when it is moved into a self-field and definitely moved, else
             METHOD_LOCAL. With no IrLet, the MOST SEVERE verdict over every write
             (METHOD_LOCAL, then UNKNOWN, PARAM, MOVED_LOCAL, else SELF_ROOTED).
    Mutates: nothing.
    Fails:   UNKNOWN for a cyclic alias chain and for a name with no IrLet and no write.
    Errors:  never.

    NO `IrLet` — the ASSIGNMENTS are tried before giving up. That arm is why 103 of the
    kernel's 107 ref-return sites read UNKNOWN. A reference-returning method does not `RETURN
    self.data[i]`; it writes a SYNTHESIZED RETURN SLOT and returns that — `Array.subscript`
    returns a local `result` in a CFG containing zero `IrLet`s. Rooting a local only through
    its declaration therefore cannot see the dominant idiom for the very shape this pass
    exists to check, and answered "unknown" 96% of the time while looking like it had run.

    MOST SEVERE WINS. A slot written on two paths is as dangerous as its worst path: if ANY
    write roots to a method local, returning the slot dangles on that path, and a merge that
    averaged it away would report clean for a program that is not. UNKNOWN outranks the safe
    verdicts for the same reason — an undecided path is not a decided-safe one.
    """
    if name in seen:  # cyclic alias chain — give up, conservative
        return UNKNOWN
    let = let_defs.get(name)
    if let is None:
        # NO `IrLet` — try the ASSIGNMENTS to this name before giving up.
        #
        # This arm is why 103 of the kernel's 107 ref-return sites read UNKNOWN.
        # A reference-returning method does not `RETURN self.data[i]`; it writes a
        # SYNTHESIZED RETURN SLOT and returns that — `Array.subscript` returns a
        # local `result` in a CFG containing zero `IrLet`s. Rooting a local only
        # through its declaration therefore cannot see the dominant idiom for the
        # very shape this pass exists to check, and answered "unknown" 96% of the
        # time while looking like it had run.
        writes = (assign_defs or {}).get(name) or ()
        if not writes:
            return UNKNOWN  # genuinely no visible definition
        verdicts = {
            _classify(
                v,
                let_defs=let_defs,
                moved_into_self=moved_into_self,
                moved_set=moved_set,
                seen=seen | {name},
                assign_defs=assign_defs,
                returns_ref=returns_ref,
                owned_params=owned_params,
            )
            for v in writes
        }
        # MOST SEVERE WINS. A slot written on two paths is as dangerous as its
        # worst path: if ANY write roots to a method local, returning the slot
        # dangles on that path, and a merge that averaged it away would report
        # clean for a program that is not. UNKNOWN outranks the safe verdicts for
        # the same reason — an undecided path is not a decided-safe one.
        for verdict in (METHOD_LOCAL, UNKNOWN, PARAM, MOVED_LOCAL):
            if verdict in verdicts:
                return verdict
        return SELF_ROOTED
    if let.kind == ir.AssignKind.REFBIND:  # `REFERENCE x =@ <src>` — x aliases src
        return _classify(
            let.init,
            let_defs=let_defs,
            moved_into_self=moved_into_self,
            moved_set=moved_set,
            seen=seen | {name},
            assign_defs=assign_defs,
            returns_ref=returns_ref,
            owned_params=owned_params,
        )
    # An owned local. It co-lives with self ONLY if it is moved into a self-field
    # in-scope (ownership transferred to self). The move lattice confirms it is
    # actually consumed; the syntactic self-move scan confirms the target is self.
    if name in moved_into_self and name in moved_set:
        return MOVED_LOCAL
    return METHOD_LOCAL


# ── per-method + per-module drivers ──────────────────────────────────────────
def classify_cfg_escapes(
    cfg: IrCfg, returns_ref=None, owned_params: frozenset = frozenset()
) -> list[EscapeSite]:
    """Does:    classifies every field-store escape (`.field =@ src`) in one method's CFG.
    When:    analyze_module_escapes, for every body; tests/test_escape_flow.py.
    Expects: cfg: the method's IrCfg, leaf statements flattened into its blocks (as
             ownership_flow and loan_flow rely on). returns_ref: make_returns_ref's
             predicate, or None. owned_params: names of the method's OWNED parameters.
    Returns: a list of EscapeSite, one per field store in block order, each with its
             `self.` field path, lifetime class and `source_key` (the source's root name, or
             None); [] when the body stores no reference into a field.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from ownership_flow.analyze_cfg_moves propagates.
    """
    let_defs: dict = {}
    assign_defs: dict = {}
    moved_into_self: set = set()
    sites: list = []
    for block in cfg.blocks.values():
        for stmt in block.stmts:
            if isinstance(stmt, ir.IrLet):
                let_defs[stmt.name] = stmt
            if (
                isinstance(stmt, ir.IrAssign)
                and not stmt.self_root
                and not stmt.chain
                and stmt.name
            ):
                # A write to a BARE LOCAL. `chain`/`self_root` excluded: those write
                # THROUGH a name into a field or element, which says nothing about
                # what the name itself is rooted in. Collected for every name, so a
                # slot written on several paths is judged on all of them.
                assign_defs.setdefault(stmt.name, []).append(stmt.value)
            elif isinstance(stmt, ir.IrAssign) and stmt.self_root and stmt.is_move:
                root = _root_name(stmt.value)
                if root is not None:
                    moved_into_self.add(root)  # `self.field := local` — local → self
            if _is_field_store(stmt):
                sites.append(stmt)

    # The move-lattice synergy: the set of locals definitely moved out somewhere.
    lattice = analyze_cfg_moves(cfg)
    moved_set = {var for (_bid, var), verdict in lattice.items() if verdict == MOVED_DEFINITELY}

    out: list = []
    for stmt in sites:
        life = _classify(
            stmt.value,
            let_defs=let_defs,
            moved_into_self=moved_into_self,
            moved_set=moved_set,
            returns_ref=returns_ref,
            assign_defs=assign_defs,
            owned_params=owned_params,
        )
        out.append(
            EscapeSite(
                node=stmt,
                field_path=_field_path(stmt),
                lifetime=life,
                source_key=_root_name(stmt.value),
            )
        )
    return out


def _is_reference_valued(expr) -> bool:
    """Does:    tests whether a returned expression itself is reference-typed.
    When:    classify_cfg_ref_returns, selecting its sites.
    Expects: expr: an IR expression.
    Returns: True when the expression's type (seen through shape transitions, else its own)
             has kind REFERENCE; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Asked of the EXPRESSION, not the signature, and that distinction is the whole correctness
    of the site set. A method's `returns` mentioning a REFERENCE does not make every one of
    its RETURNs a reference: `Array.subscript` returns the pair `(REFERENCE T result, STATUS
    s)`, so selecting on the signature swept in the STATUS half and classified 66
    `IrStatusLit` returns as unresolvable reference escapes. They were not unresolvable —
    they were not references.

    A site set that is wrong in this direction is the more dangerous kind: it produces
    UNKNOWNs that look like analysis gaps and invite someone to "improve" the classifier
    until the noise goes away.
    """
    from compiler.common.resolved_type import TypeKind

    rt = getattr(_peel(expr), "type", None) or getattr(expr, "type", None)
    return getattr(rt, "kind", None) is TypeKind.REFERENCE


def classify_cfg_ref_returns(cfg: IrCfg, returns_ref=None) -> list[EscapeSite]:
    """Does:    classifies every reference-typed RETURN in a method: escape shape 2.
    When:    analyze_module_escapes, for a method whose signature returns a REFERENCE.
    Expects: cfg: the method's IrCfg. returns_ref: make_returns_ref's predicate, or None.
    Returns: a list of EscapeSite with `field_path` "<return>", one per reference-valued
             RETURN; [] when there is none.
    Mutates: nothing.
    Fails:   never. It passes no `owned_params`, so an owned parameter returned by
             reference classifies as PARAM here.
    Errors:  none of its own; an error from ownership_flow.analyze_cfg_moves propagates.

    THE 107-SITE BLIND SPOT, CLOSED. `classify_cfg_escapes` walks `_is_field_store` only, so
    of the kernel's 130 indexed escape sites it sees the 23 field stores and **none** of the
    107 `ESCAPE_REF_RETURN`. P0.9 measured this and said so: the stamp "closes a 59-site blind
    spot that exists now". The sites were stamped in 2e and nothing has ever read them.

    The question a ref-return asks is the SAME one a field store asks, about a different
    holder: a field store asks whether the source outlives `self`; a ref return asks whether
    it outlives the CALL. So `_classify` answers both, and `METHOD_LOCAL` is the finding — a
    reference to a local, handed to a caller, is dangling the instant the frame goes.

    `SELF_ROOTED` and `PARAM` are NOT findings here. Returning a reference into `self`
    (`Array.__op_index__`) or into a parameter is the whole point of a view; whether the
    CALLER then outlives the owner is the caller's site to judge, and it is the question
    `make_returns_ref` answers there.
    """
    let_defs: dict = {}
    assign_defs: dict = {}
    moved_into_self: set = set()
    returns: list = []
    for block in cfg.blocks.values():
        for stmt in block.stmts:
            if isinstance(stmt, ir.IrLet):
                let_defs[stmt.name] = stmt
            if (
                isinstance(stmt, ir.IrAssign)
                and not stmt.self_root
                and not stmt.chain
                and stmt.name
            ):
                # A write to a BARE LOCAL. `chain`/`self_root` excluded: those write
                # THROUGH a name into a field or element, which says nothing about
                # what the name itself is rooted in. Collected for every name, so a
                # slot written on several paths is judged on all of them.
                assign_defs.setdefault(stmt.name, []).append(stmt.value)
            elif isinstance(stmt, ir.IrAssign) and stmt.self_root and stmt.is_move:
                root = _root_name(stmt.value)
                if root is not None:
                    moved_into_self.add(root)
            if (
                isinstance(stmt, ir.IrReturn)
                and getattr(stmt, "value", None) is not None
                and _is_reference_valued(stmt.value)
            ):
                returns.append(stmt)
    if not returns:
        return []
    lattice = analyze_cfg_moves(cfg)
    moved_set = {var for (_bid, var), verdict in lattice.items() if verdict == MOVED_DEFINITELY}
    out: list = []
    for stmt in returns:
        life = _classify(
            stmt.value,
            let_defs=let_defs,
            moved_into_self=moved_into_self,
            moved_set=moved_set,
            returns_ref=returns_ref,
            assign_defs=assign_defs,
        )
        out.append(
            EscapeSite(
                node=stmt, field_path="<return>", lifetime=life, source_key=_root_name(stmt.value)
            )
        )
    return out


def _returns_a_reference(mid) -> bool:
    """Does:    tests whether a method's signature returns a REFERENCE.
    When:    analyze_module_escapes, deciding whether to classify a method's returns.
    Expects: mid: a MethodId with `returns`.
    Returns: True when any return type has kind REFERENCE; False otherwise, and for a key
             with no `returns`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Read off `MethodId.returns`, which is why the CFG cache had to be keyed on the full
    signature rather than on `(class, name)` — an overload set can mix reference and value
    returns.
    """
    from compiler.common.resolved_type import TypeKind

    for rt in getattr(mid, "returns", None) or ():
        if getattr(rt, "kind", None) is TypeKind.REFERENCE:
            return True
    return False


def analyze_module_escapes(module: "IrModule", cfgs: dict | None = None, evir=None) -> dict:
    """Does:    classifies the field-store escapes, and the reference returns, of every
             INIT, method and cleanup body of a module.
    When:    verify/driver.run_verify, with the shared CFG cache and the EvIR;
             tests/test_escape_flow.py and test_phase5_steps.py.
    Expects: module: an IrModule. cfgs: the shared `{MethodId: IrCfg}` cache, or None to
             build one. evir: the EvIR, so a callee's reference return can be looked up, or
             None.
    Returns: `{MethodId: [EscapeSite]}`, with only the methods that have a site; verify's
             own result, nothing serialized.
    Mutates: nothing.
    Fails:   with no `evir`, no callee is identified, so no site reads BORROWED_RETURN (the
             pass-unit tests' path).
    Errors:  none of its own; errors from the CFG build and the classifiers propagate.

    INERT here: it fires no diagnostic; run_verify decides what to report from it.

    Item #5: `cfgs` is the shared cache the verify driver builds ONCE and threads into every flow
    pass — `build_module_ir_cfgs` enumerates INIT/extra-inits/methods/cleanup in exactly this
    order, so iterating it is identical to the old per-method build. Passed None (the
    standalone test path) it builds its own. The key is now a `MethodId`, not the
    `(class_id, method_name)` this docstring used to name.
    """
    if cfgs is None:
        cfgs = build_module_ir_cfgs(module)
    # `evir` is optional so every existing caller — the pass-unit tests especially —
    # keeps working unchanged and simply gets no return-side verdict, which is the
    # behaviour they were written against.
    returns_ref = make_returns_ref(evir) if evir is not None else None
    from .ir_cfg import owned_params_by_key

    owned = owned_params_by_key(module)
    out: dict = {}
    for key, cfg in cfgs.items():
        escapes = classify_cfg_escapes(
            cfg, returns_ref=returns_ref, owned_params=owned.get(key, frozenset())
        )
        if _returns_a_reference(key):
            escapes = list(escapes) + classify_cfg_ref_returns(cfg, returns_ref=returns_ref)
        if escapes:
            out[key] = escapes
    return out


def make_returns_ref(evir):
    """Does:    builds a predicate answering whether a call's callee returns a reference.
    When:    analyze_module_escapes, when it has the EvIR; tests/test_phase5_steps.py and
             test_borrowed_return_escape.py.
    Expects: evir: the EvIR, with `facts.contracts` and `sidecars`; either may be missing.
    Returns: the predicate `_ask(call)`: True, False, or None when the callee is
             unidentifiable.
    Mutates: nothing.
    Fails:   never; with no facts and no sidecars every answer is None.
    Errors:  never.

    ONE QUESTION, BOTH DIRECTIONS, which is the whole reason the tiers were merged. A
    first-party callee is answered from this module's own `facts.contracts`; a dependency's
    callee from its `.evir` contract, reached through the sidecars the 3B overlay carries.
    The classifier never learns which side answered.

    THE RETURN SIDE IS THE CROSS-MODULE SHAPE, measured rather than assumed. The kernel marks
    15 classes whose INIT captures a parameter — `ArrayIterator`, `StringView`,
    `ByteBufferView`, `StringIterator`, `LinkedListIterator` — and **zero** consumer `CREATE`
    sites reach them, because a consumer never writes `CREATE ArrayIterator(arr)`; it writes
    `arr->iterator()` or `FOR IN`. So across a module seam the hazard arrives by RETURN, not by
    argument, and `return_escapes` (49 kernel methods) is the operative axis rather than
    `param_escapes` (15).

    `None` WHEN UNIDENTIFIABLE, never False. "This callee does not return a reference" and "I
    could not tell which callee this is" are different answers, and collapsing them would let
    a failed lookup read as a clean bill of health — the shape that made `facts.contracts`
    ship present-and-empty, and the shape the `_guarantors` census counts rather than guesses
    through.
    """
    root_contracts = {}
    facts = getattr(evir, "facts", None) if evir is not None else None
    if facts is not None:
        root_contracts = getattr(facts, "contracts", None) or {}
    sidecars = getattr(evir, "sidecars", None) if evir is not None else None

    def _ask(call) -> "bool | None":
        """Does:    answers whether one call's callee returns a reference.
        When:    _classify, for an IrCall source, through `returns_ref`.
        Expects: call: an IrCall.
        Returns: the root contract's `return_escapes` when the callee is first-party; else the
                 dependency sidecar's contract answer (tier 1, O(1), decodes no body); None when
                 there is no callee, no owning module, no sidecar for it, or no contract.
        Mutates: nothing.
        Fails:   returns None, never False, when the callee cannot be identified.
        Errors:  none of its own; an error from the sidecar index's `contract` propagates.
        """
        mid = getattr(call, "callee", None)
        if mid is None:
            return None
        hit = root_contracts.get(mid)
        if hit is not None:
            return bool(getattr(hit, "return_escapes", False))
        owner = getattr(mid, "owner", None)
        mod = getattr(owner, "module", None)
        if not mod or not sidecars:
            return None
        idx = sidecars.get(mod)
        if idx is None:
            return None
        c = idx.contract(mid)  # tier 1 — O(1), decodes no body
        return None if c is None else bool(getattr(c, "return_escapes", False))

    return _ask
