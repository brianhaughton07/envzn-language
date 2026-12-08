# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/facts.py — first-class, typed analyzer facts (the genuinely cross-cutting
# ones). Step 45: landed definitional layer, INERT until build_ir (step 46).
# Design: evir-step2-design/DESIGN.md §4.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# IMPORTANT REFINEMENT vs IR_DESIGN.md §1's AnalysisFacts sketch.
#   The recon (DESIGN.md §4 "Fact Inventory") found ~20 distinct analyzer outputs
#   the emitter consumes. Most are PER-CLASS or PER-METHOD properties
#   (singleton/abstract/value-class sets, pipe-return info, ref-return positions,
#   __op_index__ presence, mutating methods, reference fields, field renames).
#   In a real IR those belong ON the declaration nodes (IrClass / IrMethod /
#   IrField — see nodes.py), NOT in a side map keyed by name. Attaching them to
#   nodes is the entire point of the IR — it is what lets the emitter delete its
#   ~16 __init__ registries (IMPLIED_IR §6.3).
#
#   So this AnalysisFacts is deliberately LEAN. It holds only what is NOT a
#   property of a single decl node:
#     • moves     (a CFG-point × var lattice — inert in V2, load-bearing in V3)
#     • handle_guarantors (lifetime pass output; not emitter-consumed, kept whole)
#     • cross-module instantiation catalog (Step-3 monomorphization needs it;
#       nothing produces it today — IR_DESIGN council D2)
#   Everything else from the inventory is a documented node field (see nodes.py).
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from compiler.common.resolved_type import ResolvedType, TypeId


# NOTE (2026-07-13): the `Nid = int` alias is GONE, with the `narrowing` side map
# it existed to key. A Nid was a PROCESS-LOCAL counter (`ast_nodes._nid_counter =
# itertools.count(0)`, restarting at 0 every compiler process), so serializing one
# into a `.evir` and overlaying it into a consumer that numbered its own AST from 0
# would silently bind the wrong fact to the wrong branch. NarrowFact now lives ON
# `IrClause` (nodes.py) — the join is deleted, not module-qualified.


# ── method identity (for the few method-keyed facts + IrCall.callee) ─────────
@dataclass(frozen=True)
class MethodId:
    """The COMPLETE identity of a method: owner + name + the full signature.

    `arity: int` was the identity here until 2026-07-13, and it was NOT unique —
    Envzn overloads by arg TYPE, not just count, so an arity key silently collides.
    Measured across the tree: 12 METHOD collisions (`DynamicString.equals/1`,
    `DynamicString.find/1`, `Convert.toString/1`, …) and 8 INIT collisions
    (`DataValue.INIT/1` alone has FOUR overloads: boolean / number / String /
    Array[DataValue]). A `guarantors` map keyed that way binds one method's
    lifetime facts to another's; a `.evir` overlay keyed that way splices the wrong
    body into the wrong constructor. Both are silent miscompiles.

    So identity is the full signature. Return types are included deliberately: they
    are not needed to disambiguate overloads, they are there so any drift between a
    `.headers`-lowered member and its `.evir` counterpart fails AT THE SEAM rather
    than being trusted on a partial match (Brian, 2026-07-13).

    Two constructors, one type:
      • from a DECLARATION — the full signature is already in hand when lowering.
      • from a CALL SITE   — via `type_inference.resolve_overload`, which picks the
        overload ONCE here so the emitter never re-resolves.

    `params` is the RESOLVED CALLEE'S DECLARED param types, not the call's argument
    types (they differ under widening). For an owner-less call (FOREIGN bind, LAMBDA
    param, free function) there is no declaration to resolve against, so `params`
    carries the argument types — those have no overloading in Envzn, so identity
    still holds."""

    owner: TypeId | None  # None for FOREIGN / free functions
    name: str
    params: tuple[ResolvedType, ...] = ()
    returns: tuple[ResolvedType, ...] = ()  # multi-/pipe-returns included
    # Phase 4d.1: True only when `params` was resolved against a DECLARATION
    # (a normal owner method, a FOREIGN BIND signature, or an inferred LAMBDA
    # param signature) — False when it is the arg-type fallback (an
    # unresolvable owner-less call: a type-param receiver, a `_cxx*`
    # intrinsic, or a bare `LAMBDA` param with no inferred signature). The
    # `coerce_pass` wraps a call argument ONLY when this is True: an arg-type
    # fallback's "params" ARE the args, so gating on it would never find a
    # crossing and would just be lying about having asked the question.
    params_declared: bool = False
    # The callee's SYMBOL (constitution II.D(c)): equal to the definition's
    # `IrMethod.symbol`. An annotation, not identity (compare=False).
    symbol: str | None = field(default=None, compare=False)

    @property
    def arity(self) -> int:
        """Does:    counts the method's parameters: a back-compat, read-only view.
        When:    tests (tests/test_build_ir_expr.py); no caller in the compiler. It is NOT identity:
                 see the class docstring.
        Expects: nothing.
        Returns: `len(self.params)`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return len(self.params)


# ── narrowing (IS VALID / WHEN-IS) — NODE-ATTACHED, not a side map ───────────
@dataclass(frozen=True)
class NarrowFact:
    """The set of names unwrapped inside a branch. Lives ON `IrClause.narrow`
    (nodes.py) — one per IF/ELIF condition, which is what a narrowing IS. It is
    NOT keyed into an `AnalysisFacts` side map any more (see the Nid note above).

    Per IR_DESIGN council E1 we carry TWO sets:
      • emit    — the WEAKER set the current emitter computes flow-positionally
                  (emitter.py:967, _narrowed_locals/_narrowed_self_fields). This
                  is the byte-identical flip target.
      • strong  — the STRONGER field-validity set (branch-merge / loop-fixpoint /
                  OR-intersection). The delta `strong - emit` IS the Bug #181
                  ledger (negatives/whenIsMethodSourced).
    Conflating them fails the moment a kernel method uses an OR-cond narrowing."""

    emit_locals: frozenset[str] = frozenset()
    emit_self_fields: frozenset[str] = frozenset()
    strong_locals: frozenset[str] = frozenset()
    strong_self_fields: frozenset[str] = frozenset()


# ── moves (CFG-point lattice — NOT node-keyed; council E2) ───────────────────
@dataclass(frozen=True)
class MoveFact:
    """Whether `var` is (definitely / possibly) moved at a CFG block. Keyed by
    (MethodId, block_id, var) NOT nid — an nid-keyed map collapses the cross-branch
    distinction IrDrop placement depends on (move_analysis.py is a name-keyed
    lattice merged by intersection/union). INERT in V2 (clang RAII handles
    drops); the IR carries it forward for V3 drop insertion.

    The `MethodId` in the key is LOAD-BEARING (fixed 2026-07-13). `block_id` comes
    from a PER-METHOD CFG and restarts at 0 in every method, so a bare
    (block_id, var) key — which is what this map used to have — makes two different
    methods that each own a block `3` with a var `x` COLLIDE, inside a single
    module. The analyze-side map has always keyed (class, method, block_id, var)
    (analyze/facts.py:_moves); the EvIR side had silently dropped that scoping.
    Latent only because build_ir never populated the map."""

    definitely_moved: bool
    reason: str = ""


# ── per-method summary (the tier-1 cache of the sidecar design §3.1) ─────────
@dataclass(frozen=True)
class MethodContract:
    """What a walk would learn by entering this method, cached so it need not.

    A CACHE and never an authority: it is derived from a body that ships in the
    same sealed file, so it can always be recomputed and compared. That is what
    makes it safe to consult first — unlike a frozen contract, which cannot be
    re-derived and would make the fastest path the one with no check."""

    #: per-parameter escape verdict, positional; True = escapes into a field
    param_escapes: tuple[bool, ...] = ()
    #: does the RETURN carry a reference out
    return_escapes: bool = False
    #: SELF / INIT_PARAM / LOCAL / UNKNOWN — reuses GuarantorInfo's vocabulary
    guarantor: str = "UNKNOWN"
    #: params/returns contributing a `_ev_shared` strong edge — a CONTRIBUTION,
    #: not a boolean, so the acyclicity DAG assembles ACROSS a module seam. This
    #: is what closes the cross-module Bug #275 / gh #78 case.
    strong_edges: tuple[str, ...] = ()


# ── lifetime pass output (lifetime_analysis.py handle_guarantors) ────────────
@dataclass(frozen=True)
class GuarantorInfo:
    """Per (class, method): which local handles are guaranteed alive and by what
    (SELF / INIT_PARAM / LOCAL / UNKNOWN). Consumed by reference diagnostics, not
    the emitter; promoted whole so the fact survives in the IR boundary."""

    handles: Mapping[str, str] = field(default_factory=dict)


# ── cross-module instantiation catalog (Step-3 producer; none today) ─────────
@dataclass(frozen=True)
class Instantiation:
    """A concrete parametric instantiation seen across the module boundary —
    e.g. `Array[Foo]` materialized in a consumer against a `.headers` decl. The
    Step-3 monomorphization engine's work-list seed (E12/E18, IR_DESIGN D2).
    Nothing produces this today; build_ir's terminal walk + the dep catalog do.
    Inert in V2 (clang instantiates templates)."""

    template: TypeId
    args: tuple[ResolvedType, ...]
    # The use that required it, `(file, line, col)` — the `at=` a consumer's
    # diagnostic needs, carried rather than recomputed (#76 Phase 4). Not
    # identity: one instantiation used in two places is one catalog member.
    site: tuple[str, int, int] | None = field(default=None, compare=False)


# ── the container ────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class AnalysisFacts:
    """The lean, first-class facts object. No `getattr`-default escape hatch:
    a field is populated by build_ir or the build is malformed (IR_DESIGN §1).

    Block ids are CFG basic-block identities (analyze/cfg.py, Step-1 U5). The
    move facts are produced by passes that today only fire diagnostics
    (move_analysis.py:186 stores nothing) — Step-1 U6/U7 make them record.

    `narrowing` is GONE (2026-07-13): a NarrowFact is a property of one IF/ELIF
    condition, so it lives on `IrClause.narrow` (nodes.py) rather than in a map
    keyed by a process-local Nid.

    ── ABSENCE IS NOT EMPTINESS (2026-09-05) ────────────────────────────────────
    Every field here defaults to `None`, which means NOT COMPUTED. An empty
    container means COMPUTED, AND THERE ARE NONE. They used to be the same value,
    so `instantiations == ()` meant both "this program instantiates nothing" and
    "nobody ran the collector" — indistinguishable to a consumer, while the
    standing ruling requires the walk to REFUSE when it cannot follow something,
    which it can only do if absence is visible.

    Same discipline as `SiteMark.UNSET` on the node side: the "nobody looked"
    state gets its own value instead of borrowing the innocent one."""

    moves: Mapping[tuple[MethodId, int, str], MoveFact] | None = None
    guarantors: Mapping[MethodId, GuarantorInfo] | None = None
    # A SET (#76 Phase 4): a consumer asks membership, never position.
    instantiations: frozenset[Instantiation] | None = None
    # A per-MethodId summary: escape verdict per REFERENCE/SHARED/owning param and
    # return, lifetime guarantor, and the strong-edge CONTRIBUTION that lets the
    # E3033 acyclicity DAG assemble across a module seam.
    #
    # A CACHE, not a frozen contract. The library open world was CUT (Brian,
    # 2026-09-01): epm ships source only, so a dependency's bodies are always
    # present and the executable's closed-world walk always applies and is
    # strictly more precise. This slot exists so the common cross-module lookup is
    # an O(1) hit instead of a body decode — it never becomes an authority that
    # DISPLACES the bodies it was derived from.
    contracts: "Mapping[MethodId, MethodContract] | None" = None


def seam_key(mid: "MethodId") -> "MethodId":
    """Does:    rewrites `mid` so every template instance in it is written ONE way: as its §9 type
             symbol, under the template's HOME module (gh #486).
    When:    both sides of the dependency seam: SidecarIndex (evir/sidecar_index.py) keys its raw
             method map and contract table with it, and looks a MethodId up through it. Also
             tests/test_seam_key.py.
    Expects: mid: a MethodId, or None.
    Returns: a MethodId with the owner and every parameter and return type rewritten; None for None.
             Idempotent: `seam_key(seam_key(m)) == seam_key(m)`.
    Mutates: nothing; `mid` is never changed.
    Fails:   a generic spelling whose arguments cannot be written as a symbol (an open type
             parameter) is left as it is, with its arguments keyed in turn.
    Errors:  never.

    A dependency's sidecar and a consuming build name the same instance three ways:

      • the producer, as the instance it minted —
            `ENVZN:ValueIterator[char32]` @ module `ENVZN`;
      • a consumer that minted its own copy — the same name @ ITS module, because
        an instance's `TypeId.module` is the module that minted it
        (`IrClass.template_id`);
      • a consumer that did not — the generic spelling, `ValueIterator` @ `ENVZN`
        with `args=(char32,)`, which is what the `.headers` tier lowers to.

    A full-signature `MethodId` built from one never equals one built from another,
    so a dependency body was unreachable from every consumer for every method whose
    signature names an instance, and the walks that needed it skipped it in silence
    (#248). Both sides of the seam pass through here, so each reads one rule.

    The symbol is the instance's identity — template, home and every argument — so
    nothing about the full-signature match is relaxed: two instances of one template
    stay apart, and an authored type keeps its own module.
    """
    import dataclasses as _dc
    from compiler.common.instance_names import looks_like_instance
    from compiler.common.resolved_type import LANGUAGE_MODULE, TypeKind

    nominal = (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.INTERFACE, TypeKind.STRUCT)

    def symbol(t) -> "str | None":
        """Does:    spells `t` as a §9 type ARGUMENT (the rule `common/template_names._arg` writes).
        When:    seam_key.ty, for a nominal type with arguments or an instance name, and recursively
                 on itself for each argument.
        Expects: t: a resolved type.
        Returns: the bare name of a declared primitive; `ENVZN:NativeArray[<inner>]` for a
                 one-argument array (§19.2); an instance's own name; `<module>:<Name>[<args>]` for a
                 nominal type declared in a real module. None for anything else.
        Mutates: nothing.
        Fails:   None for a type with no declaration, a non-nominal kind, a language-module or
                 `<...>` module, or any argument that cannot be spelled (an open type parameter).
        Errors:  never.
        """
        d = getattr(t, "decl", None)
        if t.kind is TypeKind.PRIMITIVE and d is not None:
            return d.name
        if t.kind is TypeKind.ARRAY and len(t.args or ()) == 1:
            inner = symbol(t.args[0])
            return None if inner is None else f"ENVZN:NativeArray[{inner}]"  # §19.2
        if t.kind not in nominal or d is None:
            return None
        if looks_like_instance(d.name):
            return d.name
        if not d.module or d.module == LANGUAGE_MODULE or d.module.startswith("<"):
            return None
        args: list[str] = []
        for a in t.args or ():
            got = symbol(a)
            if got is None:
                return None
            args.append(got)
        return f"{d.module}:{d.name}" + (f"[{','.join(args)}]" if args else "")

    def tid(t):
        """Does:    moves an instance's TypeId to the template's HOME module, the part of its name
                 before the `:`.
        When:    seam_key, for the owner, and seam_key.ty, for each type's declaration.
        Expects: t: a TypeId, or None.
        Returns: the TypeId with `module` set to the home; `t` itself when it is None, not an
                 instance name, or already at home.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if t is None or not looks_like_instance(t.name):
            return t
        home = t.name.partition(":")[0]
        return t if t.module == home else _dc.replace(t, module=home)

    def ty(t):
        """Does:    rewrites one resolved type into its seam form.
        When:    seam_key, for each parameter and return type, and recursively on itself for each
                 type argument.
        Expects: t: a resolved type, or any other value.
        Returns: for a nominal instance whose symbol is an instance name, a type naming the symbol
                 at its home with no arguments; otherwise the type with its declaration moved home
                 (seam_key.tid) and its arguments rewritten in turn. A non-ResolvedType is returned
                 unchanged.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if not isinstance(t, ResolvedType):
            return t
        if (
            t.kind in nominal
            and t.decl is not None
            and (t.args or looks_like_instance(t.decl.name))
        ):
            sym = symbol(t)
            if sym is not None and looks_like_instance(sym):
                return _dc.replace(t, decl=TypeId(sym, None, sym.partition(":")[0]), args=())
        return _dc.replace(t, decl=tid(t.decl), args=tuple(ty(a) for a in (t.args or ())))

    if mid is None:
        return mid
    return _dc.replace(
        mid,
        owner=tid(mid.owner),
        params=tuple(ty(t) for t in (mid.params or ())),
        returns=tuple(ty(t) for t in (mid.returns or ())),
    )


def method_id_of(owner, decl, resolve=None) -> "MethodId":
    """Does:    builds a declaration's OWN MethodId, read from its signature.
    When:    build_ir's facts_build (routing guarantors, with `resolve`) and entry_main; verify's
             ir_cfg, ref_lifecycle and loan_flow, when they key a body or match a callee.
    Expects: owner: the owning TypeId, or None. decl: a method or INIT declaration (IR or AST) with
             `name`, `params`, `return_type` and `extra_returns`. resolve: turns a declared type
             into a ResolvedType, or None when the types are already resolved.
    Returns: a MethodId with the declared parameter types, the return types (the primary first, then
             the extra returns) and `params_declared=True`.
    Mutates: nothing.
    Fails:   a parameter or return with no type, or one `resolve` maps to None, is left out of the
             key; a declaration with no name gets the name "".
    Errors:  none of its own; an exception from `resolve` propagates.

    THE INVERSE OF `type_inference.method_id`, and deliberately a different
    function. That one resolves an OVERLOAD from call-site argument types and
    needs the builder's overload table; this one is handed a DECLARATION, which
    already IS one signature — there is nothing to resolve, only to read. Keeping
    them apart is what lets `facts_build` build a correct key where no builder
    exists, which is precisely where it runs.

    WHY A TRUNCATED KEY IS WORSE THAN NO KEY. `facts_build` used to construct
    `MethodId(owner, name, params=(), returns=())` even for entries it could
    route unambiguously. Nothing a consumer builds from a declaration equals that
    value, so every lookup missed — and missed SILENTLY, because "no entry" and
    "wrong key" are the same observation to the caller. The routed count looked
    healthy while the map was unusable.

    Return types are included because `MethodId` includes them: not to
    disambiguate overloads, but so drift between a `.headers`-lowered member and
    its `.evir` counterpart fails AT THE SEAM rather than being trusted on a
    partial match.
    """
    # `resolve` bridges an AST declaration into `ResolvedType`s. It exists
    # because the two callers hold different things: `build_ir` has `IrMethod`s
    # whose types are already resolved, while `facts_build` routes guarantors off
    # the AST `Program`, whose `TypeRef`s are neither hashable nor what `MethodId`
    # declares. Passing the bridge in keeps ONE identity rule here and leaves type
    # resolution with `type_resolution.resolve_typeref`, which owns it.
    conv = resolve or (lambda x: x)

    def _types(seq):
        """Does:    resolves the types of a sequence of parameters or extra returns.
        When:    method_id_of, for `params` and `extra_returns`.
        Expects: seq: items carrying a `type`, or None.
        Returns: a tuple of the resolved types, in order; empty for None.
        Mutates: nothing.
        Fails:   an item with no type, or one the resolver maps to None, is skipped.
        Errors:  none of its own; an exception from the resolver propagates.
        """
        out = []
        for item in seq or ():
            ty = getattr(item, "type", None)
            if ty is None:
                continue
            got = conv(ty)
            if got is not None:
                out.append(got)
        return tuple(out)

    params = _types(getattr(decl, "params", None))
    ret = getattr(decl, "return_type", None)
    returns: tuple = ()
    if ret is not None:
        got = conv(ret)
        if got is not None:
            returns = (got,)
    returns = returns + _types(getattr(decl, "extra_returns", None))
    # `params_declared=True`, and leaving it at its default was a silent
    # catastrophe. The field (added 2026-09-09) means "this signature came from a
    # real declaration match" as opposed to the arg-type fallback the analyzer uses
    # for a call that will not resolve. THIS FUNCTION IS HANDED A DECLARATION — the
    # most declared a signature can be — so False was a false statement about the
    # value, and it made every `MethodId` built here unequal to the one a call site
    # builds. Measured before the fix: 1,654 kernel call sites, ZERO matching a CFG
    # key in the same module; 1,103 contracts and 1,202 guarantors all keyed
    # `False` while every callee carried `True`.
    #
    # It failed as a CLEAN ANSWER, not as an error: the escape classifier asked
    # "does this callee return a reference?", missed, and reported "no". The same
    # default broke `translate` a day earlier (00c5ba4e) — "exact resolution went to
    # zero, and nothing raised".
    return MethodId(
        owner=owner,
        name=getattr(decl, "name", ""),
        params=params,
        returns=returns,
        params_declared=True,
    )
