# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/facts.py — first-class AnalysisFacts (dual-write)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.facts
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The de-facto IR today is the AST plus a scatter of monkey-patched side-table
#   attributes (`program.ref_returning_methods`, `program.shared_eligible_types`,
#   …) and a parallel set of maps the retired emitter recomputed in its
#   `Emitter.__init__`.
#   `AnalysisFacts` is the typed container that will become `EvIR.facts`. It is
#   a DUAL-WRITE: populated alongside today's attributes and proven equal, while
#   every consumer still reads the old attributes. So it is zero-build-impact —
#   nothing reads `program.facts` yet; `run_golden.sh` stays byte-identical.
#
# ── What it carries ──────────────────────────────────────────────────────────
#   (A) The 7 PROMOTED program-level analysis outputs — lifted by value
#       off `program` / `program.symbols`, where analyzer passes already attach
#       them:
#         ref_returning_methods           (analyze/pipeline_definition.py)
#         ref_returning_by_class          (analyze/pipeline_definition.py)
#         handle_guarantors               (lifetime_analysis)
#         shared_eligible_types           (shared_eligibility_diagnostics)
#         no_start                        (analyzer)
#         cloneable_classes               (symbols)
#         blittable_types                 (symbols)
#
#   (B) The emitter-consumed maps that were MISSING — brought in here
#       so they are visible and covered, not silently recomputed in emit. Four
#       are pure AST scans and are REBUILT here independently (the equality proof
#       `assert_emitter_matches` showed the rebuild matched `Emitter.__init__`
#       byte-for-byte over the whole corpus; it went with that emitter):
#         reference_returning_positions   (its _reference_returning_methods_positions)
#         classes_with_op_index           (its _classes_with_op_index)
#         variadic_opaque_methods         (its _variadic_opaque_methods)
#         templated_classes               (its _templated_classes)
#
#   CARVED OUT, with reason, enforced by the
#   grep-gate in tests/test_facts.py so nothing NEW slips in invisibly:
#     • `_cloneable_closure` — it is literally `set(symbols.cloneable_classes)`,
#       i.e. a copy of the promoted `cloneable_classes` fact; the equality proof
#       checks it against `cloneable_classes`, so no separate field is needed.
#     • `_pipe_returning_methods` — built via the emitter-internal
#       `_build_pipe_info` and the FOREIGN-BIND `_foreign_bind_by_name` table,
#       neither of which exists analyzer-side. It migrates to facts when the
#       pipe-info builder moves out of the emitter.
#
#   `attach` is the terminal dual-write pass. The emit-time proof
#   `assert_emitter_matches` is gone with the emitter it compared.
# ─────────────────────────────────────────────────────────────────────────────
"""First-class AnalysisFacts container + dual-write producer."""

from __future__ import annotations

from dataclasses import dataclass, field, fields as dc_fields, is_dataclass

from compiler.common.ast_nodes import (  # noqa: F401  (TypeRef kept parallel to emitter imports)
    TypeRef,
    VarDecl,
    AssignStmt,
    IfStmt,
    IsValidExpr,
    VarRef,
    FieldAccess,
    SelfRef,
    BinaryExpr,
    WhileStmt,
    ForStmt,
    ForInStmt,
    ForEachStmt,
    LoopIterStmt,
    CStyleForStmt,
    UntilStmt,
    DoWhileStmt,
    RepeatStmt,
    MatchStmt,
    ValueMatchStmt,
    TryStmt,
    WhenImplementsStmt,
    SynchronizedStmt,
    ConcurrentStmt,
    ParallelStmt,
    UnsafeStmt,
    BlockStmt,
)
from compiler.analyze.control_flow_scope import (
    executable_bodies,
    index_for,
    member_name,
    owner_params,
)


@dataclass(frozen=True)
class MoveFact:
    """A move-out recorded on the CFG (§E2): the value in some local was moved
    by a `:=` statement located in a given basic block. Keyed by
    (class, body, block_id, var-name) so the cross-branch distinction IrDrop
    placement needs survives (an nid-keyed map would collapse it). `source_nid`
    is the moved VarRef's nid (provenance); `into` is the destination local."""

    source_nid: object = None
    into: str = ""


@dataclass(frozen=True)
class StrongNarrowFact:
    """The STRONGER analyzer-side narrowing a condition induces, from
    field_validity_diagnostics. Unlike NarrowFact it
    does NOT separate locals from self-fields (field_validity tracks them in one
    set) and it handles OR-intersection, which the emitter's collector does
    not — so `pos`/`neg` here are SUPERSETS of NarrowFact's pos/neg unions. The
    delta strong⊋emit is recorded in negatives/whenIsMethodSourced."""

    pos: frozenset = frozenset()  # narrowed when the cond is TRUE
    neg: frozenset = frozenset()  # narrowed when the cond is FALSE (IS NOT VALID)


@dataclass(frozen=True)
class NarrowFact:
    """The Optional-narrowing a single IF/ELIF condition induces, exactly as the
    retired emitter's narrowing collectors computed it. `pos_*` is the
    truthy-branch narrowing (`<x> IS VALID` → narrow x); `neg_*` is the
    post-exit narrowing the negated form drives (`IF x IS NOT VALID { THROW }`
    → x narrowed after the IF). Both are pure functions of the condition AST."""

    pos_locals: frozenset = frozenset()
    pos_fields: frozenset = frozenset()
    neg_locals: frozenset = frozenset()
    neg_fields: frozenset = frozenset()


@dataclass
class AnalysisFacts:
    # ── (A) the 7 promoted program-level outputs (by value) ──────────────────
    ref_returning_methods: object = None
    ref_returning_by_class: object = None
    handle_guarantors: object = None
    shared_eligible_types: object = None
    no_start: object = None
    cloneable_classes: set = field(default_factory=set)
    blittable_types: set = field(default_factory=set)
    # ── (B) emitter-consumed maps, independently rebuilt from the AST ─────────
    reference_returning_positions: dict = field(default_factory=dict)
    classes_with_op_index: set = field(default_factory=set)
    variadic_opaque_methods: dict = field(default_factory=dict)
    templated_classes: dict = field(default_factory=dict)
    # ── (C) materialized narrowing — narrowing_emit. Keyed by the IF/ELIF
    #        condition node's nid → NarrowFact. Matched the retired emitter's
    #        narrowing collectors
    #        (proven by the retired EV_FACTS_ASSERT check). Inline-spliced conds (fresh
    #        nids minted at emit) are absent here — facts are built pre-inline. ──
    narrowing_emit: dict = field(default_factory=dict)
    # narrowing_strong — the STRONGER analyzer narrowing from
    # field_validity_diagnostics (OR-intersection etc.). Same nid keys as
    # narrowing_emit; values are StrongNarrowFact. narrowing_strong ⊇ emit — the
    # delta is a known, recorded difference. No emit-time assert: it does NOT match emit
    # by design (that is the whole point of keeping the two facts separate).
    narrowing_strong: dict = field(default_factory=dict)
    # moves — `:=` move-outs recorded on the CFG, keyed by
    # (class, body, block_id, var-name) → MoveFact. Covers the loop forms
    # move_analysis skips (Until/DoWhile/Repeat), since it walks cfg.py's
    # blocks. The carrier the IrDrop-insertion pass will consume.
    moves: dict = field(default_factory=dict)
    # instantiation_catalog — every concrete instantiation of a
    # generic seen anywhere in the program: {generic-base-name → frozenset of
    # concrete arg-signature tuples}, e.g. {"Array": {("Channel",), ("int32",)}}.
    # Monomorphization needs this (including cross-module `Array[Foo]`);
    # nothing produced it before. A pure catalog — never read by emit today.
    instantiation_catalog: dict = field(default_factory=dict)


# ── producers for the rebuilt maps (mirror the retired Emitter.__init__) ─────


def _reference_returning_positions(program, dep_programs) -> dict:
    # Mirror of the retired emitter: seed kernel intrinsic, then local + dep methods.
    """Does:    maps each method name to the per-position reference flags of its returns.
    When:    build_facts, filling `reference_returning_positions`.
    Expects: program: the analyzed Program. dep_programs: {namespace: dependency Program},
             or None.
    Returns: {method name: [primary returns a reference, then one flag per extra return]},
             seeded with the kernel intrinsic `lookupReference: [True, False]`. Only a
             method with at least one reference return appears; this program's classes
             are read first, then each dependency's, and a later method of the same bare
             name replaces an earlier one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A mirror of the map the retired emitter built in `Emitter.__init__`
    (`_reference_returning_methods_positions`).
    """
    out: dict = {"lookupReference": [True, False]}
    progs = [program] + [dp for dp in (dep_programs or {}).values()]
    for prog in progs:
        for c in getattr(prog, "classes", []) or []:
            for m in c.methods:
                primary = getattr(m, "returns_is_reference", False)
                extras = [getattr(p, "is_reference", False) for p in m.extra_returns]
                if primary or any(extras):
                    out[m.name] = [primary] + extras
    return out


def _classes_with_op_index(program, dep_programs) -> set:
    """Does:    names the classes that declare an `__op_index__` method.
    When:    build_facts, filling `classes_with_op_index`.
    Expects: program: the analyzed Program. dep_programs: {namespace: dependency Program},
             or None.
    Returns: the class names, from this program and every dependency; empty when none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A mirror of the retired emitter's `_classes_with_op_index`.
    """
    out: set = set()
    progs = [program] + [dp for dp in (dep_programs or {}).values()]
    for prog in progs:
        for c in getattr(prog, "classes", []) or []:
            if any(getattr(m, "name", None) == "__op_index__" for m in c.methods):
                out.add(c.name)
    return out


def _variadic_opaque_methods(program, dep_programs) -> dict:
    """Does:    finds the methods whose last parameter is a variadic `opaque`.
    When:    build_facts, filling `variadic_opaque_methods`.
    Expects: program: the analyzed Program. dep_programs: {namespace: dependency Program},
             or None.
    Returns: {(class name, method name): index of that last parameter}, over this program
             and every dependency; empty when none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A mirror of the retired emitter's `_variadic_opaque_methods`.
    """
    out: dict = {}
    progs = [program] + [dp for dp in (dep_programs or {}).values()]
    for prog in progs:
        for c in getattr(prog, "classes", []) or []:
            for m in c.methods:
                ps = getattr(m, "params", None) or []
                if (
                    ps
                    and getattr(ps[-1], "variadic", False)
                    and getattr(ps[-1].type, "name", None) == "opaque"
                ):
                    out[(c.name, m.name)] = len(ps) - 1
    return out


# ── narrowing_emit — replicas of the retired emitter's narrowing collectors ──


def _narrow_pos(cond) -> tuple:
    """Does:    computes the truthy-branch narrowing of a condition: the locals and
             self-fields it proves valid when it is TRUE.
    When:    _narrow_fact_for, and itself for each side of an AND.
    Expects: cond: an IF/ELIF condition expression.
    Returns: (locals, fields): `x IS VALID` gives local `x`, `.f IS VALID` gives field
             `f`; an AND (`&&`, `AND`, `and`) unions both sides. Two empty sets for
             anything else, an OR included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    An exact replica of NarrowingEmitMixin._collect_narrowed_from_cond, the collector of
    the retired emitter.
    """
    locals_set: set = set()
    fields_set: set = set()
    if isinstance(cond, IsValidExpr) and not cond.negated:
        t = cond.expr
        if isinstance(t, VarRef):
            locals_set.add(t.name)
        elif isinstance(t, FieldAccess) and isinstance(t.obj, SelfRef):
            fields_set.add(t.field)
    elif isinstance(cond, BinaryExpr) and cond.op in ("&&", "AND", "and"):
        ls1, fs1 = _narrow_pos(cond.left)
        ls2, fs2 = _narrow_pos(cond.right)
        locals_set, fields_set = ls1 | ls2, fs1 | fs2
    return locals_set, fields_set


def _narrow_neg(cond) -> tuple:
    """Does:    computes the post-exit narrowing of a condition: the locals and
             self-fields its `IS NOT VALID` tests name, valid after an IF that exits.
    When:    _narrow_fact_for, and itself for each side of an AND.
    Expects: cond: an IF/ELIF condition expression.
    Returns: (locals, fields): `x IS NOT VALID` gives local `x`, `.f IS NOT VALID` gives
             field `f`; an AND (`&&`, `AND`, `and`) unions both sides. Two empty sets for
             anything else, an OR included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    An exact replica of NarrowingEmitMixin._collect_narrowed_from_negated_cond, the
    collector of the retired emitter.
    """
    locals_set: set = set()
    fields_set: set = set()
    if isinstance(cond, IsValidExpr) and cond.negated:
        t = cond.expr
        if isinstance(t, VarRef):
            locals_set.add(t.name)
        elif isinstance(t, FieldAccess) and isinstance(t.obj, SelfRef):
            fields_set.add(t.field)
    elif isinstance(cond, BinaryExpr) and cond.op in ("&&", "AND", "and"):
        ls1, fs1 = _narrow_neg(cond.left)
        ls2, fs2 = _narrow_neg(cond.right)
        locals_set, fields_set = ls1 | ls2, fs1 | fs2
    return locals_set, fields_set


def _narrow_fact_for(cond) -> NarrowFact:
    """Does:    builds the NarrowFact one condition induces.
    When:    _narrowing_emit, for each IF/ELIF condition.
    Expects: cond: an IF/ELIF condition expression.
    Returns: a NarrowFact with the pos_* sets from _narrow_pos and the neg_* sets from
             _narrow_neg, frozen.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    pl, pf = _narrow_pos(cond)
    nl, nf = _narrow_neg(cond)
    return NarrowFact(
        pos_locals=frozenset(pl),
        pos_fields=frozenset(pf),
        neg_locals=frozenset(nl),
        neg_fields=frozenset(nf),
    )


def _if_conditions(index) -> list:
    """Does:    lists the condition of every IF and ELSE IF in the program, in source order.
    When:    _narrowing_emit and _narrowing_strong.
    Expects: index: the program's node index.
    Returns: the condition expressions; empty when the program has no IF.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    It reads them off the node index, so an IF in a CONVERSIONS operator, in CLEANUP or in
    a lambda's body is read like one in a METHOD.
    """
    conds = []
    for entry in index.nodes_of_kind("IfStmt"):
        s = entry.node
        conds.append(s.if_clause.cond)
        conds.extend(ec.cond for ec in (s.elif_clauses or []))
    return conds


def _narrowing_emit(index) -> dict:
    """Does:    computes the narrowing of every IF/ELIF condition in this program, keyed by
             the condition's nid.
    When:    build_facts, filling `narrowing_emit`.
    Expects: index: the program's node index.
    Returns: {condition nid: NarrowFact}; empty when there is no IF.
    Mutates: nothing.
    Fails:   a condition with no nid is left out.
    Errors:  never.

    This program only: a dependency's narrowing belongs to the dependency's own facts.
    """
    out: dict = {}
    for cond in _if_conditions(index):
        nid = getattr(cond, "nid", None)
        if nid is not None:
            out[nid] = _narrow_fact_for(cond)
    return out


def _narrowing_strong(index) -> dict:
    """Does:    computes the STRONG narrowing of every IF/ELIF condition, keyed by the
             condition's nid.
    When:    build_facts, filling `narrowing_strong`.
    Expects: index: the program's node index.
    Returns: {condition nid: StrongNarrowFact} whose pos/neg are the names
             field_validity_diagnostics' _collect_narrowed and _collect_negated_narrowed
             give; empty when there is no IF.
    Mutates: nothing.
    Fails:   a condition with no nid is left out.
    Errors:  never.

    It uses field_validity_diagnostics' OWN collectors (an intra-analyze import, same
    layer, no duplication), so narrowing_strong can never drift from the diagnostic that
    defines correct narrowing. The import is local to avoid import-order fragility at
    module load.
    """
    # Local import to avoid any import-order fragility at module load.
    from compiler.analyze.field_validity_diagnostics import (
        _collect_narrowed,
        _collect_negated_narrowed,
    )

    out: dict = {}
    for cond in _if_conditions(index):
        nid = getattr(cond, "nid", None)
        if nid is not None:
            out[nid] = StrongNarrowFact(
                pos=frozenset(_collect_narrowed(cond)),
                neg=frozenset(_collect_negated_narrowed(cond)),
            )
    return out


# ── instantiation_catalog — concrete generic instantiations ──────────────────


def _type_sig(tr) -> str:
    """Does:    spells a TypeRef as a canonical signature, nesting through its parameters.
    When:    _instantiation_catalog, for each instantiation's arguments, and itself for
             nested parameters.
    Expects: tr: a TypeRef.
    Returns: the bare name for a non-parametric type, else `Array[Channel]` or
             `Dictionary[String,Array[int32]]` (no spaces); `?` stands for a missing name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    name = getattr(tr, "name", None) or "?"
    params = getattr(tr, "params", None) or []
    if not params:
        return name
    return name + "[" + ",".join(_type_sig(p) for p in params) + "]"


def _collect_parametric_typerefs(obj, acc, visited):
    """Does:    collects every parametric TypeRef (one with non-empty `params`)
             reachable from an AST object.
    When:    _instantiation_catalog, once per declaration list of the program.
    Expects: obj: any AST object, list or tuple, or None. acc: the list to append to.
             visited: the ids of TypeRefs and dataclasses already walked.
    Returns: nothing.
    Mutates: acc, appended with each parametric TypeRef found, a nested one after its
             parent; visited, which keeps a shared node from being walked twice.
    Fails:   never; anything that is not a TypeRef, dataclass, list or tuple is a leaf.
    Errors:  never.

    It walks reflectively, descending only dataclasses, lists and tuples, so a new node
    shape is covered without an edit here.
    """
    if obj is None:
        return
    oid = id(obj)
    if oid in visited:
        return
    if isinstance(obj, TypeRef):
        visited.add(oid)
        params = getattr(obj, "params", None) or []
        if params:
            acc.append(obj)
        for p in params:
            _collect_parametric_typerefs(p, acc, visited)
        return
    if isinstance(obj, (list, tuple)):
        for x in obj:
            _collect_parametric_typerefs(x, acc, visited)
        return
    if is_dataclass(obj):
        visited.add(oid)
        for f in dc_fields(obj):
            _collect_parametric_typerefs(getattr(obj, f.name, None), acc, visited)
    # everything else (str/int/None/…) is a leaf — ignore.


def _instantiation_catalog(program, templated) -> dict:
    """Does:    catalogs every concrete instantiation of a known generic in this
             program's classes, interfaces and structs.
    When:    build_facts, filling `instantiation_catalog`.
    Expects: program: the analyzed Program. templated: {generic base name: type
             parameters}, from _templated_classes.
    Returns: {base name: frozenset of argument-signature tuples}, e.g.
             {"Array": {("Channel",), ("int32",)}}; a parametric type whose name is not in
             `templated` is left out.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A syntactic sweep: templates/collect.py's reachability walk is what monomorphization
    uses (this catalog was rejected for that job partly for a measured 3x dead-instantiation
    margin).
    """
    acc: list = []
    visited: set = set()
    for attr in ("classes", "interfaces", "structs"):
        _collect_parametric_typerefs(getattr(program, attr, None), acc, visited)
    raw: dict = {}
    for tr in acc:
        base = tr.name
        if base in templated:
            argtuple = tuple(_type_sig(p) for p in (tr.params or []))
            raw.setdefault(base, set()).add(argtuple)
    return {base: frozenset(sigs) for base, sigs in raw.items()}


# ── moves — `:=` move-outs recorded on the CFG ───────────────────────────────


def _move_out(s, owning):
    """Does:    recognizes a `:=` move-out of an owning class local.
    When:    _moves, for each statement in each CFG block.
    Expects: s: a statement. owning: the names of the body's class-typed locals and
             parameters.
    Returns: (the moved VarRef, the destination name) for `VarDecl x := y` or a plain-name
             `AssignStmt x := y` with no chain, both names in `owning`; else None.
    Mutates: nothing.
    Fails:   returns None for anything else.
    Errors:  never.

    It mirrors move_analysis's `:=` rule (move_analysis.py _walk_stmt). Membership in
    `owning` already implies the name is a class-typed local (pass 1 of _moves), so no
    separate type check is needed.
    """
    if isinstance(s, VarDecl) and getattr(s, "op", "=") == ":=" and s.name in owning:
        if isinstance(s.init, VarRef) and s.init.name in owning:
            return (s.init, s.name)
    elif (
        isinstance(s, AssignStmt)
        and getattr(s, "op", "=") == ":="
        and isinstance(s.name, str)
        and not getattr(s, "chain", None)
        and s.name in owning
    ):
        if isinstance(s.expr, VarRef) and s.expr.name in owning:
            return (s.expr, s.name)
    return None


def _body_key(cls, owner) -> str:
    """Does:    names an executable body the way a move fact keys it.
    When:    _moves, once per body.
    Expects: cls: the class declaration. owner: the METHOD / INIT / operator node, or
             the class itself for its CLEANUP.
    Returns: `INIT` for the first INIT, `INIT#1`, `INIT#2`, ... for the extra ones, else
             member_name's spelling: the METHOD's name, `CLEANUP` or `OPERATOR INTO`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if owner is getattr(cls, "init", None):
        return "INIT"
    for i, extra in enumerate(getattr(cls, "extra_inits", None) or []):
        if owner is extra:
            return f"INIT#{i + 1}"
    return member_name(cls, owner)


def _moves(program, class_names, index) -> dict:
    """Does:    records the `:=` move-outs of every executable body on its CFG.
    When:    build_facts, filling `moves`.
    Expects: program: the analyzed Program. class_names: every known class name.
             index: the program's node index.
    Returns: {(class, body key, block id, moved name): MoveFact(source_nid, into)}.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error building a CFG propagates.

    Two passes over each body's CFG blocks: first collect the owning class-local names
    (class-typed parameters and VarDecls), then record the move-outs. Because it walks
    cfg.py's blocks it covers the Until/DoWhile/Repeat loop bodies move_analysis omits.
    Every executable body: CONVERSIONS operators and CLEANUP with METHODs and INITs.
    """
    from compiler.analyze.cfg import build_cfg
    from compiler.analyze.move_analysis import _is_class_type

    out: dict = {}
    for owner, c, body in executable_bodies(index):
        mname = _body_key(c, owner)
        cfg = build_cfg(body, mname)
        owning: set = set()
        for p in owner_params(owner):
            if _is_class_type(getattr(p, "type", None), class_names):
                owning.add(p.name)
        for blk in cfg.blocks.values():
            for s in blk.stmts:
                if isinstance(s, VarDecl) and _is_class_type(s.type, class_names):
                    owning.add(s.name)
        for bid, blk in cfg.blocks.items():
            for s in blk.stmts:
                mv = _move_out(s, owning)
                if mv is not None:
                    vr, dst = mv
                    out[(c.name, mname, bid, vr.name)] = MoveFact(
                        source_nid=getattr(vr, "nid", None), into=dst
                    )
    return out


def _templated_classes(program, dep_programs) -> dict:
    # Mirror of the retired emitter: this program's parametric classes + interfaces,
    # PLUS every dep program's — cross-module parametric instantiation needs the
    # dep templates registered too (keyed by bare name, as the emitter does).
    """Does:    maps every parametric class and interface to its type parameters.
    When:    build_facts, filling `templated_classes` and feeding _instantiation_catalog.
    Expects: program: the analyzed Program. dep_programs: {namespace: dependency Program},
             or None.
    Returns: {bare name: list of type parameters}: this program's classes and interfaces,
             then every dependency's, a later entry of the same bare name replacing an
             earlier one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A mirror of the retired emitter's map. The dependencies' templates are
    included because cross-module parametric instantiation needs them registered, keyed
    by bare name as that emitter did.
    """
    out: dict = {}
    for c in getattr(program, "classes", []) or []:
        if c.type_params:
            out[c.name] = list(c.type_params)
    for i in getattr(program, "interfaces", []) or []:
        if getattr(i, "type_params", None):
            out[i.name] = list(i.type_params)
    for _ns, dp in (dep_programs or {}).items():
        for c in getattr(dp, "classes", []) or []:
            if getattr(c, "type_params", None):
                out[c.name] = list(c.type_params)
        for i in getattr(dp, "interfaces", []) or []:
            if getattr(i, "type_params", None):
                out[i.name] = list(i.type_params)
    return out


# ── dual-write producer + terminal pass ──────────────────────────────────────


def build_facts(program, dep_programs=None, index=None) -> AnalysisFacts:
    """Does:    builds the AnalysisFacts of an analyzed program.
    When:    attach; tests/test_facts.py.
    Expects: program: the analyzed Program, with the promoted attributes already
             attached by earlier passes. dep_programs: {namespace: dependency Program}, or
             None. index: the pipeline's node index, or None to build one.
    Returns: the AnalysisFacts: the 7 promoted attributes lifted by value (None, or an
             empty set, when absent), the rebuilt emitter maps, the narrowing and move
             facts, and the instantiation catalog.
    Mutates: nothing; `program` is only read.
    Fails:   never.
    Errors:  none of its own; an error from a producer propagates.
    """
    index = index_for(program, index)
    symbols = getattr(program, "symbols", None)
    class_names = {c.name for c in getattr(program, "classes", None) or []}
    if symbols is not None and getattr(symbols, "classes", None):
        class_names |= set(symbols.classes.keys())
    templated = _templated_classes(program, dep_programs)
    return AnalysisFacts(
        ref_returning_methods=getattr(program, "ref_returning_methods", None),
        ref_returning_by_class=getattr(program, "ref_returning_by_class", None),
        handle_guarantors=getattr(program, "handle_guarantors", None),
        shared_eligible_types=getattr(program, "shared_eligible_types", None),
        no_start=getattr(program, "no_start", None),
        cloneable_classes=set(getattr(symbols, "cloneable_classes", set()) or set()),
        blittable_types=set(getattr(symbols, "blittable_types", set()) or set()),
        reference_returning_positions=_reference_returning_positions(program, dep_programs),
        classes_with_op_index=_classes_with_op_index(program, dep_programs),
        variadic_opaque_methods=_variadic_opaque_methods(program, dep_programs),
        templated_classes=templated,
        narrowing_emit=_narrowing_emit(index),
        narrowing_strong=_narrowing_strong(index),
        moves=_moves(program, class_names, index),
        instantiation_catalog=_instantiation_catalog(program, templated),
    )


def attach(program, dep_programs=None, index=None) -> AnalysisFacts:
    """Does:    builds the program's AnalysisFacts and attaches them as `program.facts`.
    When:    the terminal `attach_analysis_facts` pass of the analyzer pipeline
             (pipeline_definition); tests/test_facts.py.
    Expects: program: the analyzed Program. dep_programs: {namespace: dependency Program},
             or None. index: the pipeline's node index, or None.
    Returns: the facts, for convenience.
    Mutates: program.facts.
    Fails:   never.
    Errors:  none of its own; an error from build_facts propagates.

    The dual-write pass: nothing reads `program.facts` yet, so it is
    zero-build-impact. Emit is unchanged and golden stays byte-identical.
    """
    facts = build_facts(program, dep_programs, index)
    program.facts = facts
    return facts
