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
#   …) and a parallel set of maps the EMITTER recomputes in `Emitter.__init__`.
#   `AnalysisFacts` is the typed container that will become `EvIR.facts`
#   (IR_DESIGN.md §1). Step 1 is a DUAL-WRITE: populate it alongside today's
#   attributes, prove it equal, but keep every consumer reading the old
#   attributes (the consumer switch is Step 2). So this is zero-build-impact —
#   nothing reads `program.facts` yet; `run_golden.sh` stays byte-identical.
#
# ── What it carries ──────────────────────────────────────────────────────────
#   (A) The 7 PROMOTED program-level analysis outputs (U4(b)) — lifted by value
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
#   (B) The emitter-consumed maps that §D1 flagged as MISSING — brought in here
#       so they are visible and covered, not silently recomputed in emit. Four
#       are pure AST scans and are REBUILT here independently (the equality proof
#       in `assert_emitter_matches` shows the rebuild matches `Emitter.__init__`
#       byte-for-byte over the whole corpus):
#         reference_returning_positions   (emitter.py: _reference_returning_methods_positions)
#         classes_with_op_index           (emitter.py: _classes_with_op_index)
#         variadic_opaque_methods         (emitter.py: _variadic_opaque_methods)
#         templated_classes               (emitter.py: _templated_classes)
#
#   CARVED OUT, with reason (§D1's sanctioned alternative), enforced by the
#   grep-gate in tests/test_facts.py so nothing NEW slips in invisibly:
#     • `_cloneable_closure` — it is literally `set(symbols.cloneable_classes)`,
#       i.e. a copy of the promoted `cloneable_classes` fact; the equality proof
#       checks it against `cloneable_classes`, so no separate field is needed.
#     • `_pipe_returning_methods` — built via the emitter-internal
#       `_build_pipe_info` and the FOREIGN-BIND `_foreign_bind_by_name` table,
#       neither of which exists analyzer-side. It migrates to facts in Step 2
#       when the pipe-info builder moves out of the emitter.
#
#   `attach` is the terminal dual-write pass; `assert_emitter_matches` is the
#   env-gated (EV_FACTS_ASSERT) emit-time proof that the rebuilt maps match.
# ─────────────────────────────────────────────────────────────────────────────
"""First-class AnalysisFacts container + dual-write producer (step 29)."""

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
    field_validity_diagnostics (§E1 narrowing_strong). Unlike NarrowFact it
    does NOT separate locals from self-fields (field_validity tracks them in one
    set) and it handles OR-intersection (Phase 13) the emitter's collector does
    not — so `pos`/`neg` here are SUPERSETS of NarrowFact's pos/neg unions. The
    delta strong⊋emit is the Bug #181 ledger (negatives/whenIsMethodSourced)."""

    pos: frozenset = frozenset()  # narrowed when the cond is TRUE
    neg: frozenset = frozenset()  # narrowed when the cond is FALSE (IS NOT VALID)


@dataclass(frozen=True)
class NarrowFact:
    """The Optional-narrowing a single IF/ELIF condition induces, exactly as the
    emitter's collectors compute it (emit/narrowing.py). `pos_*` is the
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
    # ── (C) materialized narrowing — narrowing_emit (step 31; narrowing_strong
    #        is step 32-adjacent). Keyed by the IF/ELIF condition node's nid →
    #        NarrowFact. Matches emit/narrowing.py's collectors (proven by the
    #        EV_FACTS_ASSERT emit-time check). Inline-spliced conds (fresh
    #        nids minted at emit) are absent here — facts are built pre-inline. ──
    narrowing_emit: dict = field(default_factory=dict)
    # narrowing_strong (step 31b) — the STRONGER analyzer narrowing from
    # field_validity_diagnostics (OR-intersection etc.). Same nid keys as
    # narrowing_emit; values are StrongNarrowFact. narrowing_strong ⊇ emit — the
    # delta is the Bug #181 ledger. No emit-time assert: it does NOT match emit
    # by design (that is the whole point of keeping the two facts separate).
    narrowing_strong: dict = field(default_factory=dict)
    # moves (step 32, §E2) — `:=` move-outs recorded on the CFG, keyed by
    # (class, body, block_id, var-name) → MoveFact. Covers the loop forms
    # move_analysis skips (Until/DoWhile/Repeat — §C1), since it walks cfg.py's
    # blocks. The carrier the IrDrop-insertion pass (Step 3) will consume.
    moves: dict = field(default_factory=dict)
    # instantiation_catalog (step 33, E18) — every concrete instantiation of a
    # generic seen anywhere in the program: {generic-base-name → frozenset of
    # concrete arg-signature tuples}, e.g. {"Array": {("Channel",), ("int32",)}}.
    # Step-3 monomorphization needs this (including cross-module `Array[Foo]`);
    # nothing produced it before. A pure catalog — never read by emit today.
    instantiation_catalog: dict = field(default_factory=dict)


# ── producers for the rebuilt maps (mirror Emitter.__init__ exactly) ─────────


def _reference_returning_positions(program, dep_programs) -> dict:
    # Mirror of emitter.py: seed kernel intrinsic, then local + dep methods.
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
    out: set = set()
    progs = [program] + [dp for dp in (dep_programs or {}).values()]
    for prog in progs:
        for c in getattr(prog, "classes", []) or []:
            if any(getattr(m, "name", None) == "__op_index__" for m in c.methods):
                out.add(c.name)
    return out


def _variadic_opaque_methods(program, dep_programs) -> dict:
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


# ── narrowing_emit (step 31) — replicas of emit/narrowing.py's collectors ────


def _narrow_pos(cond) -> tuple:
    """Truthy-branch narrowing — exact replica of
    NarrowingEmitMixin._collect_narrowed_from_cond."""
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
    """Post-exit narrowing — exact replica of
    NarrowingEmitMixin._collect_narrowed_from_negated_cond."""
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
    pl, pf = _narrow_pos(cond)
    nl, nf = _narrow_neg(cond)
    return NarrowFact(
        pos_locals=frozenset(pl),
        pos_fields=frozenset(pf),
        neg_locals=frozenset(nl),
        neg_fields=frozenset(nf),
    )


def _if_conditions(index) -> list:
    """The condition of every IF and ELSE IF in the program, in source order —
    off the node index, so an IF in a CONVERSIONS operator, in CLEANUP or in a
    lambda's body is read like one in a METHOD (Phase 7 of 11, step 16b)."""
    conds = []
    for entry in index.nodes_of_kind("IfStmt"):
        s = entry.node
        conds.append(s.if_clause.cond)
        conds.extend(ec.cond for ec in (s.elif_clauses or []))
    return conds


def _narrowing_emit(index) -> dict:
    """nid-keyed narrowing for every IF/ELIF condition in the program (this
    program only — dep narrowing belongs to the dep's own facts)."""
    out: dict = {}
    for cond in _if_conditions(index):
        nid = getattr(cond, "nid", None)
        if nid is not None:
            out[nid] = _narrow_fact_for(cond)
    return out


def _narrowing_strong(index) -> dict:
    """nid-keyed STRONG narrowing for every IF/ELIF condition. Uses
    field_validity_diagnostics' OWN collectors (an intra-analyze import — same
    layer, no duplication) so narrowing_strong can never drift from the
    diagnostic that defines 'correct' narrowing."""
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


# DEAD-CANDIDATE 2026-10-11 — Phase 7 of 11, step 16b: the narrowing facts read a class's METHODs and INITs
# only, descending through a hand-kept list of statement kinds; `_if_conditions` reads every IF
# off the node index. Kept until a clean
# full-suite run.
# def _child_bodies(s) -> list:
#     """Every nested statement-list of a compound statement (mirrors the CFG
#     walker's descent), so _walk_ifs can reach IFs at any depth."""
#     out = []
#     if isinstance(s, IfStmt):
#         out.append(s.if_clause.body)
#         out.extend(ec.body for ec in (s.elif_clauses or []))
#         if s.else_body is not None:
#             out.append(s.else_body)
#     elif isinstance(s, (WhileStmt, ForStmt, ForInStmt, ForEachStmt, LoopIterStmt,
#                         CStyleForStmt, UntilStmt, DoWhileStmt, RepeatStmt,
#                         SynchronizedStmt, ConcurrentStmt, ParallelStmt,
#                         UnsafeStmt, BlockStmt)):
#         out.append(getattr(s, "body", None) or [])
#     elif isinstance(s, MatchStmt):
#         out.extend(wc.body for wc in (s.when_clauses or []))
#         if getattr(s, "none_body", None):
#             out.append(s.none_body or [])
#     elif isinstance(s, ValueMatchStmt):
#         out.extend(wc.body for wc in (s.when_clauses or []))
#         if getattr(s, "default_body", None):
#             out.append(s.default_body or [])
#     elif isinstance(s, TryStmt):
#         out.append(s.body)
#         out.extend(cc.body for cc in (getattr(s, "catch_clauses", None) or []))
#         if getattr(s, "finally_body", None):
#             out.append(s.finally_body or [])
#     elif isinstance(s, WhenImplementsStmt):
#         out.append(s.if_body or [])
#         out.append(s.else_body or [])
#     return out
#
#
# def _walk_ifs(stmts):
#     """Yield every IfStmt anywhere in `stmts`, descending into nested bodies."""
#     for s in (stmts or []):
#         if isinstance(s, IfStmt):
#             yield s
#         for body in _child_bodies(s):
#             yield from _walk_ifs(body)
#
#
# def _narrowing_emit(program) -> dict:
#     """nid-keyed narrowing for every IF/ELIF condition in every method/INIT body
#     (this program only — dep narrowing belongs to the dep's own facts)."""
#     out: dict = {}
#     for c in getattr(program, "classes", None) or []:
#         bodies = []
#         if getattr(c, "init", None) is not None:
#             bodies.append(c.init.body)
#         for ii in (getattr(c, "extra_inits", None) or []):
#             bodies.append(ii.body)
#         for m in c.methods:
#             bodies.append(m.body)
#         for body in bodies:
#             for s in _walk_ifs(body):
#                 for cond in [s.if_clause.cond] + [ec.cond for ec in (s.elif_clauses or [])]:
#                     nid = getattr(cond, "nid", None)
#                     if nid is not None:
#                         out[nid] = _narrow_fact_for(cond)
#     return out
#
#
# def _narrowing_strong(program) -> dict:
#     """nid-keyed STRONG narrowing for every IF/ELIF condition. Uses
#     field_validity_diagnostics' OWN collectors (an intra-analyze import — same
#     layer, no duplication) so narrowing_strong can never drift from the
#     diagnostic that defines 'correct' narrowing."""
#     # Local import to avoid any import-order fragility at module load.
#     from compiler.analyze.field_validity_diagnostics import (
#         _collect_narrowed, _collect_negated_narrowed,
#     )
#     out: dict = {}
#     for c in getattr(program, "classes", None) or []:
#         bodies = []
#         if getattr(c, "init", None) is not None:
#             bodies.append(c.init.body)
#         for ii in (getattr(c, "extra_inits", None) or []):
#             bodies.append(ii.body)
#         for m in c.methods:
#             bodies.append(m.body)
#         for body in bodies:
#             for s in _walk_ifs(body):
#                 for cond in [s.if_clause.cond] + [ec.cond for ec in (s.elif_clauses or [])]:
#                     nid = getattr(cond, "nid", None)
#                     if nid is not None:
#                         out[nid] = StrongNarrowFact(
#                             pos=frozenset(_collect_narrowed(cond)),
#                             neg=frozenset(_collect_negated_narrowed(cond)))
#     return out


# ── instantiation_catalog (step 33, E18) — concrete generic instantiations ───


def _type_sig(tr) -> str:
    """A canonical signature for a (possibly nested-parametric) TypeRef:
    `Array[Channel]`, `Dictionary[String,Array[int32]]`, or a bare name."""
    name = getattr(tr, "name", None) or "?"
    params = getattr(tr, "params", None) or []
    if not params:
        return name
    return name + "[" + ",".join(_type_sig(p) for p in params) + "]"


def _collect_parametric_typerefs(obj, acc, visited):
    """Reflectively walk any AST object, collecting every parametric TypeRef
    (a TypeRef with non-empty `params`) reachable from it. Cycle-safe via an
    id() visited-set; only descends dataclasses, lists and tuples."""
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
    """Catalog every concrete instantiation of a known generic (a base name in
    `templated`) seen anywhere in this program's classes / interfaces / structs.
    Returns {base → frozenset of tuple(arg-signatures)}."""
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


# ── moves (step 32) — `:=` move-outs recorded on the CFG, per §E2 ────────────


def _move_out(s, owning):
    """If `s` is a `:=` move-out of an owning class local, return
    (moved_VarRef, dest_name); else None. Mirrors move_analysis's `:=` rule
    (move_analysis.py _walk_stmt). Membership in `owning` already implies the
    name is a class-typed local (pass 1), so no separate type check is needed."""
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
    """How a move fact names its body: a METHOD by its name, the first INIT as
    `INIT`, the extra ones `INIT#1`, `INIT#2`, …, and a CONVERSIONS operator or
    CLEANUP as the diagnostics name it (`OPERATOR INTO`, `CLEANUP`)."""
    if owner is getattr(cls, "init", None):
        return "INIT"
    for i, extra in enumerate(getattr(cls, "extra_inits", None) or []):
        if owner is extra:
            return f"INIT#{i + 1}"
    return member_name(cls, owner)


def _moves(program, class_names, index) -> dict:
    """Record `:=` move-outs on each executable body's CFG, keyed by
    (class, body, block_id, var-name) → MoveFact. Two passes over the CFG
    blocks: collect the owning class-local names, then record move-outs. Because
    it walks cfg.py's blocks it covers the Until/DoWhile/Repeat loop bodies
    move_analysis omits (§C1). Every executable body — CONVERSIONS operators and
    CLEANUP with METHODs and INITs (Phase 7 of 11, step 16b)."""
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


# DEAD-CANDIDATE 2026-10-11 — Phase 7 of 11, step 16b: the move facts read a class's METHODs and INITs only;
# `_moves` above takes every body from `executable_bodies`. Kept until a clean
# full-suite run.
# def _moves(program, class_names) -> dict:
#     """Record `:=` move-outs on each method/INIT body's CFG, keyed by
#     (class, method, block_id, var-name) → MoveFact. Two passes over the CFG
#     blocks: collect the owning class-local names, then record move-outs. Because
#     it walks cfg.py's blocks it covers the Until/DoWhile/Repeat loop bodies
#     move_analysis omits (§C1)."""
#     from compiler.analyze.cfg import build_cfg
#     from compiler.analyze.move_analysis import _is_class_type
#     out: dict = {}
#     for c in getattr(program, "classes", None) or []:
#         contexts = []
#         if getattr(c, "init", None) is not None:
#             contexts.append(("INIT", c.init.body, c.init.params))
#         for i, ii in enumerate(getattr(c, "extra_inits", None) or []):
#             contexts.append((f"INIT#{i + 1}", ii.body, ii.params))
#         for m in c.methods:
#             contexts.append((m.name, m.body, m.params))
#         for mname, body, params in contexts:
#             cfg = build_cfg(body, mname)
#             owning: set = set()
#             for p in (params or []):
#                 if _is_class_type(getattr(p, "type", None), class_names):
#                     owning.add(p.name)
#             for blk in cfg.blocks.values():
#                 for s in blk.stmts:
#                     if isinstance(s, VarDecl) and _is_class_type(s.type, class_names):
#                         owning.add(s.name)
#             for bid, blk in cfg.blocks.items():
#                 for s in blk.stmts:
#                     mv = _move_out(s, owning)
#                     if mv is not None:
#                         vr, dst = mv
#                         out[(c.name, mname, bid, vr.name)] = MoveFact(
#                             source_nid=getattr(vr, "nid", None), into=dst)
#     return out


def _templated_classes(program, dep_programs) -> dict:
    # Mirror of emitter.py: this program's parametric classes + interfaces,
    # PLUS every dep program's — cross-module parametric instantiation needs the
    # dep templates registered too (keyed by bare name, as the emitter does).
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
    """Populate an AnalysisFacts from the analyzed program. Pure — reads the AST
    and the already-attached promoted attributes; never mutates `program`.
    `index` is the pipeline's node index; called on its own, it builds one."""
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
    """Terminal dual-write pass: attach `program.facts`. Nothing reads it yet
    (Step 1), so this is zero-build-impact — emit is unchanged, golden stays
    byte-identical. Returns the facts for convenience."""
    facts = build_facts(program, dep_programs, index)
    program.facts = facts
    return facts


# DEAD-CANDIDATE 2026-10-19 — no caller since the first-gen emitter was deleted
# (5160c5af0, 2026-07-24): both proofs compared AnalysisFacts against that emitter's
# own maps (Emitter.__init__, emit/narrowing.py), and cxx_emit has neither. Their
# harness, run_facts_assert.sh, was retired 2026-10-19. Remove after a clean
# full-suite run.
# # ── env-gated equality proof (emit-time) ─────────────────────────────────────
#
# def assert_emitter_matches(program, emitter) -> None:
#     """Prove the rebuilt maps + the cloneable_closure carve-out match what the
#     emitter recomputed. Called gated on EV_FACTS_ASSERT at the end of
#     Emitter.__init__; raises AssertionError on any divergence. The promoted
#     program-level facts are lifted by value, so they are equal by construction;
#     the meaningful check is that the independently-rebuilt maps agree with emit."""
#     facts = getattr(program, "facts", None)
#     if facts is None:
#         return  # facts not attached (e.g. single-file mode) — nothing to prove
#     problems = []
#
#     def _cmp(label, got, want):
#         if got != want:
#             problems.append(f"{label}: facts={got!r} != emitter={want!r}")
#
#     _cmp("reference_returning_positions",
#          facts.reference_returning_positions,
#          emitter._reference_returning_methods_positions)
#     _cmp("classes_with_op_index",
#          facts.classes_with_op_index, emitter._classes_with_op_index)
#     _cmp("variadic_opaque_methods",
#          facts.variadic_opaque_methods, emitter._variadic_opaque_methods)
#     _cmp("templated_classes",
#          facts.templated_classes, emitter._templated_classes)
#     # The carve-out claim: `_cloneable_closure` is exactly the promoted fact.
#     _cmp("cloneable_closure==cloneable_classes",
#          set(facts.cloneable_classes), set(emitter._cloneable_closure))
#
#     if problems:
#         raise AssertionError(
#             "AnalysisFacts <-> emitter mismatch:\n  " + "\n  ".join(problems))
#
#
# def assert_if_narrowing(program, cond, pos, neg) -> None:
#     """Emit-time proof for narrowing_emit (step 31): the emitter passes the
#     (locals, fields) results of its OWN collectors for `cond`; assert they match
#     facts.narrowing_emit[cond.nid]. A cond whose nid is absent is an
#     inline-spliced / synthetic node (facts are built pre-inline) — skip it.
#     Called gated on EV_FACTS_ASSERT from emit/narrowing.py; raises on a
#     mismatch. Pure — no dependency on the emitter (analyze must not import emit)."""
#     facts = getattr(program, "facts", None)
#     if facts is None:
#         return
#     nid = getattr(cond, "nid", None)
#     nf = facts.narrowing_emit.get(nid) if nid is not None else None
#     if nf is None:
#         return  # spliced / synthetic cond — not covered by pre-inline facts
#     pos_locals, pos_fields = pos
#     neg_locals, neg_fields = neg
#     if (frozenset(pos_locals) != nf.pos_locals
#             or frozenset(pos_fields) != nf.pos_fields
#             or frozenset(neg_locals) != nf.neg_locals
#             or frozenset(neg_fields) != nf.neg_fields):
#         raise AssertionError(
#             f"narrowing_emit mismatch at cond nid={nid}: emitter "
#             f"pos={(set(pos_locals), set(pos_fields))} "
#             f"neg={(set(neg_locals), set(neg_fields))} != facts {nf}")
