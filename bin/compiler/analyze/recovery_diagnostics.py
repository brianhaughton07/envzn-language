# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/recovery_diagnostics.py — concrete-type recovery (slice B of
# the "identity" model). The V1 realization of the
# constitution's "no casting, ever" (I.J.ii) + "recover a concrete type from a
# polymorphic value" step (I.J.ii(d)): a downcast from an interface/superclass
# handle to a concrete binding is legal ONLY when flow PROVENANCE proves the
# concrete type; otherwise it is a compile error (provably-wrong → E2126, or
# not-statically-known → E2127, which directs the developer to `WHEN … IS`).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# SCOPE — the STRAIGHT-LINE structural fast-path (analyze phase):
#   • provenance is seeded at `Interface a := CREATE Concrete()` (the concrete
#     type is the CreateExpr.class_name; I.J requires it for an interface-typed
#     binding), and propagated across a straight-line move-recovery;
#   • it is dropped (→ unknown) at a reassignment of the name and at ANY control-
#     flow boundary (join). At a recovery site this pass fires ONLY E2126 — a
#     LOCALLY-provable-wrong recovery (provenance known here, and not a subtype).
#   • The UNKNOWN residue (joins, reassignments, opaque sources) is NOT decided
#     here — it is escalated to the flow-sensitive verify/recovery_flow.py pass,
#     which re-derives provenance over the IR CFG with proper branch joins and
#     fires E2127 (or a flow-proven E2126). Escalate-the-residue layering,
#     exactly like verify/escape_flow over analyze's structural passes: this pass
#     keeps only what it can prove locally; nothing here revokes a verify accept,
#     so a branch-join that both arms agree on now COMPILES. Reference recovery
#     (`REFERENCE C r =@ a`) uses the same provenance, decided in
#     verify/recovery_flow.py, lowered as a static_cast on a borrow.
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import dataclasses as _dc
from compiler.common import template_names

from compiler.common import ces
from compiler.common.ast_nodes import (
    VarDecl,
    VarRef,
    CreateExpr,
    AssignStmt,
    SelfAssignStmt,
    ReturnStmt,
    WhenImplementsStmt,
    _NodeMeta,
)
from compiler.analyze.type_hierarchy import build_type_hierarchy
from compiler.analyze.control_flow_scope import (
    body_owner,
    executable_bodies,
    index_for,
    owner_class,
)
from compiler.common.supertype_edges import parent_name, parent_key


def _bare(name: str) -> str:
    """Does:    strips a type name's generic tail (` OF …`, `<…>`, `[…]`) and surrounding space.
    When:    diagnose_recovery and its helpers, keying declared types and provenance.
    Expects: name: a type name as written.
    Returns: the bare head; a template instance's generated name unchanged, since an instance keeps
             its whole name (see declaration_key).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if template_names.is_instance_name(name):
        return name  # an instance keeps its whole name — see declaration_key
    return name.split(" OF ", 1)[0].split("<", 1)[0].split("[", 1)[0].strip()


def _is_stmt(x) -> bool:
    """Does:    tests whether a value is a statement node.
    When:    _child_blocks, deciding whether a list is a statement list.
    Expects: x: anything.
    Returns: True for a `_NodeMeta` node whose class name ends in `Stmt`, or a VarDecl; False
             otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not isinstance(x, _NodeMeta):
        return False
    n = type(x).__name__
    return n.endswith("Stmt") or n == "VarDecl"


def _child_blocks(s):
    """Does:    yields every statement list reachable one level down from a statement (loop bodies,
             an ELSE body, …); clause bodies would come through _clause_blocks, which yields
             nothing.
    When:    diagnose_recovery._walk, for a statement it does not handle itself.
    Expects: s: a statement.
    Returns: a generator of the statement lists among its fields; nothing for a value that is not a
             dataclass.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Generic: over-inclusion is harmless because only VarDecl / AssignStmt are acted on, and the
    provenance copy handed to a non-statement list is discarded.
    """
    if not _dc.is_dataclass(s):
        return
    for f in _dc.fields(s):
        v = getattr(s, f.name, None)
        if isinstance(v, list):
            if v and _is_stmt(v[0]):
                yield v
            else:
                for el in v:
                    yield from _clause_blocks(el)
        else:
            yield from _clause_blocks(v)


def _has_clause_body(s) -> bool:
    """Does:    tests whether a statement carries a clause with a body of its own (an IF's THEN or
             ELIF clause, a MATCH's WHEN arm, a RECOVER clause).
    When:    diagnose_recovery._walk, deciding whether a statement is a control-flow join.
    Expects: s: a statement.
    Returns: True when a field holds, or lists, a node whose `body` is a statement list; False
             otherwise, and for a value that is not a dataclass.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Only the presence of the clause is read; its body is not walked (_clause_blocks stays
    dormant), so the pass's reach is unchanged.
    """
    if not _dc.is_dataclass(s):
        return False
    for f in _dc.fields(s):
        v = getattr(s, f.name, None)
        for el in v if isinstance(v, list) else (v,):
            if _dc.is_dataclass(el) and isinstance(getattr(el, "body", None), list):
                return True
    return False


def _clause_blocks(el):
    """Does:    nothing: it would surface a clause object's body (IfClause / WhenValueClause /
             RecoverClause), and is dormant by decision.
    When:    _child_blocks, at its two `yield from` sites.
    Expects: el: a field value of a statement: a clause, a node, or anything else.
    Returns: an empty generator.
    Mutates: nothing.
    Fails:   always yields nothing.
    Errors:  never.

    ⚠️ THIS FUNCTION HAS NEVER DONE THAT. The guard it once had
    tested `isinstance(el, _NodeMeta)`, and `_NodeMeta` was a base class that
    STATEMENTS inherit and CLAUSES did not —

        IfStmt   instance-passes = True
        IfClause instance-passes = False   (same for WhenValueClause, RecoverClause)

    — so it returned on the first line for every clause type it names. The
    `then_body` / `stmts` probes that once sat in the loop were
    irrelevant for the same reason: control never reached them.

    CONSEQUENCE, and it is not symmetric. `_child_blocks` yields `else_body`
    directly (a bare statement list), but reaches `if_clause.body`,
    `elif_clauses[].body` and `when_clauses[].body` only through here — so this
    pass analyzes the **ELSE branch and not the THEN branch**. Measured on
    `IF/ELSE IF/ELSE`: 1 of 3 bodies yielded. Across a real corpus: 58 blocks
    missed (IF-then x32, MATCH arms x22, ELIF x4).

    NO FALSE NEGATIVE TODAY, verified by probe: a provably-wrong downcast still
    fires E2126 inside an `IF ... THEN { }`. The module header explains why —
    this pass is the straight-line structural fast-path, provenance is dropped
    at every control-flow join by design, and the residue escalates to the
    flow-sensitive `verify/recovery_flow.py`, which is what catches the nested
    case. So the helper is vestigial rather than harmful.

    KEPT, NOT DELETED, pending a scope decision: walking ELSE-but-not-THEN is
    incoherent whichever way it is resolved, and the fix is NOT simply to make
    the guard work. Consuming outer provenance inside a branch is sound (entry
    crosses no join); RECORDING a seed inside a branch and using it after the
    branch is not. Adding reach without that containment would convert a
    harmless false negative into a FALSE POSITIVE on E2126 — a hard error that
    would reject valid programs, which is strictly worse. Settle that scope
    question before touching this.

    DORMANT BY DECISION — and dormant EXPLICITLY. It used to be
    dormant only as a side effect of the `isinstance(el, _NodeMeta)` guard,
    which clauses failed to satisfy because they did not inherit `_NodeMeta`.
    That stopped holding when span support gave `IfClause` / `WhenClause` / `WhenValueClause` /
    `RecoverClause` a `_NodeMeta` base so they could carry spans. Span work has no
    reason to know it is changing analyzer REACH, but that is what it did: the
    guard stopped blocking and this pass silently began walking ~58 blocks
    (IF-then x32, MATCH arms x22, ELIF x4) it had been deliberately kept out of —
    the precise widening the paragraph above says must not happen without the
    containment work first. `tests/test_stmt_walk_reach.py::test_pinned_gaps_
    still_exist` caught it, which is the job it was written for.

    Returning unconditionally restores the REVIEWED behaviour and makes it
    intent rather than an accident of a base class, so an unrelated hierarchy
    change cannot re-open it a third time. Deleting this function is NOT the
    same edit: `_child_blocks` calls it in two places, and a live call site to a
    no-op documents the decision where the next reader will look for it.
    """
    return
    yield  # unreachable — keeps this a generator for the two `yield from` sites


def _seen_as(sub: str, sup: str, h, tables) -> bool:
    """Does:    tests whether a `sub`-typed value may be held as `sup`: `sup` is `sub` itself or one
             of its lenses (an ancestor class, an interface it implements, a parent interface). The
             widening direction.
    When:    _unrelated_lenses, both ways round; diagnose_recovery._on_return, detecting a narrowing
             RETURN.
    Expects: sub, sup: bare type names. h: the type hierarchy. tables: the symbol tables.
    Returns: True in those cases; False otherwise, including for a primitive or a STRUCT.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if sub == sup:
        return True
    if tables.is_class(sub):
        if tables.is_class(sup):
            return h.class_is_or_extends(sub, sup)
        if tables.is_interface(sup):
            return h.class_implements_interface(sub, sup)
    if tables.is_interface(sub) and tables.is_interface(sup):
        return h.interface_is_or_extends(sub, sup)
    return False


def _unrelated_lenses(target: str, source: str, h, tables) -> bool:
    """Does:    tests whether two types are lenses on no common EXTENDS line:
             `Equatable e := c` with `c` a `Cloneable`, `I3 i
             := a` with `a` an `A` that does not implement `I3`, or `Aircraft a := s` with `s` a
             `Ship` where Ship and Aircraft are siblings under one parent (I.K.iii (d)). The move is
             legal only through the concrete type.
    When:    diagnose_recovery's _on_return, _on_self_assign and _on_vardecl, before E2176.
    Expects: target: the binding's bare type name. source: the value's. h: the type hierarchy.
             tables: the symbol tables.
    Returns: True when both are classes or interfaces of this module and neither may be held as the
             other.
    Mutates: nothing.
    Fails:   returns False when either type is not this module's own (the walk keeps BARE names, so
             a dependency's type cannot be related here, and a false E2176 would reject a legal
             widening), or is neither a class nor an interface.
    Errors:  never.

    Two CLASSES are covered too: no class check refused a move between sibling classes, so
    `Aircraft bad := ship` reached clang.
    """
    # Judge only what this walk can see for certain: it keeps BARE names, so a type
    # from a dependency (an ALIAS, a `dep::T`) cannot be related to ours here. Both
    # types must be this module's own; anything wider is never reported (a false
    # E2176 would reject a legal widening).
    own = tables.current_module
    if not own or tables.declared_in.get(target) != own or tables.declared_in.get(source) != own:
        return False
    if not (
        (tables.is_class(target) or tables.is_interface(target))
        and (tables.is_class(source) or tables.is_interface(source))
    ):
        return False
    return not _seen_as(source, target, h, tables) and not _seen_as(target, source, h, tables)


def _is_recovery(concrete: str, source_static: str, h, tables) -> bool:
    """Does:    tests whether assigning a `source_static`-typed value into a `concrete`-typed
             binding is a DOWNCAST recovery: `concrete` is a proper subtype of `source_static`
             (implements the interface, or extends the class).
    When:    diagnose_recovery._on_vardecl.
    Expects: concrete: a class name; the caller has already established it differs from
             source_static. source_static: the value's declared type name. h: the type hierarchy.
             tables: the symbol tables.
    Returns: True for a recovery; False when `source_static` is neither a class nor an interface.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if tables.is_interface(source_static):
        return h.class_implements_interface(concrete, source_static)
    if tables.is_class(source_static):
        return h.class_is_or_extends(concrete, source_static)
    return False


def diagnose_recovery(program, ctx=None, src: str = "", index=None) -> None:
    """Does:    rejects an unproven or wrong concrete-type move on the straight-line path of each
             executable body: a downcast whose proven concrete type contradicts it (E2126), a RETURN
             that narrows (E2175), and a move between unrelated lenses (E2176); then proves
             RECOVERY_NOT_PROVABLY_WRONG where it holds.
    When:    the analyzer pipeline's recovery pass (pipeline_definition);
             tests/test_recovery_provenance.py.
    Expects: program: the analyzed Program, with its symbol tables. ctx: the pipeline context;
             unused. src: the fallback source file. index: the shared node index, or None to build
             one.
    Returns: nothing.
    Mutates: records RECOVERY_NOT_PROVABLY_WRONG on VarDecls it can clear, over every declaration
             and not only those the walk reaches.
    Fails:   does nothing without symbol tables, and on code with no recovery site (golden-neutral).
             A downcast with unknown provenance (a control-flow join, a reassignment, an opaque
             source) is left to the flow-sensitive verify/recovery_flow.py pass, which fires E2127
             or E2126 on the residue.
    Errors:  E2126, E2175, E2176, each fatal, so the build fails. With no CES engine, a ValueError
             naming the code.

    Straight-line, move-only. The walk reaches no THEN branch, ELSE IF or MATCH arm, by a reviewed
    decision (see _clause_blocks).
    """
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    h = tables.hierarchy or build_type_hierarchy(tables)

    _field_types: dict = {}

    _returns: dict = {"type": ""}  # the current body's declared RETURNS class

    def _walk(stmts, decl_type: dict, prov: dict, sf: str) -> None:
        """Does:    walks a statement list in order, tracking each local's declared type and proven
                 concrete type (provenance).
        When:    diagnose_recovery, per executable body; recursively on itself for nested blocks.
        Expects: stmts: a statement list. decl_type: local name -> bare declared type. prov: local
                 name -> proven concrete type, a `(name, module)` key, or None for unknown. sf: the
                 source file.
        Returns: nothing.
        Mutates: decl_type and prov. A reassignment drops the local's provenance; after any
                 statement with nested blocks, or a WHEN IMPLEMENTS, all provenance is dropped (a
                 control-flow join). Each nested block, and each WHEN IMPLEMENTS arm (the THEN arm
                 with the subject narrowed), walks copies.
        Fails:   never.
        Errors:  none of its own; E2126, E2175 and E2176 from the handlers propagate.
        """
        for s in stmts:
            if isinstance(s, VarDecl):
                _on_vardecl(s, decl_type, prov, sf)
            elif isinstance(s, ReturnStmt):
                _on_return(s, decl_type, sf)
            elif (
                isinstance(s, WhenImplementsStmt)
                and not s.negated
                and s.type_param_name in decl_type
            ):
                # The true arm has PROVED the subject is the tested type: inside it
                # the subject is seen through that type (I.K.iii(d)), so a move from
                # it is judged from there — `WHEN c IMPLEMENTS Named { Named n := c }`
                # is not an unrelated-lens move.
                narrowed = dict(decl_type)
                narrowed[s.type_param_name] = _bare(s.interface_name)
                _walk(s.if_body or [], narrowed, dict(prov), sf)
                _walk(s.else_body or [], dict(decl_type), dict(prov), sf)
                prov.clear()
            elif isinstance(s, AssignStmt) and not getattr(s, "chain", None):
                prov.pop(s.name, None)  # reassignment → unknown
            elif isinstance(s, SelfAssignStmt) and not getattr(s, "chain", None):
                _on_self_assign(s, decl_type, sf)
            else:
                blocks = list(_child_blocks(s))
                for blk in blocks:
                    _walk(blk, dict(decl_type), dict(prov), sf)
                # A control-flow join drops provenance, the clause bodies (THEN, ELIF,
                # MATCH arms) included though this pass does not walk them: a local
                # reassigned in one leaves its proven type unknown after the join.
                if blocks or _has_clause_body(s):
                    prov.clear()

    def _on_return(rs, decl_type: dict, sf: str) -> None:
        """Does:    checks a RETURN of a local: a RETURN may widen its value, never
                 narrow it — a narrowing is written at `:=` / `=@`, where the PANIC it can raise is
                 visible.
        When:    diagnose_recovery._walk, for each ReturnStmt.
        Expects: rs: the ReturnStmt. decl_type: local name -> bare declared type. sf: the source
                 file.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing when the body has no single declared RETURNS class, the value is not a
                 plain local, or its type is unknown or the same.
        Errors:  E2176 for a return between unrelated lenses (Q23); E2175 when the return type is a
                 descendant of the value's type. Each is fatal, so the build fails.
        """
        rtype = _returns["type"]
        val = getattr(rs, "expr", None)
        if not rtype or not isinstance(val, VarRef):
            return
        src_static = decl_type.get(val.name)
        if not src_static or src_static == rtype:
            return
        if _unrelated_lenses(rtype, src_static, h, tables):
            _fire(
                2176,
                rs,
                sf,
                f"RETURN moves `{val.name}` (`{src_static}`) to `{rtype}`, an unrelated lens",
            )
        if _seen_as(rtype, src_static, h, tables):  # the return type is a descendant
            _fire(
                2175,
                rs,
                sf,
                f"RETURN narrows `{val.name}` from `{src_static}` to `{rtype}`; "
                f"narrow it at `:=` first",
            )

    def _on_self_assign(sa, decl_type: dict, sf: str) -> None:
        """Does:    checks `.field := value` between unrelated lenses, in ASSIGNMENT position.
        When:    diagnose_recovery._walk, for each SelfAssignStmt with no chain.
        Expects: sa: the SelfAssignStmt. decl_type: local name -> bare declared type. sf: the source
                 file.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing when the field's type is unknown, the value is not a plain local, or
                 its type is unknown or the same. A downcast store (a field that is a strict
                 descendant of the value's type) is no longer refused here: checked narrowing makes
                 it legal and checked at run time, so E2127 does
                 not fire.
        Errors:  E2176 for unrelated lenses, fatal, so the build fails.

        This pass walked local VarDecls only, so the assignment position had no
        recovery check at all. `INIT(Array[DataValue] items)` storing into
        an `OrderedArray[DataValue]` field passed the analyzer and emitted
        `this->arrayValue = std::move(items)` — "no viable overloaded '='" from
        clang, which is where the developer met it.
        """
        ftype = _field_types.get(getattr(sa, "field", None) or "")
        rhs = getattr(sa, "expr", None)
        if not ftype or not isinstance(rhs, VarRef):
            return
        src_static = decl_type.get(rhs.name)
        if not src_static or src_static == ftype:
            return
        if _unrelated_lenses(ftype, src_static, h, tables):
            _fire(
                2176,
                sa,
                sf,
                f"`.{sa.field}` is `{ftype}`; `{rhs.name}` is `{src_static}`, "
                f"an unrelated lens — recover the concrete type first",
            )

    def _not_provably_wrong(vd) -> None:
        """Does:    records RECOVERY_NOT_PROVABLY_WRONG on a VarDecl (the positive
                 branch).
        When:    diagnose_recovery._on_vardecl and the final sweep over every VarDecl.
        Expects: vd: the VarDecl.
        Returns: nothing.
        Mutates: the program's proofs.
        Fails:   does nothing when the program has no verdict ledger or the claim is not outstanding
                 there.
        Errors:  never.
        """
        from compiler.analyze.acceptance.obligations import RECOVERY_NOT_PROVABLY_WRONG
        from compiler.analyze.acceptance.proof import vouch

        ledger = getattr(program, "verdict_ledger", None)
        if (
            ledger is None
            or not ledger.has_entry(vd)
            or RECOVERY_NOT_PROVABLY_WRONG.name not in ledger.entry_of(vd).outstanding
        ):
            return
        vouch(program, vd, RECOVERY_NOT_PROVABLY_WRONG, "recovery")

    def _on_vardecl(vd, decl_type: dict, prov: dict, sf: str) -> None:
        """Does:    handles one local declaration: seeds or carries provenance, checks a recovery
                 against it, and refuses a move between unrelated lenses.
        When:    diagnose_recovery._walk, for each VarDecl.
        Expects: vd: the VarDecl. decl_type: local name -> bare declared type. prov: local name ->
                 proven concrete type. sf: the source file.
        Returns: nothing.
        Mutates: decl_type: records the local's type. prov: a CREATE seeds the CREATE'd concrete
                 type, whatever the binding's kind; a legal recovery, a copy or an upcast carries
                 the source's provenance; an opaque init into a class records unknown.
        Fails:   a recovery whose source provenance is unknown is not judged here (left to
                 verify/recovery_flow.py).
        Errors:  E2176 for unrelated lenses; E2126 for a recovery whose source's proven concrete
                 type is not the target class. Each is fatal, so the build fails.
        """
        cname = _bare(getattr(vd.type, "name", "") or "")
        init = vd.init
        is_cls = bool(cname) and tables.is_class(cname)
        if not is_cls or vd.type.is_array or vd.type.fixed_dims:
            # Recovery narrows to a concrete CLASS. A primitive, STRUCT, enum, lens,
            # type parameter or array local has no concrete type to recover to.
            _not_provably_wrong(vd)
        if type(init).__name__ in ("EmptyLit", "NoneLit"):
            # EMPTY carries no object, so there is nothing to recover.
            _not_provably_wrong(vd)
        if isinstance(init, CreateExpr) and getattr(init, "class_name", None):
            # A CREATE binds the type it builds: no recovery.
            if is_cls:
                _not_provably_wrong(vd)
            # Seed provenance from the CREATE'd concrete type REGARDLESS of the
            # binding's kind — `Dog d := CREATE Retriever()` binds an interface
            # yet `d`'s concrete type (Retriever) is exactly what recovery needs.
            # The concrete type by its `(name, module)` key when the CREATE is
            # qualified, else its bare name.
            prov[vd.name] = (
                (_bare(init.class_name), init.class_namespace)
                if init.class_namespace
                else _bare(init.class_name)
            )
            decl_type[vd.name] = cname
            return
        if (
            isinstance(init, VarRef)
            and cname
            and decl_type.get(init.name)
            and _unrelated_lenses(cname, decl_type[init.name], h, tables)
        ):
            _fire(
                2176,
                vd,
                sf,
                f"`{vd.name}` is `{cname}`; `{init.name}` is "
                f"`{decl_type[init.name]}`, an unrelated lens — recover "
                f"the concrete type first, then widen",
            )
        if isinstance(init, VarRef) and is_cls:
            src_name = init.name
            s_static = decl_type.get(src_name)
            if s_static and s_static != cname and _is_recovery(cname, s_static, h, tables):
                p = prov.get(src_name)
                if p is not None and h.class_is_or_extends(p, cname):
                    prov[vd.name] = p  # legal recovery — carry provenance
                    _not_provably_wrong(vd)
                elif p is not None:
                    _fire(
                        2126,
                        vd,
                        sf,
                        f"`{vd.name}` recovers `{src_name}` to `{cname}`, but its "
                        f"proven concrete type `{h.display_name(p)}` is not a `{cname}`",
                    )
                # else: provenance is UNKNOWN here (a control-flow join, a
                # reassignment, or an opaque source). The straight-line walk
                # CANNOT decide it soundly — it is deferred to the flow-sensitive
                # verify/recovery_flow.py pass, which re-derives
                # provenance over the IR CFG with proper branch joins and fires
                # E2127 (or E2126 on a flow-proven-wrong join) on the residue.
                # Escalate-the-residue layering (mirrors verify/escape_flow):
                # this pass keeps only the decisions it can make locally.
            elif src_name in prov:
                prov[vd.name] = prov[src_name]  # normal / upcast — carry provenance
            if not (s_static and s_static != cname and _is_recovery(cname, s_static, h, tables)):
                _not_provably_wrong(vd)  # no recovery: a copy or an upcast
            decl_type[vd.name] = cname
            return
        if is_cls:
            prov[vd.name] = None  # opaque init → unknown
        decl_type[vd.name] = cname

    # The bodies come from the node index — every executable body (METHODs,
    # INITs, CONVERSIONS operators, CLEANUP), not a class's METHODs and INITs only. The in-body walk
    # above is a straight-line provenance DATAFLOW — ordered, with a join at
    # every control-flow statement — so it stays a sequential walk over each body.
    index = index_for(program, index, src)
    current_class = None
    for owner, cls, body in executable_bodies(index):
        sf = getattr(cls, "source_file", "") or src
        if cls is not current_class:
            current_class = cls
            _field_types.clear()
            for _f in getattr(cls, "fields", None) or []:
                _ft = _bare(getattr(getattr(_f, "type", None), "name", "") or "")
                if _ft:
                    _field_types[_f.name] = _ft
        if not body:
            continue
        decl_type: dict = {}
        params = list(getattr(owner, "params", None) or [])
        from_param = getattr(owner, "from_param", None)
        if from_param is not None:
            params.append(from_param)  # a CONVERSIONS operator's source
        for p in params:
            pt = _bare(getattr(getattr(p, "type", None), "name", "") or "")
            if pt:
                decl_type[p.name] = pt  # params: known static type, unknown provenance
        _rt = getattr(owner, "return_type", None)
        _returns["type"] = (
            _bare(getattr(_rt, "name", "") or "")
            if _rt is not None and not getattr(owner, "extra_returns", None)
            else ""
        )
        _walk(body, decl_type, {}, sf)
    # The structural positive branch, over EVERY declaration and not only those the
    # straight-line walk reaches (it walks no THEN branch, ELSE IF or MATCH arm, by
    # a reviewed decision): no value, or a target that is not a class, is
    # no concrete-type recovery, so there is nothing a flow could prove wrong.
    from compiler.analyze.acceptance.proof import proven_type
    from compiler.common.type_reading import head_name as _head

    for entry in index.nodes_of_kind("VarDecl"):
        vd = entry.node
        cname = _bare(getattr(vd.type, "name", "") or "")
        if vd.init is None or not (cname and tables.is_class(cname)):
            _not_provably_wrong(vd)
            continue
        # A class target whose value is already that class, or a class that EXTENDS
        # it — a call, a conversion, a field — recovers nothing either: proven from
        # the value's own type, not from provenance the walk tracks.
        value = proven_type(program, vd.init)
        vname = _bare(_head(value) or "") if value is not None else ""
        if vname and (
            vname == cname or (tables.is_class(vname) and h.class_is_or_extends(vname, cname))
        ):
            _not_provably_wrong(vd)


def _fire(code: int, node, sf: str, msg: str) -> None:
    """Does:    reports a fatal diagnostic at a node, then raises so a caller with no CES engine
             still fails.
    When:    diagnose_recovery's handlers and _check_recover_catch_type.
    Expects: code: the diagnostic number. node: the node to point at (`at=node`, not
             column 0). sf: the source file. msg: the ValueError's text.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E<code> through the CES engine, fatal, so the build fails. With no engine, a ValueError
             carrying the code and msg.
    """
    # `at=node`, not a hardcoded `0` column: the node already knows where it is.
    if ces._ces:
        ces._ces.report_fatal(code, sf, getattr(node, "line", 0) or 0, at=node)
    raise ValueError(f"[E{code}] {msg}")


# ── RECOVER catch-type validation ──────────────────────
# The catch type is a bare STRING on RecoverClause (`error_type`), so it bypasses
# the TypeRef-walking undefined-type pass. Without this, an undefined catch type
# leaked to a clang error, and a non-Error catch type was silently accepted and
# emitted a `catch (...)` for a type never thrown. Both are now located CES
# diagnostics: E2103 (type resolves to nothing) and E4027 (not an Error subclass).


def diagnose_recover_catch_type(program, ctx=None, src: str = "", index=None) -> None:
    """Does:    checks every RECOVER catch type: it must resolve to a real in-scope type (E2103) AND
             be an Error subclass (E4027).
    When:    the analyzer pipeline's RECOVER catch-type pass (pipeline_definition);
             tests/test_passes.py.
    Expects: program: the analyzed Program. ctx: the pipeline context; unused. src: the fallback
             source file. index: the shared node index, or None to build one.
    Returns: nothing.
    Mutates: records RECOVER_TYPE_IS_ERROR on each clause that passed.
    Fails:   does nothing without a symbol table (single-file). A TRY outside any executable body is
             not checked.
    Errors:  none of its own; E2103 and E4027 from _check_recover_catch_type propagate.

    Every TRY in an executable body (METHODs, INITs,
    CONVERSIONS operators, CLEANUP), from the node index.
    """
    symbols = getattr(program, "symbols", None)
    if symbols is None:
        return
    base_src = getattr(program, "source_file", "") or src
    index = index_for(program, index, base_src)
    for entry in index.nodes_of_kind("TryStmt"):
        owner = body_owner(index, entry)
        if owner is None:
            continue
        cls = owner_class(index, owner)
        c_src = getattr(cls, "source_file", "") or base_src
        tstmt = entry.node
        for clause in getattr(tstmt, "catch_clauses", None) or []:
            if _check_recover_catch_type(clause, tstmt, c_src, symbols):
                _vouch_recover_type(program, clause)


def _vouch_recover_type(program, clause) -> None:
    """Does:    records RECOVER_TYPE_IS_ERROR where the check held.
    When:    diagnose_recover_catch_type.
    Expects: program: the analyzed Program. clause: the RecoverClause.
    Returns: nothing.
    Mutates: the program's proofs.
    Fails:   does nothing when the program has no verdict ledger or the ledger does not owe the
             claim.
    Errors:  never.
    """
    from compiler.analyze.acceptance.obligations import RECOVER_TYPE_IS_ERROR
    from compiler.analyze.acceptance.proof import vouch

    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(clause)
        or not ledger.entry_of(clause).owes(RECOVER_TYPE_IS_ERROR.name)
    ):
        return
    vouch(program, clause, RECOVER_TYPE_IS_ERROR, "recovery")


def _check_recover_catch_type(clause, tstmt, src: str, symbols) -> bool:
    """Does:    checks one RECOVER clause's catch type: it must resolve, and extend Error.
    When:    diagnose_recover_catch_type, per clause.
    Expects: clause: the RecoverClause. tstmt: its TryStmt, the location when the clause has no
             line. src: the source file. symbols: the symbol tables.
    Returns: True when the type resolves and extends Error.
    Mutates: nothing.
    Fails:   returns False for a clause with no catch type, and for a type that resolves to the
             kernel's base `Error` or to `ProgramStop`, which E4016 (catch-too-broad) judges.
    Errors:  E4016, fatal and never skipped by a `.evrc` answer, when the type resolves to the
             kernel's base Error (any spelling but the bare one, which the parser reports) or to
             ProgramStop, however spelled. E2103 when the type resolves to nothing (naming the
             dependency when qualified); E4027 when it does not EXTENDS Error. Each is fatal, so
             the build fails (through _fire).
    """
    from compiler.analyze.undefined_type_diagnostics import name_resolves

    name = getattr(clause, "error_type", None)
    if not name:
        return False
    # The parser stores the `Module::` qualifier apart.
    ns = getattr(clause, "error_type_namespace", None)
    raw = clause.qualified_error_type
    node = clause if getattr(clause, "line", 0) else tstmt
    # E4016 by RESOLVED type (gh #754): a clause whose type resolves to the kernel's base
    # Error, or to ProgramStop, is refused however it is spelled (`ENVZN::Error`, an
    # unqualified `ProgramStop`, ...). Base Error catches everything, ProgramStop included,
    # and ProgramStop is the stop's own unwinding, which only the entry frames handle. The
    # bare `Error` spelling is reported by the parser (parse_try), so not twice here.
    # report_fatal, so no `.evrc` answer skips it. A class that EXTENDS ProgramStop is a
    # different class and stays allowed (Brian's ruling).
    decl = symbols.lookup_class((name, ns) if ns else name)
    if decl is not None:
        program_stop = symbols.lookup_class(("ProgramStop", "ENVZN"))
        base_error = symbols.lookup_class(("Error", "ENVZN"))
        is_stop = program_stop is not None and decl is program_stop
        if is_stop or (base_error is not None and decl is base_error):
            if not (name == "Error" and ns is None) and ces._ces:
                ces._ces.report_fatal(
                    4016,
                    src,
                    getattr(node, "line", 0) or 0,
                    detail=(
                        f"RECOVER ({raw} ...) catches ProgramStop, which only the entry frames handle"
                        if is_stop
                        else f"RECOVER ({raw} ...) names the kernel's base Error"
                    ),
                    at=node,
                )
            return False
    # Base `Error` is owned by E4016 (catch-too-broad) — don't double-report.
    if name == "Error":
        return False
    if not name_resolves(name, ns, symbols):
        _fire(
            2103,
            node,
            src,
            f"RECOVER type {raw!r} resolves to no in-scope type"
            + (
                f" — is dependency {ns!r} built and declared in this module's manifest?"
                if ns
                else " — check the spelling."
            ),
        )
        return False
    # The catch type by its `(name, module)` key when qualified.
    if not _extends_error((name, ns) if ns else name, symbols):
        _fire(
            4027,
            node,
            src,
            f"RECOVER type {raw!r} is not an Error subclass — a catch type must "
            f"EXTENDS Error (directly or transitively)",
        )
        return False
    return True


def _extends_error(qualified, symbols) -> bool:
    """Does:    tests whether a class's EXTENDS chain reaches the base `Error`.
    When:    _check_recover_catch_type.
    Expects: qualified: a bare class name or a `(name, module)` key. symbols: the symbol tables;
             each parent is read as its key and resolved by `symbols.lookup_class`, so a root,
             kernel, or cross-module error class all resolve.
    Returns: True when some class on the chain names `Error` as its parent.
    Mutates: nothing.
    Fails:   returns False when a class on the chain does not resolve, the chain ends, or it cycles.
    Errors:  never.
    """
    seen: set = set()
    cur = qualified
    while cur and cur not in seen:
        seen.add(cur)
        # `cur` is the written name at first, then each parent's `(name, module)`
        # key (`parent_key`), which `lookup_class` resolves by module.
        decl = symbols.lookup_class(cur)
        if decl is None:
            return False
        if parent_name(decl) == "Error":
            return True
        parent = parent_key(decl, symbols)
        if parent is None:
            return False
        cur = parent
    return False
