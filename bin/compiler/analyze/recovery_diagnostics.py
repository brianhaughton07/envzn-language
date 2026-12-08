# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/recovery_diagnostics.py — concrete-type recovery (slice B of
# the "identity" model, DESIGN_QUEUE #12). The V1 realization of the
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
#     here — it is escalated to the flow-sensitive verify/recovery_flow.py pass
#     (Phase 3a), which re-derives provenance over the IR CFG with proper branch
#     joins and fires E2127 (or a flow-proven E2126). Escalate-the-residue
#     layering, exactly like verify/escape_flow over analyze's structural passes:
#     this pass keeps only what it can prove locally; nothing here revokes a
#     verify accept, so a branch-join that both arms agree on now COMPILES.
#     Reference recovery (`REFERENCE C r =@ a`) is Phase 3b — same provenance,
#     decided in verify/recovery_flow.py, lowered as a static_cast on a borrow.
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
    if template_names.is_instance_name(name):
        return name  # M1 (§6.3.1): an instance keeps its whole name — declaration_key
    return name.split(" OF ", 1)[0].split("<", 1)[0].split("[", 1)[0].strip()


def _is_stmt(x) -> bool:
    if not isinstance(x, _NodeMeta):
        return False
    n = type(x).__name__
    return n.endswith("Stmt") or n == "VarDecl"


def _child_blocks(s):
    """Yield every statement-list reachable one level down from `s` (IfStmt's
    clause bodies, loop bodies, MATCH arms, …). Generic: over-inclusion is
    harmless because only VarDecl / AssignStmt are acted on, and the provenance
    copy handed to a non-statement list is discarded."""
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


def _clause_blocks(el):
    """A clause object (IfClause / WhenValueClause / RecoverClause) — surface its
    body.

    ⚠️ THIS FUNCTION HAS NEVER DONE THAT. Audited 2026-08-03: the guard below
    tests `isinstance(el, _NodeMeta)`, and `_NodeMeta` is a base class that
    STATEMENTS inherit and CLAUSES do not —

        IfStmt   instance-passes = True
        IfClause instance-passes = False   (same for WhenValueClause, RecoverClause)

    — so it returns on the first line for every clause type it names. The
    `then_body` / `stmts` probes removed from the loop the same day were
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
    would reject valid programs, which is strictly worse than today. See the
    tracking issue before touching this.

    DORMANT BY DECISION, 2026-08-10 — and now dormant EXPLICITLY. It used to be
    dormant only as a side effect of the `isinstance(el, _NodeMeta)` guard below,
    which clauses failed to satisfy because they did not inherit `_NodeMeta`.
    That is no longer true: `22bf2c0e` (feat(spans): Phase 2 part 4 —
    declarations, #15) gave `IfClause` / `WhenClause` / `WhenValueClause` /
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
    no-op documents the decision where the next reader will look for it."""
    return
    yield  # unreachable — keeps this a generator for the two `yield from` sites


def _seen_as(sub: str, sup: str, h, tables) -> bool:
    """True iff a `sub`-typed value may be held as `sup` — `sup` is `sub` itself or
    one of its lenses (an ancestor class, an interface it implements, a parent
    interface). The widening direction."""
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
    """Q23 (LENS_LOWERING_DESIGN.md, 2026-11-08): two lenses on no common EXTENDS
    line — `Equatable e := c` with `c` a `Cloneable`, `I3 i := a` with `a` an `A`
    that does not implement `I3`, or `Aircraft a := s` with `s` a `Ship` where Ship
    and Aircraft are siblings under one parent (I.K.iii (d)). The move is legal
    only through the concrete type. Two CLASSES are covered too: no class check
    refused a move between sibling classes, so `Aircraft bad := ship` reached
    clang (2026-12-01)."""
    # DEAD-CANDIDATE 2026-12-01 — the interface-only gate: two unrelated classes
    # are this rule's as well (I.K.iii (d)); nothing else refused them.
    # if not (tables.is_interface(target) or tables.is_interface(source)):
    #     return False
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
    """True iff assigning a `source_static`-typed value into a `concrete`-typed
    binding is a DOWNCAST recovery — `concrete` is a proper subtype of
    `source_static` (implements the interface, or extends the class). Caller has
    already established concrete != source_static and concrete is a class."""
    if tables.is_interface(source_static):
        return h.class_implements_interface(concrete, source_static)
    if tables.is_class(source_static):
        return h.class_is_or_extends(concrete, source_static)
    return False


def diagnose_recovery(program, ctx=None, src: str = "", index=None) -> None:
    """Fire E2126 / E2127 on an unproven concrete-type recovery. Straight-line,
    move-only. No-op on code with no recovery site (the corpus) → golden-neutral."""
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    h = tables.hierarchy or build_type_hierarchy(tables)

    _field_types: dict = {}

    _returns: dict = {"type": ""}  # the current body's declared RETURNS class

    def _walk(stmts, decl_type: dict, prov: dict, sf: str) -> None:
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
                if blocks:
                    prov.clear()  # control-flow join → drop provenance

    def _on_return(rs, decl_type: dict, sf: str) -> None:
        """Q17 / gh #503: a RETURN may widen its value, never narrow it — a narrowing
        is written at `:=` / `=@`, where the PANIC it can raise is visible (E2175). A
        return between unrelated lenses is E2176 (Q23)."""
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
        """`.field := value` where the FIELD is a strict descendant of the
        value's declared type — a downcast in ASSIGNMENT position (2026-09-16).

        This pass walked local VarDecls only, so the assignment position had no
        recovery check at all. `INIT(Array[DataValue] items)` storing into
        an `OrderedArray[DataValue]` field passed the analyzer and emitted
        `this->arrayValue = std::move(items)` — "no viable overloaded '='" from
        clang, which is where the developer met it.

        E2127, not E2126: a PARAMETER carries a declared type but no provenance,
        so the straight-line walk cannot prove the store wrong — only that it is
        unproven, which is exactly what E2127 says. A flow-proven-wrong case is
        the flow pass's to escalate, as for VarDecl above.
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
        # DEAD-CANDIDATE 2026-11-09 — checked narrowing (LENS_LOWERING_DESIGN.md
        # Q15–Q19): a field narrowed at `:=` from a wider value is now legal and
        # checked at run time, so E2127 no longer fires here; remove after a clean
        # full-suite run.
        # if not tables.is_class(ftype):
        #     return
        # if _is_recovery(ftype, src_static, h, tables):
        #     _fire(2127, sa, sf,
        #           f"`.{sa.field}` is declared `{ftype}`; `{rhs.name}` is "
        #           f"`{src_static}`, a wider type — storing it is a downcast")

    def _not_provably_wrong(vd) -> None:
        """The positive branch (Phase 9 of 11, step 4)."""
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
            # qualified (Phase 8 of 11, step 6b), else its bare name.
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
                # verify/recovery_flow.py pass (Phase 3a), which re-derives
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

    # Phase 7 of 11, step 3: the bodies come from the node index — every
    # executable body (METHODs, INITs, CONVERSIONS operators, CLEANUP), where the
    # old enumeration took a class's METHODs and INITs only. The in-body walk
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
    # a reviewed decision — gh #157): no value, or a target that is not a class, is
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
    # #15 Phase 3 — `at=node` replaces the hardcoded `0` column. The node
    # already knows where it is (Phase 2 populated 99.6% of them); this helper
    # was throwing that away.
    if ces._ces:
        ces._ces.report_fatal(code, sf, getattr(node, "line", 0) or 0, at=node)
    raise ValueError(f"[E{code}] {msg}")


# ── RECOVER catch-type validation (Bug #280 follow-up) ──────────────────────
# The catch type is a bare STRING on RecoverClause (`error_type`), so it bypasses
# the TypeRef-walking undefined-type pass. Without this, an undefined catch type
# leaked to a clang error, and a non-Error catch type was silently accepted and
# emitted a `catch (...)` for a type never thrown. Both are now located CES
# diagnostics: E2103 (type resolves to nothing) and E4027 (not an Error subclass).


def diagnose_recover_catch_type(program, ctx=None, src: str = "", index=None) -> None:
    """E2103 / E4027 on a RECOVER catch type — it must resolve to a real in-scope
    type AND be an Error subclass. No-op without a symbol table (single-file).

    Phase 7 of 11, step 3: every TRY in an executable body (METHODs, INITs,
    CONVERSIONS operators, CLEANUP), from the node index."""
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
    """RECOVER_TYPE_IS_ERROR where the check held (Phase 9 of 11, step 4)."""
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
    """True when the catch type resolves and extends Error — and is not the base
    `Error`, which E4016 judges."""
    from compiler.analyze.undefined_type_diagnostics import name_resolves

    name = getattr(clause, "error_type", None)
    if not name:
        return False
    # The parser stores the `Module::` qualifier apart (Phase 8 step 4).
    ns = getattr(clause, "error_type_namespace", None)
    raw = clause.qualified_error_type
    # Base `Error` is owned by E4016 (catch-too-broad) — don't double-report.
    if name == "Error":
        return False
    node = clause if getattr(clause, "line", 0) else tstmt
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
    # The catch type by its `(name, module)` key when qualified (Phase 8 step 6b).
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
    """True when the class's EXTENDS chain reaches the base `Error`. `qualified` is
    a bare name or a `(name, module)` key; each parent is read as its key and
    resolved by `symbols.lookup_class`, so a root, kernel, or cross-module error
    class all resolve."""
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
