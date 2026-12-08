# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/facts_build.py — AnalysisFacts construction (narrowing / move / signature derivation) consumed by the lowering pass.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations


from compiler.common.resolved_type import (
    RefShape,
)
from ..facts import Instantiation, AnalysisFacts, GuarantorInfo, method_id_of


def _build_facts(program, dep_programs, universe, template_instantiations=None) -> AnalysisFacts:
    """Assemble the lean first-class facts (facts.py / DESIGN §4):
      • moves      — move_analysis's (block_id, var) lattice — INERT in V2 (clang
                     RAII handles drops); load-bearing for V3 drop insertion.
      • guarantors — lifetime_analysis.handle_guarantors, promoted whole.
      • instantiations — cross-module monomorphization catalog (Step-3 seed).

    (`narrowing` left this container 2026-07-13 — a NarrowFact is a property of one
    IF/ELIF condition, so it now rides `IrClause.narrow`. See facts.py.)

    46d: these are recording passes that are Step-1/V3 concerns — moves is inert
    under clang, instantiations has no producer today. Empty maps here are honest
    for the inert V2 build; each fills as its pass is wired (none gate the
    lowering, which carries types on nodes)."""
    return AnalysisFacts(
        # NOT COMPUTED, and that is now distinguishable from "computed, none".
        # `moves` is a `verify`-phase OUTPUT (its block ids do not exist until after
        # lowering), so build_ir cannot produce it — see the memory-safety design §D.
        moves=None,
        guarantors=_guarantors(program, universe),
        instantiations=_instantiations(template_instantiations, universe, program),
        # A CACHE, filled by the walk in Phase 5 — see facts.MethodContract.
        contracts=None,
    )


def _guarantors(program, universe) -> "dict | None":
    """`program.handle_guarantors` → `{MethodId: GuarantorInfo}`.

    KEYED BY DECLARATION AT THE SOURCE (2026-09-11). `lifetime_analysis` used to
    key by `(class_name, method_name)` — the overload-collapsing key `MethodId`
    exists to replace — so a name that matched more than one method could not be
    routed to a full signature and was SKIPPED: 131 of 1,103 in the kernel, and
    the skipped count was the size of the debt.

    That was a producer problem and it was fixed in the producer, which is the only
    place it could be fixed honestly. `lifetime_analysis` now keys on the
    DECLARATION OBJECT; a declaration is one method, so there is nothing left to
    disambiguate and nothing left to guess. Every entry routes.

    A truncated `MethodId(params=())` is still never constructed. That was the
    original sin here — a key nothing a consumer builds can equal, so every lookup
    missed SILENTLY, because "no entry for this method" and "the key is wrong" are
    the same observation from outside. The routed count read healthy while the map
    was unusable.

    A skip is now a REAL anomaly rather than a known shortfall, so it is counted
    and reported; the number should be 0 and any rise is a regression, not a
    baseline to move."""
    raw = getattr(program, "handle_guarantors", None)
    if raw is None:
        return None  # the pass did not run
    from compiler.common.type_resolution import resolve_typeref

    def _resolve(tref):
        try:
            return resolve_typeref(tref, universe)
        except Exception:  # noqa: BLE001
            return None

    # decl object -> owning class, walking the same `program.classes` the producer
    # walked. INITs are included: each overload now carries its own entry, where
    # they used to be merged onto one key with "last writer wins".
    from compiler.common.guarantor_key import guarantor_key

    owner_of: dict = {}
    for c in getattr(program, "classes", None) or []:
        cname = getattr(c, "name", "")
        decls = []
        if getattr(c, "init", None) is not None:
            decls.append(c.init)
        decls.extend(getattr(c, "extra_inits", None) or [])
        decls.extend(getattr(c, "methods", None) or [])
        for d in decls:
            owner_of[guarantor_key(cname, d)] = (cname, d)

    out: dict = {}
    skipped = 0
    for decl, handles in (raw or {}).items():  # `decl` IS the structural key
        hit = owner_of.get(decl)
        if hit is None:
            # A declaration the producer saw and this walk does not. Not a
            # collision any more — a genuine inconsistency between two walks of
            # the same Program, worth surfacing rather than absorbing.
            skipped += 1
            continue
        cls_name, d = hit
        tid = universe.type_id(cls_name)
        out[method_id_of(tid, d, resolve=_resolve)] = GuarantorInfo(handles=dict(handles or {}))
    _census_note(
        f"facts.guarantors routed={len(out)} skipped={skipped} (source keys={len(raw or {})})"
    )
    return out


def _census_note(msg: str) -> None:
    """Ambiguity is REPORTED, never swallowed. Visible under EV_FACTS_DEBUG."""
    import os

    if os.environ.get("EV_FACTS_DEBUG"):
        print(f"facts: {msg}", flush=True)


def _ref_shape(is_ref: bool, is_mut: bool) -> RefShape:
    if is_mut:
        return RefShape.MUTABLE
    if is_ref:
        return RefShape.IMMUT
    return RefShape.NONE


def _writes_self_field(stmt) -> bool:
    """True if `stmt` (transitively) writes a field of *this — a SelfAssignStmt
    or an IndexedAssignStmt whose target is `self.field[..]`. Mirrors the
    emitter's mutation net (emit/emitter.py:6752) so build_ir stamps the same
    is_modify (→ the C++ `const` decision) the legacy emitter computes."""
    import dataclasses as _dc

    name = type(stmt).__name__
    if name == "SelfAssignStmt":
        return True
    if name == "IndexedAssignStmt":
        tgt = getattr(stmt, "target", None) or getattr(stmt, "lhs", None)
        if (
            type(tgt).__name__ == "IndexExpr"
            and type(getattr(tgt, "obj", None)).__name__ == "FieldAccess"
            and type(getattr(getattr(tgt, "obj", None), "obj", None)).__name__ == "SelfRef"
        ):
            return True
        if (
            type(tgt).__name__ == "FieldAccess"
            and type(getattr(tgt, "obj", None)).__name__ == "SelfRef"
        ):
            return True
    if _dc.is_dataclass(stmt) and not isinstance(stmt, type):
        for f in _dc.fields(stmt):
            v = getattr(stmt, f.name)
            if isinstance(v, (list, tuple)):
                if any(_writes_self_field(x) for x in v):
                    return True
            elif _writes_self_field(v):
                return True
    return False


def _method_is_modify(m) -> bool:
    return bool(
        getattr(m, "is_modify", False) or any(_writes_self_field(s) for s in (m.body or []))
    )


# ── interface/parent override-set (was emit/emitter.py:761-851) ──────────────
# The C++ `override` keyword may only annotate a genuine virtual override; clang
# rejects it on a non-virtual method. bin computes, at Emitter init, the set of
# method-signature keys per class that DO override an implemented-interface or
# EXTENDS-parent method, and emits ` override` exactly on those. build_ir ports
# that here so IrMethod.is_override is set identically (the AST flag alone misses
# interface-impl overrides, which are discovered by signature-matching).
def _ev_param_sig(t, subst=None):
    nm = t.name
    if subst and nm in subst:
        nm = subst[nm]
    return (nm + "[]") if getattr(t, "is_array", False) else nm


def _ev_method_sig(m, subst=None):
    """Full-signature key for override matching: (name, arity, param-types)."""
    return (m.name, len(m.params), tuple(_ev_param_sig(p.type, subst) for p in m.params))


def _conv_fn_name(op) -> str:
    """Deterministic conversion free-function name `_cv_{kind}__{src}__{tgt}`
    (emit/emitter.py:8459) — must match the namespace-side emission."""
    from compiler.common.conversions import conversion_type_token

    def _san(s):
        return "".join(c if c.isalnum() else "_" for c in (s or "?"))

    src = (
        conversion_type_token(
            getattr(op.from_param.type, "name", None),
            getattr(op.from_param.type, "is_array", False),
        )
        or "?"
    )
    tgt = (
        conversion_type_token(
            getattr(op.return_type, "name", None), getattr(op.return_type, "is_array", False)
        )
        or "?"
    )
    return f"_cv_{op.kind.lower()}__{_san(src)}__{_san(tgt)}"


def _module_relative(path: str, program) -> str:
    """`normalize_spans`'s rule for a path the facts carry outside a `Span`: relative
    to the common ancestor of the module's source files, so the `.evir` leaks no
    machine path (#76 Phase 4)."""
    import os

    if not path or not os.path.isabs(path):
        return path
    files = {
        d.source_file
        for d in list(program.classes) + list(getattr(program, "interfaces", ()) or ())
        if getattr(d, "source_file", "") and os.path.isabs(d.source_file)
    }
    try:
        base = os.path.commonpath([os.path.dirname(f) for f in files | {path}])
    except ValueError:
        return path
    return os.path.relpath(path, base)


def _instantiations(collected, universe, program=None):
    """#76 §6.2's reachability collector, promoted into the facts (Phase 2 · 2f).

    SHADOW, and that is the whole posture. The catalog rides the `.evir` for a
    consumer to read; nothing in this build acts on it, no emitted C++ changes,
    and `run_golden.sh` stays byte-identical. Its first real consumer is the
    closed-world catalog — dependent (b), "a completeness dependency of (a)" —
    which needs to know which INTERFACE INSTANTIATIONS exist, because
    `Dictionary[String,int32]`'s implementer set is not `Dictionary`'s.

    `None` vs `()` is load-bearing here, not stylistic. Before 2d both meant the
    same thing, so "nobody ran a collector" was indistinguishable from "this
    program instantiates nothing" — and the standing ruling requires the walk to
    REFUSE when it cannot follow something, which it can only do when absence is
    VISIBLE. So a failure to collect returns None, never an empty tuple that
    would read as a confident "there are none".

    The AST->ResolvedType bridge is `type_resolution.resolve_typeref`, reused
    rather than rebuilt (§5: "reuse, do not rebuild"). Constructing ResolvedTypes
    here by hand would stand a second type-resolution authority beside the one
    build_ir already uses — the Part-D.3 shape, where a second walk disagreed
    with the analyzer on 26 of 98 types.

    `collected` is the analyzer's answer, handed over as data: the collector's
    result, the exception it raised, or None when nothing ran the collector (a
    test that builds IR straight from a snippet). The collector is the
    analyzer's (`analyze/templates/collect.py`); the driver runs it just before
    lowering, at the point this function used to run it itself (compiler stage
    restructure, Phase 6 of 11 — evir imports no analyzer code).
    """
    try:
        from compiler.common.type_resolution import resolve_typeref
    except ImportError:  # pragma: no cover - the package must exist
        return None

    # Nobody ran the collector: there is no answer to record, so NOT COMPUTED.
    if collected is None:
        return None
    # A collector that FAILED has not established that there are none.
    if isinstance(collected, Exception):
        _census_note(
            f"facts.instantiations: collector raised "
            f"{type(collected).__name__}: {collected} — recording NOT COMPUTED"
        )
        return None
    collection = collected

    instantiations: list = []
    uses = list(collection.uses) or [None] * len(collection.items)
    for (template_name, type_arguments), use in zip(collection.items, uses):
        try:
            template_type_id = universe.type_id(template_name)
            resolved_arguments = tuple(
                resolve_typeref(type_argument, universe) for type_argument in type_arguments
            )
        except Exception:  # noqa: BLE001
            continue  # a name the universe cannot place: skip, count below
        site = (
            (_module_relative(use.source_file or "", program), use.line, use.col)
            if use is not None and use.line
            else None
        )
        instantiations.append(
            Instantiation(template=template_type_id, args=resolved_arguments, site=site)
        )

    _census_note(
        f"facts.instantiations: {len(instantiations)} of {len(collection.items)} collected "
        f"items resolved; reached={len(collection.reached)} "
        f"unresolved={len(collection.unresolved)} cross={len(collection.cross_module)}"
    )
    return frozenset(instantiations)


def build_contracts(root, facts):
    """`facts.contracts` — the tier-1 cache of design §3.1, derived from the index.

    A CACHE, NEVER AN AUTHORITY, and the ordering here is what keeps that true. It
    is computed from `root.site_index` — the module-level escape index built after
    `verify_site_marks` proves the stamps total — plus the guarantors already
    routed above. Both ship in the same sealed file as the bodies they summarise,
    so a consumer can always recompute and compare. That is precisely what the
    library open world being CUT (Brian, 2026-09-01) buys: epm ships source, the
    bodies are always present, and this slot exists so the common cross-module
    lookup is an O(1) hit instead of a body decode.

    WHY IT RUNS HERE AND NOT IN `_build_facts`. `driver.py` builds facts at :64 and
    the site index at :129 — facts come first, before lowering. A contract derived
    at :64 would have to re-walk the tree to find escape sites, standing a SECOND
    escape-site authority beside `site_marks`. That is the Part-D.3 shape, where a
    second walk disagreed with the analyzer on 26 of 98 types. So the cache is
    filled after the index exists, from the index.

    Absence stays visible: a module whose index is missing yields None (NOT
    COMPUTED), never an empty map that would read as a confident "no contracts".
    """
    from ..facts import MethodContract
    import dataclasses as _dc

    # ABSENCE PROPAGATES. A contract is derived from TWO inputs — the site index
    # and the routed guarantors — so if either was not computed, the contract was
    # not computed either, and the slot must stay None. Returning `{}` here would
    # say "computed, and this module has no contracts", which is the exact
    # conflation 2d existed to remove; `test_facts_absence_is_not_emptiness`
    # caught it doing so.
    idx = getattr(root, "site_index", None)
    if idx is None or facts.guarantors is None:
        return facts  # not computed; leave None

    from ..nodes import SiteMark

    esc_ret: dict = {}
    esc_par: dict = {}

    def _member(v):
        """Normalize how the two producers spell a CONSTRUCTOR.

        `SiteEntry.member` says `"INIT"`; `MethodId.name` for a constructor is the
        EMPTY STRING. Both are internally consistent and they do not meet, so 16 of
        the 23 field-store sites — every one carrying a `param_index`, i.e. exactly
        the ones a CALLER needs — silently failed to join and `param_escapes` came
        out all-False. Same class of bug as the TypeId-vs-str key above, one field
        over: two spellings of one identity, neither wrong, never compared.
        """
        return "" if v == "INIT" else v

    for e in idx:
        key = (getattr(e, "host", None), _member(getattr(e, "member", None)))
        mark = getattr(e, "mark", None)
        if mark == SiteMark.ESCAPE_REF_RETURN:
            esc_ret[key] = True
        elif mark == SiteMark.ESCAPE_FIELD_STORE:
            pi = getattr(e, "param_index", None)
            if pi is not None and pi >= 0:
                esc_par.setdefault(key, set()).add(pi)

    # KEYED ON `(owner TypeId, member)` ON BOTH SIDES, and getting this wrong is how
    # the first version shipped a cache that was present and empty. `SiteEntry.host`
    # is a **TypeId**; this side keyed on `mid.owner.NAME`, a str. A TypeId never
    # equals a str, so the join matched nothing and every contract was written
    # `return_escapes=False` over a kernel whose index holds 130 real escape sites —
    # while `built=1103` reported every method and looked healthy. That is the
    # failure `_guarantors` above warns about, in the function beneath it.
    guar = facts.guarantors or {}
    by_owner_name: dict = {}
    for mid, info in guar.items():
        by_owner_name[(mid.owner, mid.name)] = (mid, info)

    out: dict = {}
    for key in set(esc_ret) | set(esc_par) | set(by_owner_name):
        hit = by_owner_name.get(key)
        if hit is None:
            continue  # no MethodId to key on
        mid, info = hit
        n_params = len(getattr(mid, "params", ()) or ())
        escaping = esc_par.get(key, set())
        handles = getattr(info, "handles", {}) or {}
        # One guarantor for the method: the most-restrictive seen, matching the
        # vocabulary GuarantorInfo already uses rather than inventing a second.
        rank = {"LOCAL": 3, "UNKNOWN": 2, "INIT_PARAM": 1, "SELF": 0}
        g = max(handles.values(), key=lambda v: rank.get(v, 2), default="UNKNOWN")
        out[mid] = MethodContract(
            param_escapes=tuple(i in escaping for i in range(n_params)),
            return_escapes=bool(esc_ret.get(key, False)),
            guarantor=g,
        )
    _census_note(
        f"facts.contracts built={len(out)} "
        f"(ref-return sites={len(esc_ret)}, field-store methods={len(esc_par)})"
    )
    return _dc.replace(facts, contracts=out)
