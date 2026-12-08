# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/facts_build.py — AnalysisFacts construction (guarantors,
# instantiations, contracts) plus the signature keys and helpers the indexers share.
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
    """Does:    assembles the module's AnalysisFacts (facts.py) before lowering:
             the routed guarantors and the template-instantiation catalog.
    When:    build_ir (evir/build_ir/driver.py), before the module is lowered; tests
             (test_facts, test_build_ir_module).
    Expects: program: the analyzed root Program. dep_programs: the dependency Programs
             (unused here). universe: the TypeUniverse. template_instantiations: the
             analyzer's collector result, the exception it raised, or None when nothing
             ran it.
    Returns: an AnalysisFacts with `moves` None (NOT COMPUTED: a verify-phase output),
             `guarantors` from _guarantors, `instantiations` from _instantiations, and
             `contracts` None (filled later by build_contracts).
    Mutates: nothing.
    Fails:   a guarantors or instantiations slot is None when its input is absent or its
             collector failed.
    Errors:  none of its own; an error from universe.type_id or method_id_of in
             _guarantors propagates.

    The slots: moves (move_analysis's (block_id, var)
    lattice, INERT in V2 since clang RAII handles drops; load-bearing for V3 drop
    insertion), guarantors (lifetime_analysis.handle_guarantors, promoted whole),
    instantiations (the cross-module monomorphization catalog).

    (`narrowing` is not in this container — a NarrowFact is a property of one
    IF/ELIF condition, so it rides `IrClause.narrow`. See facts.py.)

    None of the slots gates the lowering, which carries types on nodes.
    """
    return AnalysisFacts(
        # NOT COMPUTED, and that is now distinguishable from "computed, none".
        # `moves` is a `verify`-phase OUTPUT (its block ids do not exist until after
        # lowering), so build_ir cannot produce it.
        moves=None,
        guarantors=_guarantors(program, universe),
        instantiations=_instantiations(template_instantiations, universe, program),
        # A CACHE, filled by the walk — see facts.MethodContract.
        contracts=None,
    )


def _guarantors(program, universe) -> "dict | None":
    """Does:    routes `program.handle_guarantors` to `{MethodId: GuarantorInfo}`.
    When:    _build_facts.
    Expects: program: the analyzed root Program, whose handle_guarantors table is keyed by
             guarantor_key. universe: the TypeUniverse, for owner TypeIds and param types.
    Returns: the routed dict, empty when the table is empty; None when the table is absent
             (lifetime_analysis did not run).
    Mutates: nothing; prints a census line under EV_FACTS_DEBUG.
    Fails:   a table entry whose declaration this walk of `program.classes` does not find
             is skipped and counted in the census line; a parameter type that will not
             resolve becomes None in its MethodId.
    Errors:  none of its own; an error from universe.type_id or method_id_of propagates.

    KEYED BY DECLARATION AT THE SOURCE. `lifetime_analysis` used to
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
    baseline to move.
    """
    raw = getattr(program, "handle_guarantors", None)
    if raw is None:
        return None  # the pass did not run
    from compiler.common.type_resolution import resolve_typeref

    def _resolve(tref):
        """Does:    resolves one parameter TypeRef for method_id_of.
        When:    method_id_of, building each routed entry's MethodId.
        Expects: tref: an AST TypeRef.
        Returns: the ResolvedType, or None when resolution raises.
        Mutates: nothing.
        Fails:   returns None on any exception.
        Errors:  never.
        """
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
    """Does:    prints one census line, prefixed `facts: `, when EV_FACTS_DEBUG is set.
    When:    _guarantors, _instantiations and build_contracts, after each builds its slot.
    Expects: msg: the census text.
    Returns: nothing.
    Mutates: writes to stdout when EV_FACTS_DEBUG is set.
    Fails:   does nothing when EV_FACTS_DEBUG is unset or empty.
    Errors:  never.

    Ambiguity is REPORTED, never swallowed.
    """
    import os

    if os.environ.get("EV_FACTS_DEBUG"):
        print(f"facts: {msg}", flush=True)


def _ref_shape(is_ref: bool, is_mut: bool) -> RefShape:
    """Does:    maps a declaration's REFERENCE / MUTABLE REFERENCE flags to a RefShape.
    When:    the builder's lower_param, lower_field and lower_foreign_bind (its return).
    Expects: is_ref: the REFERENCE flag. is_mut: the MUTABLE REFERENCE flag.
    Returns: RefShape.MUTABLE when is_mut (whatever is_ref says); else RefShape.IMMUT when
             is_ref; else RefShape.NONE.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if is_mut:
        return RefShape.MUTABLE
    if is_ref:
        return RefShape.IMMUT
    return RefShape.NONE


def _writes_self_field(stmt) -> bool:
    """Does:    tests whether an AST statement, or anything nested in it, writes a field of
             the receiver: a SelfAssignStmt, or an IndexedAssignStmt whose target is
             `self.field[..]` or `self.field`.
    When:    _method_is_modify, for each statement of a method body; and itself, on every
             dataclass field and list / tuple element of `stmt`.
    Expects: stmt: an AST node, or any value (a non-dataclass is a leaf).
    Returns: True on the first such write found; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Mirrors the legacy emitter's mutation net so build_ir stamps the same is_modify
    (the C++ `const` decision) the legacy emitter computed.
    """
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
    """Does:    decides whether a method mutates its receiver.
    When:    the builder's _lower_method_inner, setting the lowered method's is_modify.
    Expects: m: an AST method declaration.
    Returns: True when the method is declared MODIFY or any body statement writes a field
             of the receiver (_writes_self_field); False otherwise, including for no body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(
        getattr(m, "is_modify", False) or any(_writes_self_field(s) for s in (m.body or []))
    )


# ── interface/parent override-set signature keys ─────────────────────────────
# The C++ `override` keyword may only annotate a genuine virtual override; clang
# rejects it on a non-virtual method. indexers._compute_override_sets uses these
# keys to find the methods per class that DO override an implemented-interface or
# EXTENDS-parent method, so IrMethod.is_override is set exactly on those (the AST
# flag alone misses interface-impl overrides, which are discovered by
# signature-matching).
def _ev_param_sig(t, subst=None):
    """Does:    spells one parameter type for an override-matching signature key.
    When:    _ev_method_sig, for each parameter.
    Expects: t: the parameter's AST TypeRef. subst: a type-parameter -> argument name map,
             or None.
    Returns: the type's name after substitution, with `[]` appended for an array.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    nm = t.name
    if subst and nm in subst:
        nm = subst[nm]
    return (nm + "[]") if getattr(t, "is_array", False) else nm


def _ev_method_sig(m, subst=None):
    """Does:    builds the full-signature key for override matching: (name, arity,
             param-types).
    When:    indexers._compute_override_sets and _compute_virtual_sets, building the
             per-class sets; the builder's _is_override and _needs_base_virtual, testing a
             method against them.
    Expects: m: an AST method declaration. subst: a type-parameter -> argument name map,
             or None, applied to each parameter type.
    Returns: `(name, len(params), (param spelling, ...))`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (m.name, len(m.params), tuple(_ev_param_sig(p.type, subst) for p in m.params))


def _conv_fn_name(op) -> str:
    """Does:    builds the deterministic conversion free-function name
             `_cv_{kind}__{src}__{tgt}`.
    When:    indexers._build_conv_registry, recording each conversion's function, and the
             builder's lower_conversion_op, naming a lowered conversion.
    Expects: op: an AST conversion operator with `kind`, `from_param` and `return_type`.
    Returns: the name, with `kind` lowercased and every non-alphanumeric character of the
             source and target tokens replaced by `_`; a token that cannot be formed is
             spelled `?` and so sanitized to `_`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    It must match the namespace-side emission, the emitter's own _conv_fn_name in
    cxx_emit/emitter/decl_conversions.py.
    """
    from compiler.common.conversions import conversion_type_token

    def _san(s):
        """Does:    replaces every non-alphanumeric character of a token with `_`.
        When:    _conv_fn_name, for the source and target tokens.
        Expects: s: a type token, or None / "".
        Returns: the sanitized token; `_` for None or "" (read as `?`).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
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
    """Does:    makes a path relative to the common ancestor of the module's source files,
             the rule `normalize_spans` applies, for a path the facts carry outside a
             `Span`.
    When:    _instantiations, for each instantiation's use site.
    Expects: path: a source path, possibly "" or relative. program: the root Program,
             whose class and interface declarations name their source files.
    Returns: the relative path; `path` unchanged when it is empty or already relative.
    Mutates: nothing.
    Fails:   returns `path` unchanged when the paths share no common ancestor.
    Errors:  never.

    So the `.evir` leaks no machine path.
    """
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
    """Does:    turns the analyzer's template-instantiation collection into the facts'
             catalog of Instantiations (the reachability collector's answer, promoted
             into the facts).
    When:    _build_facts.
    Expects: collected: the collector's result, the exception it raised, or None.
             universe: the TypeUniverse. program: the root Program, for relative site
             paths, or None.
    Returns: a frozenset of Instantiation (template TypeId, resolved args, site or None),
             empty when the collection holds no items; None when nothing ran the collector
             or the collector raised (NOT COMPUTED).
    Mutates: nothing; prints a census line under EV_FACTS_DEBUG.
    Fails:   an item whose template or type arguments the universe cannot place is
             skipped, and shows in the census line's resolved count.
    Errors:  never.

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
    rather than rebuilt. Constructing ResolvedTypes here by hand would stand a
    second type-resolution authority beside the one build_ir already uses — the
    shape in which a second blittability walk disagrees with the analyzer on 26 of
    98 types.

    `collected` is the analyzer's answer, handed over as data: the collector's
    result, the exception it raised, or None when nothing ran the collector (a
    test that builds IR straight from a snippet). The collector is the
    analyzer's (`analyze/templates/collect.py`); the driver runs it just before
    lowering, because evir imports no analyzer code.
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
    """Does:    fills `facts.contracts`, the sidecar's tier-1 cache: one MethodContract
             per routed guarantor's method, derived from the module's site index.
    When:    build_ir (evir/build_ir/driver.py), after verify_site_marks and the
             site_index build; tests (test_contracts_carry_escapes).
    Expects: root: the final root IrModule, carrying `site_index`. facts: the
             AnalysisFacts from _build_facts.
    Returns: a copy of `facts` with `contracts` set, the dict empty when no key joins;
             `facts` itself, contracts still None, when the site index or the
             guarantors are absent.
    Mutates: nothing; prints a census line under EV_FACTS_DEBUG.
    Fails:   leaves contracts None (NOT COMPUTED) when an input is absent; a site key
             with no routed guarantor has no MethodId and gets no contract.
    Errors:  never.

    A CACHE, NEVER AN AUTHORITY, and the ordering here is what keeps that true. It
    is computed from `root.site_index` — the module-level escape index built after
    `verify_site_marks` proves the stamps total — plus the guarantors already
    routed above. Both ship in the same sealed file as the bodies they summarise,
    so a consumer can always recompute and compare. That is precisely what the
    library open world being CUT buys: epm ships source, the
    bodies are always present, and this slot exists so the common cross-module
    lookup is an O(1) hit instead of a body decode.

    WHY IT RUNS HERE AND NOT IN `_build_facts`. `driver.py` builds facts before
    lowering and the site index after verify_site_marks — facts come first. A
    contract derived with the facts would have to re-walk the tree to find escape
    sites, standing a SECOND escape-site authority beside `site_marks` — the shape in
    which a second blittability walk disagrees with the analyzer on 26 of 98 types. So the cache is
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
        """Does:    normalizes how the two producers spell a CONSTRUCTOR: `"INIT"` becomes "".
        When:    build_contracts, keying each site-index entry.
        Expects: v: a SiteEntry's member name, or None.
        Returns: "" for `"INIT"`; `v` unchanged otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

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
