# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/collect.py — the reachability walk (#76 §6.2).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.collect
#
# WHAT THIS PRODUCES. The set of GROUND instantiations a program actually
# reaches — the monomorphizer's work-list seed, and `facts.instantiations`'s
# producer. Per-class granularity in v1: an item is (template, key), per §6.2.
#
# REACHABILITY, NOT A SYNTACTIC SWEEP. §6.1 rejected `analyze/facts.py`'s
# `_instantiation_catalog` partly for a measured 3x dead-instantiation margin —
# 3 syntactic uses against 1 reachable, the dead two being a never-constructed
# class and a never-called method. A sweep is a sound UPPER BOUND and useful as a
# cross-check; it is not the set to generate code for.
#
# THREE EDGE KINDS, NOT ONE (§6.2). The prototype followed only call edges and
# reached `Live.INIT` BY LUCK, via a later method call on an already-constructed
# object — and its CREATE arm is literally `for t in types: pass`. So:
#   1. call         — the receiver's type makes its class live, keyed on the
#                     RECEIVER, never on `callee.owner`, which is the arg-less
#                     TypeId and would silently merge Holder[int32] with
#                     Holder[int64].
#   2. construction — a CREATE is its own node, not a call. Missing this is what
#                     made the prototype depend on luck.
#   3. field types of a constructed class — live because they are STORED.
#
# UNFOLLOWABLE EDGES ARE RECORDED, NEVER DROPPED. Under-collection is the
# dangerous direction: an instantiation the walk misses is one the monomorphizer
# never emits and the program needs anyway. v1 is SHADOW, so this cannot refuse a
# build — but a silent skip would make the shadow look clean while it is blind,
# so every edge the walk cannot follow lands in `unresolved` and is counted.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses

# Per-class cached `fields` / `is_dataclass` (same answers; these walkers ask per node).
from compiler.common.dataclass_fields import fields_of as _fields_of, is_dataclass as _is_dataclass

from compiler.common import ast_nodes as ast
from .key import PRIMS, ast_key, walk_typerefs
from .substitute import _native_backing


@dataclasses.dataclass(frozen=True)
class CollectResult:
    """What the walk found, and what it could not follow.

    `unresolved` is not diagnostic decoration. A collector that silently drops an
    edge it cannot follow reports a smaller set with the same confidence as a
    complete one, and nothing downstream can tell the two apart.
    """

    keys: tuple[str, ...]  # ground instantiation keys, sorted
    items: tuple[tuple[str, tuple], ...]  # (template name, TypeRef args) — the
    # STRUCTURED form `facts.instantiations`
    # needs; a key is a string and cannot be
    # resolved back into a TypeId/ResolvedType
    reached: tuple[tuple[str, str], ...]  # (class, member) actually walked
    constructed: tuple[str, ...]  # classes reached by a CREATE edge
    unresolved: tuple[str, ...]  # edges the walk could not follow
    cross_module: tuple[str, ...]  # deferred to §7, NOT failures
    roots: tuple[str, ...]  # where the walk started, and why
    uses: tuple = ()  # parallel to `items`: the TypeRef that required each


def _type_params_of(program) -> set:
    out = set()
    for c in getattr(program, "classes", ()) or ():
        for p in getattr(c, "type_params", ()) or ():
            out.add(p if isinstance(p, str) else getattr(p, "name", str(p)))
    return out


def _is_ground(k: str, tparams: set) -> bool:
    """A key naming an unbound type parameter is the TEMPLATE, not a use of it."""
    return not any(f"NOM({p})" in k or f"NOM({p}@" in k for p in tparams)


def _keys_in(node, declared_in: dict, tparams: set, items: list | None = None) -> set:
    """Every ground instantiation key mentioned by `node`'s TypeRefs.

    When `items` is given, also records the STRUCTURED (name, args) form for any
    parametric nominal — `facts.instantiations` is typed
    `Instantiation(template: TypeId, args: tuple[ResolvedType, ...])`, and a
    string key cannot be resolved back into either. Recording both here keeps the
    two views derived from one walk, so they cannot disagree about what was
    found.
    """
    refs: list = []
    walk_typerefs(node, refs)
    # A variadic `T...` parameter receives build_ir's packed `T[]` (IrArrayLit): a
    # `NativeArray[T]` use like any other.
    params: list = []
    _nodes_of(node, ast.Param, params)
    refs += [
        ast.TypeRef(
            name=p.type.name,
            params=list(p.type.params or []),
            namespace=p.type.namespace,
            is_array=True,
        )
        for p in params
        if getattr(p, "variadic", False) and p.type is not None
    ]
    out = set()
    for t in refs:
        # A bare nominal or primitive is not an instantiation; a parametric or
        # shaped one is. Same selection the parity experiment uses, so the two
        # measure the same population.
        if not (
            getattr(t, "params", None)
            or getattr(t, "is_array", False)
            or getattr(t, "fixed_dims", None)
            or getattr(t, "is_ndarray", False)
        ):
            continue
        k = ast_key(t, declared_in)
        if _is_ground(k, tparams):
            out.add(k)
            if items is not None and (getattr(t, "params", None) or ()):
                items.append((t.name, tuple(t.params), t))  # the use: `instantiated_from`
        _nb = _native_backing(t) if items is not None else None
        if items is not None and _nb is not None:
            # A native array IS its backing instance (§19.2) — the same rule the
            # fixpoint applies to an instance's body (substitute._parametric_refs).
            _tname, elem = _nb
            if _is_ground(ast_key(elem, declared_in), tparams):
                items.append((_tname, (elem,), t))
    return out


def _nodes_of(node, want, out: list, depth: int = 0, seen: set | None = None) -> None:
    """Every `want`-typed node under `node`. Reflective, so a new expression
    shape is traversed without an edit here."""
    seen = seen if seen is not None else set()
    if node is None or isinstance(node, (str, bytes, int, float, bool)):
        return
    if id(node) in seen or depth > 90:
        return
    if isinstance(node, want):
        out.append(node)
    if isinstance(node, (list, tuple, set, frozenset)):
        for x in node:
            _nodes_of(x, want, out, depth + 1, seen)
        return
    if _is_dataclass(node) and not isinstance(node, type):
        seen.add(id(node))
        for f in _fields_of(node):
            _nodes_of(getattr(node, f.name, None), want, out, depth + 1, seen)


def _receiver_class(call, expr_types: dict) -> str | None:
    """The class a call's RECEIVER belongs to, from `program.expr_types`.

    Keyed on the receiver rather than on the callee's owner: §6.2 is explicit
    that `callee.owner` is the arg-less TypeId, so keying there merges
    `Holder[int32]` with `Holder[int64]` — the two instantiations this pass
    exists to tell apart.
    """
    obj = getattr(call, "obj", None)
    if obj is None:
        return None
    t = (expr_types or {}).get(getattr(obj, "nid", None))
    if t is None:
        return None
    name = getattr(t, "name", None)
    return name if name and name not in PRIMS else None


def collect(
    program, *, entry_class: str = "Main", entry_method: str = "start", reachable_only: bool = False
) -> CollectResult:
    """Ground instantiations reachable from `program`'s roots.

    ROOTS. An executable's root is its entry point. A LIBRARY has none — the
    kernel declares `Array` and `Dictionary` and defines no `Main` — so its roots
    are every externally visible member, because a consumer may call any of them.
    That is the conservative choice and it is the required direction: over-
    collecting costs dead work, while under-collecting means an instantiation the
    program uses is never generated. §6.2 says "walk from roots" without naming
    them for the library case; this is the reading, stated rather than assumed.
    """
    declared_in = dict(getattr(getattr(program, "symbols", None), "declared_in", {}) or {})
    expr_types = getattr(program, "expr_types", None) or {}
    tparams = _type_params_of(program)
    by_name = {c.name: c for c in (getattr(program, "classes", ()) or ())}

    keys: set = set()
    items: list = []
    reached: set = set()
    walked: set = set()  # (class, slot) of every member walked — see the walk
    constructed: set = set()
    unresolved: set = set()
    cross: set = set()
    work: list = []

    def members_of(c):
        """(name, member, slot). `slot` is the member's POSITION in its class —
        unique where the name is not: every INIT is named "INIT", and methods can
        share a name. The walk de-duplicates on it (gh #302)."""
        for init in [c.init] if getattr(c, "init", None) else []:
            yield "INIT", init, "init"
        for k, extra in enumerate(getattr(c, "extra_inits", ()) or ()):
            yield "INIT", extra, f"init+{k + 1}"
        for k, m in enumerate(getattr(c, "methods", ()) or ()):
            yield getattr(m, "name", "?"), m, f"method#{k}"

    symbols = getattr(program, "symbols", None)

    def _record_dependency_signature(
        owner: str, method: str | None, namespace: str | None = None
    ) -> None:
        """Record the ground uses a dependency class's `method` signature spells
        (`INIT` for its constructors); `namespace` is the class's module qualifier
        when it was named qualified (Phase 8 of 11, step 6b)."""
        if symbols is None or not method:
            return
        dep = symbols.lookup_class((owner, namespace) if namespace else owner)
        if dep is None:
            return
        dep_tparams = tparams | set(getattr(dep, "type_params", None) or ())
        members = list(getattr(dep, "methods", ()) or ())
        if method == "INIT":
            members = ([dep.init] if getattr(dep, "init", None) else []) + list(
                getattr(dep, "extra_inits", ()) or ()
            )
        for m in members:
            if method != "INIT" and getattr(m, "name", None) != method:
                continue
            sig = [getattr(m, "return_type", None)]
            sig += [getattr(r, "type", None) for r in (getattr(m, "extra_returns", None) or ())]
            sig += [getattr(p, "type", None) for p in (getattr(m, "params", None) or ())]
            # A generic METHOD's own parameters are not ground either (`Mda.row[T]`
            # returns `Column[T]`, mda/tests flag-on): its instance is §11's to make.
            m_tparams = dep_tparams | set(getattr(m, "type_params", None) or ())
            for t in sig:
                if t is not None:
                    keys.update(_keys_in(t, declared_in, m_tparams, items))

    def construct(cname: str, namespace: str | None = None) -> None:
        """A CREATE makes the class live: its INITs run and its FIELDS are stored.
        `namespace` is the target's module qualifier, stored apart; a target
        qualified by another module is that module's class, never a local one."""
        local_module = getattr(symbols, "current_module", None) if symbols is not None else None
        c = by_name.get(cname) if namespace in (None, local_module) else None
        if c is None:
            # A DEPENDENCY'S class, not a failure. §6 is the same-module path; a
            # dep's body is §7's to expand, and the call arm below already
            # `continue`s on exactly this condition. Counting it as unresolved
            # would cry wolf on every `CREATE Array[int32]` in the corpus and
            # bury the edges that ARE genuinely unfollowable. The instantiation
            # KEY is still collected from the member's TypeRefs — what is
            # deferred is walking into the callee, not recording the use.
            spelled = f"{namespace}::{cname}" if namespace else cname  # for the report only
            cross.add(f"CREATE {spelled} (declared in a dependency)")
            _record_dependency_signature(cname, "INIT", namespace)  # its INIT params, as seen
            return
        if cname in constructed:
            return
        constructed.add(cname)
        for f in getattr(c, "fields", ()) or ():
            keys.update(_keys_in(getattr(f, "type", None), declared_in, tparams, items))
        for mname, m, slot in members_of(c):
            if mname == "INIT":
                work.append((cname, mname, m, slot))

    # ── roots ────────────────────────────────────────────────────────────────
    # EVERY MEMBER OF EVERY AUTHORED CLASS (Brian, 2026-10-14: "root authored, prune
    # later"; changes §6.2's entry-point roots). Every authored member is analyzed and
    # EMITTED whether `Main` reaches it or not, so a use in an unreached method names
    # a type the emitted C++ must have. The §7 census found 262 such uses with no
    # instance (an uncalled `mkArr() RETURNS Array[String]`). Template bodies are
    # still reached only through their instances. `reachable_only=True` keeps the
    # former entry-point walk, so the census can count the instances only dead
    # members need — the number Phase 7 decides pruning on.
    ent = by_name.get(entry_class)
    if reachable_only and ent is not None:
        roots = (f"{entry_class}.{entry_method} (+INIT)",)
        construct(entry_class)
        for mname, m, slot in members_of(ent):
            if mname == entry_method:
                work.append((entry_class, mname, m, slot))
    elif reachable_only:
        roots = ("library: every externally visible member",)
        for cname, c in by_name.items():
            if getattr(c, "is_internal", False):
                continue
            construct(cname)
            for mname, m, slot in members_of(c):
                if getattr(m, "is_private", False) or getattr(m, "is_internal", False):
                    continue
                work.append((cname, mname, m, slot))
    else:
        roots = ("every authored member",)
        for cname, c in by_name.items():
            if getattr(c, "type_params", None):
                continue  # reached through its instances
            construct(cname)
            for mname, m, slot in members_of(c):
                work.append((cname, mname, m, slot))

    # ── edges (§6.6, R9) ──────────────────────────────────────────────────────
    # An IMPLEMENTS/EXTENDS edge naming a ground parametric interface or class is
    # a use, whether or not anything constructs the class: run 2 checks EVERY
    # declaration's conformance, against the instance its edge names. A template's
    # own edges (`Box[T] IMPLEMENTS Ranked[Box[T]]`) are not ground; the fixpoint
    # reaches them through each instance.
    for decl in list(getattr(program, "classes", ()) or ()) + list(
        getattr(program, "interfaces", ()) or ()
    ):
        if getattr(decl, "type_params", None):
            continue
        edges = list(getattr(decl, "implements_refs", None) or ())
        edges += [getattr(decl, "extends_ref", None)] if isinstance(decl, ast.ClassDecl) else []
        edges += (
            list(getattr(decl, "extends_refs", None) or ())
            if isinstance(decl, ast.InterfaceDecl)
            else []
        )
        for edge in edges:
            if edge is not None and getattr(edge, "params", None):
                keys.update(_keys_in(edge, declared_in, tparams, items))

    # ── STRUCT fields ────────────────────────────────────────────────────────
    # A STRUCT has no members to walk, but its `T[]` field IS `NativeArray[T]`
    # (§19.2), and the emitted struct holds that instance by value.
    for sd in getattr(program, "structs", None) or ():
        if getattr(sd, "type_params", None):
            continue
        for f in getattr(sd, "fields", ()) or ():
            keys.update(_keys_in(getattr(f, "type", None), declared_in, tparams, items))

    # ── compiler-introduced uses (gh #438) ───────────────────────────────────
    # A FOREIGN Dictionary return is marshalled into the class the analyzer
    # stamped (`foreign_marshal`); no source line names it.
    for fd in getattr(program, "foreigns", None) or ():
        impl = getattr(fd, "marshal_impl", None)
        if impl is not None:
            keys.update(_keys_in(impl, declared_in, tparams, items))

    # ── the walk ─────────────────────────────────────────────────────────────
    while work:
        cname, mname, member, slot = work.pop()
        # De-duplicate on the member's SLOT, not on its name. Every INIT — the primary
        # one and each of `extra_inits` — is yielded as "INIT", so keying on
        # (class, name) walked whichever INIT the stack popped first and dropped
        # the rest as already reached. `DataValueFrame` has two: the full INIT
        # used by clone() was walked, and the primary one holding
        # `CREATE ChainedHashDictionary[…]` never was (gh #302). Overloads
        # sharing a method name were exposed the same way.
        if (cname, slot) in walked:
            continue
        walked.add((cname, slot))
        reached.add((cname, mname))

        # every type this member mentions is live here
        keys.update(_keys_in(member, declared_in, tparams, items))

        # edge 2 — construction. Its own node, and the one the prototype missed.
        creates: list = []
        _nodes_of(member, ast.CreateExpr, creates)
        for cx in creates:
            cn = getattr(cx, "class_name", "") or ""
            class_namespace = getattr(cx, "class_namespace", None)  # stored apart (Phase 8 step 4)
            # `CREATE Foo[A, B](…)` names its instantiation ON THE CREATE — the
            # arguments sit in `type_args`, the class in a bare string — and on
            # no TypeRef. When the slot it lands in is typed by an INTERFACE
            # (`.entries := CREATE ChainedHashDictionary[String, DataValue,
            # DefaultHasher[String]]()` into a `Dictionary[…]` field), no
            # declaration spells `Foo[A, B]` either, so the member walk above
            # never sees it and the instantiation was silently dropped (gh #302).
            # Rebuild the TypeRef the CREATE denotes and record it like any other.
            targs = list(getattr(cx, "type_args", None) or ())
            if cn and targs:
                created = ast.TypeRef(name=cn, params=targs, namespace=class_namespace)
                keys.update(_keys_in(created, declared_in, tparams, items))
            construct(cn, class_namespace if cn else None)

        # A runtime type test (`WHEN c IS LinkedList[String]`) spells its type as a
        # string and an argument list, like a CREATE: rebuild the TypeRef it denotes.
        whens: list = []
        _nodes_of(member, ast.WhenImplementsStmt, whens)
        for w in whens:
            wargs = list(getattr(w, "interface_type_args", None) or ())
            if wargs and getattr(w, "interface_name", None):
                tested = ast.TypeRef(
                    name=w.interface_name, params=wargs, namespace=w.interface_name_namespace
                )
                keys.update(_keys_in(tested, declared_in, tparams, items))

        # edge 1 — call, keyed on the RECEIVER
        calls: list = []
        _nodes_of(member, ast.MethodCallExpr, calls)
        for call in calls:
            owner = _receiver_class(call, expr_types)
            if owner is None:
                obj = getattr(call, "obj", None)
                if obj is not None and getattr(obj, "nid", None) not in expr_types:
                    unresolved.add(
                        f"{cname}.{mname}: call to '{getattr(call, 'method', '?')}' "
                        f"— receiver type not in program.expr_types"
                    )
                continue
            tgt = by_name.get(owner)
            if tgt is None:
                cross.add(f"call {owner}.{getattr(call, 'method', '?')} (declared in a dependency)")
                # The dependency's BODY is not this module's to expand, but its
                # SIGNATURE is what this module sees: `iv->iterator()` returns the
                # kernel's `ValueIterator OF binary`, and this module needs that
                # instance to name the result (bufferSmoke, flag-on). Record the
                # ground uses the called method's signature spells.
                _record_dependency_signature(owner, getattr(call, "method", None))
                continue  # a dependency's class: not this module's to expand
            construct(owner)
            want = getattr(call, "method", None)
            for tmname, tm, tslot in members_of(tgt):
                if tmname == want:
                    work.append((owner, tmname, tm, tslot))

    # dedup structurally, preserving first-seen order
    seen_i: set = set()
    uniq: list = []
    uses: list = []
    for nm, args, use in items:
        sig = (nm, tuple(ast_key(a, declared_in) for a in args))
        if sig in seen_i:
            continue
        seen_i.add(sig)
        uniq.append((nm, args))
        uses.append(use)

    return CollectResult(
        keys=tuple(sorted(keys)),
        items=tuple(uniq),
        uses=tuple(uses),
        reached=tuple(sorted(reached)),
        constructed=tuple(sorted(constructed)),
        unresolved=tuple(sorted(unresolved)),
        cross_module=tuple(sorted(cross)),
        roots=roots,
    )


def collect_for_lowering(program):
    """`collect(program)` for the lowering stage: the result, or the exception the
    collector raised. The driver runs this just before lowering and hands the
    outcome to `build_ir`'s facts as data, so a failure stays VISIBLE there as
    "not computed" rather than as an empty catalog (compiler stage restructure,
    Phase 6 of 11; until then build_ir imported and ran `collect` itself)."""
    try:
        return collect(program)
    except Exception as exc:  # noqa: BLE001 — the facts record it as NOT COMPUTED
        return exc
