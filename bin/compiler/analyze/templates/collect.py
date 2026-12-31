# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/collect.py — the reachability walk.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.collect
#
# WHAT THIS PRODUCES. The set of GROUND instantiations a program actually
# reaches — the monomorphizer's work-list seed, and `facts.instantiations`'s
# producer. Per-class granularity in v1: an item is (template, key).
#
# REACHABILITY, NOT A SYNTACTIC SWEEP. `analyze/facts.py`'s
# `_instantiation_catalog` was rejected partly for a measured 3x dead-instantiation margin —
# 3 syntactic uses against 1 reachable, the dead two being a never-constructed
# class and a never-called method. A sweep is a sound UPPER BOUND and useful as a
# cross-check; it is not the set to generate code for.
#
# THREE EDGE KINDS, NOT ONE. The prototype followed only call edges and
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
    cross_module: tuple[str, ...]  # deferred to the cross-module path, NOT failures
    roots: tuple[str, ...]  # where the walk started, and why
    uses: tuple = ()  # parallel to `items`: the TypeRef that required each


def _type_params_of(program) -> set:
    """Does:    collects the type-parameter names of every class the program declares.
    When:    collect, before the walk, to tell a template from a use of it.
    Expects: program: the analyzed Program.
    Returns: the names, a parameter given as a string kept as is; empty when no class is
             parametric.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = set()
    for c in getattr(program, "classes", ()) or ():
        for p in getattr(c, "type_params", ()) or ():
            out.add(p if isinstance(p, str) else getattr(p, "name", str(p)))
    return out


def _is_ground(k: str, tparams: set) -> bool:
    """Does:    tests whether an instantiation key names no unbound type parameter.
    When:    _keys_in, before recording a key or a native array's element.
    Expects: k: an instantiation key from ast_key. tparams: the type-parameter names in
             scope.
    Returns: False when the key contains `NOM(<p>)` or `NOM(<p>@` for a parameter in
             `tparams`: that key is the TEMPLATE, not a use of it. True otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return not any(f"NOM({p})" in k or f"NOM({p}@" in k for p in tparams)


def _keys_in(node, declared_in: dict, tparams: set, items: list | None = None) -> set:
    """Does:    collects every ground instantiation key mentioned by a node's TypeRefs.
    When:    collect, for each walked member, constructed class's fields, edge, STRUCT
             field, FOREIGN marshal class, CREATE and WHEN test;
             collect._record_dependency_signature.
    Expects: node: any AST node or TypeRef. declared_in: the symbol tables' {bare name:
             declaring module}. tparams: the type-parameter names that are not
             ground here. items: the list of structured uses to append to, or None.
    Returns: the ground keys of every parametric or shaped type (parameters, an array,
             fixed dimensions or an N-D array); a bare nominal or primitive is no
             instantiation. A variadic `T...` parameter counts as the packed `T[]`
             build_ir gives it.
    Mutates: items, when given: (name, args, the TypeRef used) for each ground
             parametric type, and (backing template, (element,), the TypeRef) for a
             native array whose element is ground, since a native array IS its backing
             instance.
    Fails:   never.
    Errors:  never.

    Recording the structured form beside the key keeps the two views derived from one
    walk, so they cannot disagree about what was found: `facts.instantiations` is typed
    `Instantiation(template: TypeId, args: tuple[ResolvedType, ...])`, and a string key
    cannot be resolved back into either.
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
            # A native array IS its backing instance — the same rule the
            # fixpoint applies to an instance's body (substitute._parametric_refs).
            _tname, elem = _nb
            if _is_ground(ast_key(elem, declared_in), tparams):
                items.append((_tname, (elem,), t))
    return out


def _nodes_of(node, want, out: list, depth: int = 0, seen: set | None = None) -> None:
    """Does:    collects every node of the wanted type under a node.
    When:    _keys_in, for variadic parameters; collect, for each member's CREATEs, WHEN
             tests and method calls; itself, descending.
    Expects: node: any AST node, list, tuple or set. want: a node class, or a tuple of
             them. out: the list to append to. depth: the recursion depth. seen: the
             ids of dataclasses already walked, or None.
    Returns: nothing.
    Mutates: out, gaining each match in walk order; seen.
    Fails:   stops descending below depth 90, quietly.
    Errors:  never.

    Reflective over dataclass fields, so a new expression shape is traversed without an
    edit here.
    """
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
    """Does:    finds the class a method call's RECEIVER belongs to.
    When:    collect, on each method call of a walked member.
    Expects: call: a MethodCallExpr. expr_types: `program.expr_types`, {nid: type}.
    Returns: the receiver type's name.
    Mutates: nothing.
    Fails:   returns None for a call with no receiver, a receiver whose type is not in
             `expr_types`, or a primitive receiver.
    Errors:  never.

    Keyed on the receiver rather than on the callee's owner, because
    `callee.owner` is the arg-less TypeId, so keying there merges `Holder[int32]` with
    `Holder[int64]`, the two instantiations this pass exists to tell apart.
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
    """Does:    walks a program for the ground template instantiations it uses.
    When:    collect_for_lowering; templates/shadow's collect_template_uses and
             substitute_templates (with reachable_only=True); tests.
    Expects: program: the analyzed Program, with `symbols` and `expr_types`.
             entry_class, entry_method: the entry point, read only with
             reachable_only. reachable_only: True for the former entry-point walk.
    Returns: a CollectResult: the sorted keys, the structured items (deduplicated by
             name and argument keys, first seen kept) with their parallel uses, the
             (class, member) pairs walked, the classes constructed, the edges it could
             not follow, the dependency edges deferred to the cross-module path, and the roots.
    Mutates: nothing; the program is only read.
    Fails:   a call whose receiver type is unknown is recorded in `unresolved`, never
             dropped; a call or CREATE into a dependency is recorded in `cross_module`,
             with its signature's uses collected.
    Errors:  none of its own; an error from a helper propagates.

    ROOTS. By default every member of every authored non-template class ("root authored,
    prune later"): each one is emitted whether `Main`
    reaches it or not. With reachable_only, an executable's root is its entry point,
    and a LIBRARY has none (the kernel declares `Array` and `Dictionary` and defines no
    `Main`), so its roots are every externally visible member, because a consumer may
    call any of them. That is the conservative choice and it is the required direction:
    over-collecting costs dead work, while under-collecting means an instantiation the
    program uses is never generated. Nothing else names a library's roots;
    this is the reading, stated rather than assumed.

    EDGES. A call keyed on its receiver, a CREATE (its own node), the fields of a
    constructed class, ground IMPLEMENTS/EXTENDS edges, STRUCT fields, FOREIGN marshal
    classes, and the type a CREATE or WHEN test spells.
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
        """Does:    yields the executable members of a class, each with its slot.
        When:    collect.construct, the roots, and the call arm of the walk.
        Expects: c: a ClassDecl.
        Returns: a generator of (name, member, slot): the primary INIT as ("INIT", init,
                 "init"), each extra INIT as ("INIT", extra, "init+<k>"), each METHOD as
                 (its name, method, "method#<k>").
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        `slot` is the member's POSITION in its class, unique where the name is not: every
        INIT is named "INIT", and methods can share a name. The walk de-duplicates on it.
        """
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
        """Does:    records the ground uses spelled by a
                 dependency class's method signature.
        When:    collect.construct, for a CREATE of a dependency's class; the call arm of
                 collect, for a call into one.
        Expects: owner: the class name. method: the method name, `INIT` for its
                 constructors, or None. namespace: the class's module qualifier when it was
                 named qualified, or None.
        Returns: nothing.
        Mutates: the walk's keys and items, from the return, extra-return and parameter
                 types of every member of that name.
        Fails:   does nothing with no symbol tables, no method, or a class it cannot find.
        Errors:  never.

        A generic METHOD's own type parameters are not ground either (`Mda.row[T]` returns
        `Column[T]`, mda/tests flag-on): generic-method instantiation makes its instance.
        """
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
            # returns `Column[T]`, mda/tests flag-on): generic-method instantiation makes it.
            m_tparams = dep_tparams | set(getattr(m, "type_params", None) or ())
            for t in sig:
                if t is not None:
                    keys.update(_keys_in(t, declared_in, m_tparams, items))

    def construct(cname: str, namespace: str | None = None) -> None:
        """Does:    makes a CREATEd class live: queues its INITs and records its
                 field types.
        When:    the roots of collect, and its walk, for each CREATE and each local call
                 receiver.
        Expects: cname: the class name. namespace: the CREATE target's module qualifier,
                 stored apart, or None.
        Returns: nothing.
        Mutates: the walk's constructed, keys, items and work list; for a dependency's
                 class, cross_module, plus the keys and items of its INIT signatures.
        Fails:   a class already constructed is skipped.
        Errors:  never.

        A target qualified by another module is that module's class, never a local one. A
        dependency's class is not a failure: the cross-module path expands its body, so
        counting it as unresolved would cry wolf on every `CREATE Array[int32]` in the corpus.
        """
        local_module = getattr(symbols, "current_module", None) if symbols is not None else None
        c = by_name.get(cname) if namespace in (None, local_module) else None
        if c is None:
            # A DEPENDENCY'S class, not a failure. This is the same-module path; a
            # dep's body is the cross-module path's to expand, and the call arm below already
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
    # EVERY MEMBER OF EVERY AUTHORED CLASS ("root authored, prune later", not
    # entry-point roots). Every authored member is analyzed and
    # EMITTED whether `Main` reaches it or not, so a use in an unreached method names
    # a type the emitted C++ must have. A census found 262 such uses with no
    # instance (an uncalled `mkArr() RETURNS Array[String]`). Template bodies are
    # still reached only through their instances. `reachable_only=True` keeps the
    # former entry-point walk, so the census can count the instances only dead
    # members need — the number a pruning decision rests on.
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

    # ── edges ─────────────────────────────────────────────────────────────────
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
    # A STRUCT has no members to walk, but its `T[]` field IS `NativeArray[T]`,
    # and the emitted struct holds that instance by value.
    for sd in getattr(program, "structs", None) or ():
        if getattr(sd, "type_params", None):
            continue
        for f in getattr(sd, "fields", ()) or ():
            keys.update(_keys_in(getattr(f, "type", None), declared_in, tparams, items))

    # DEAD-CANDIDATE 2026-12-12 — a FOREIGN Dictionary return is expanded into ordinary
    # statements by analyze/foreign_marshal.py (I.N(h.xi)), so `marshal_impl` is never
    # stamped; remove after a clean full-suite run.
    # # ── compiler-introduced uses ───────────────────────────────────
    # # A FOREIGN Dictionary return is marshalled into the class the analyzer
    # # stamped (`foreign_marshal`); no source line names it.
    # for fd in getattr(program, "foreigns", None) or ():
    #     impl = getattr(fd, "marshal_impl", None)
    #     if impl is not None:
    #         keys.update(_keys_in(impl, declared_in, tparams, items))

    # ── the walk ─────────────────────────────────────────────────────────────
    while work:
        cname, mname, member, slot = work.pop()
        # De-duplicate on the member's SLOT, not on its name. Every INIT — the primary
        # one and each of `extra_inits` — is yielded as "INIT", so keying on
        # (class, name) walked whichever INIT the stack popped first and dropped
        # the rest as already reached. `DataValueFrame` has two: the full INIT
        # used by clone() was walked, and the primary one holding
        # `CREATE ChainedHashDictionary[…]` never was. Overloads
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
            class_namespace = getattr(cx, "class_namespace", None)  # stored apart
            # `CREATE Foo[A, B](…)` names its instantiation ON THE CREATE — the
            # arguments sit in `type_args`, the class in a bare string — and on
            # no TypeRef. When the slot it lands in is typed by an INTERFACE
            # (`.entries := CREATE ChainedHashDictionary[String, DataValue,
            # DefaultHasher[String]]()` into a `Dictionary[…]` field), no
            # declaration spells `Foo[A, B]` either, so the member walk above
            # never sees it and the instantiation was silently dropped.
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
    """Does:    runs collect for the lowering stage, returning the exception if it raises.
    When:    driver/lowering_sequence.lower_and_verify, just before lowering; tests.
    Expects: program: the analyzed Program.
    Returns: the CollectResult, or the exception collect raised.
    Mutates: nothing.
    Fails:   returns the exception instead of raising it.
    Errors:  never.

    The driver hands the outcome to `build_ir`'s facts as data, so a failure stays
    VISIBLE there as "not computed" rather than as an empty catalog; build_ir never
    imports or runs `collect` itself.
    """
    try:
        return collect(program)
    except Exception as exc:  # noqa: BLE001 — the facts record it as NOT COMPUTED
        return exc
