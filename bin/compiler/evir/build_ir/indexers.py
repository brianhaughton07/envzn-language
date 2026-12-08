# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/indexers.py — Pre-pass catalog builders: class constants/fields/methods, operator overloads, override sets, conversion registry, foreign binds/constants.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations


from .facts_build import _conv_fn_name, _ev_method_sig
from .support import _OP_METHOD_NAMES, _extends_parents
from compiler.common.type_resolution import resolve_typeref
from compiler.common.supertype_edges import (
    class_parent_ref,
    class_interface_refs,
    interface_parent_refs,
    qualified_edge_name,
)


def _index_class_constants(program, dep_programs, universe) -> dict:
    """{class_name: {const_name: ResolvedType}} for every CONSTANT field (this
    program + deps). The universe leaves ClassInfo.constants empty (46a scope),
    so the `Class.CONST` → `Class::CONST` desugar reads this index instead."""
    idx: dict = {}
    progs = [program]
    progs += list(dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ()))
    for prog in progs:
        for c in getattr(prog, "classes", None) or []:
            consts = {}
            for f in getattr(c, "fields", None) or []:
                if getattr(f, "is_constant", False) and getattr(f, "type", None) is not None:
                    consts[f.name] = resolve_typeref(f.type, universe)
            if consts:
                idx.setdefault(c.name, {}).update(consts)
    return idx


def _index_class_foreign_constants(program, dep_programs) -> dict:
    """{class_name: {const_name}} for every FOREIGN BIND CONSTANT declared
    INSIDE a NAMESPACE body (program + deps). A `Namespace.NAME` read of one
    lowers to the bare `_ev_fbc_<NAME>` symbol, never `Namespace::NAME`."""
    index: dict = {}
    programs = [program]
    programs += list(
        dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ())
    )
    for prog in programs:
        for cls in getattr(prog, "classes", None) or []:
            bound_names = {
                f.name
                for f in (getattr(cls, "fields", None) or [])
                if getattr(f, "is_foreign_bind", False)
            }
            if bound_names:
                index.setdefault(cls.name, set()).update(bound_names)
    return index


def _index_class_fields(program, dep_programs, universe) -> dict:
    """{class_name: {field_name: ResolvedType}} for every (non-constant) field,
    program + deps — build_ir's fallback for a FieldAccess the analyzer left
    untyped (`recv.field` → the field's declared type)."""
    idx: dict = {}
    progs = [program]
    progs += list(dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ()))

    def _add(name, decl):
        fields = {}
        for f in getattr(decl, "fields", None) or []:
            if not getattr(f, "is_constant", False) and getattr(f, "type", None) is not None:
                fields[f.name] = resolve_typeref(f.type, universe)
        if fields:
            idx.setdefault(name, {}).update(fields)

    for prog in progs:
        for c in getattr(prog, "classes", None) or []:
            _add(c.name, c)
        # Structs (top-level + class-nested) carry fields too — `info.nextState`
        # on a `FirstUnitInfo` struct value reaches build_ir's FieldAccess
        # fallback. Index them the same way so the field type resolves.
        for st in getattr(prog, "structs", None) or []:
            _add(st.name, st)
        # UNIONs carry typed arms too — a value-class field of union type reaches
        # the FieldAccess fallback for `recv.union_field.arm` (e.g. `.store.i` in
        # Number). Index their fields like structs so the arm type resolves.
        for un in getattr(prog, "unions", None) or []:
            _add(un.name, un)
        sym = getattr(prog, "symbols", None)
        for _cls, _nested in (getattr(sym, "class_nested_structs", {}) or {}).items():
            for _sname, _sdecl in (_nested or {}).items():
                _add(_sname, _sdecl)
    return idx


def _index_foreign_type_fields(program, dep_programs, universe) -> dict:
    """{foreign_handle_name: {field_name: ResolvedType}} for every
    `FOREIGN_TYPE BIND (struct X) Name { fields }` typed handle (Bug #204).

    build_ir's structural fallback for a `handle.field` read the analyzer never
    typed — notably a node SYNTHESIZED by FINAL-method inlining (a copied,
    restamped FieldAccess whose nid is absent from the analyzer's type stash).
    The Envzn field name IS the bound C member; its declared type is resolved
    through the universe, so a field that is itself a foreign handle
    (`AddrInfo.ai_next: AddrInfo`) resolves FOREIGN_CONCRETE."""
    idx: dict = {}
    progs = [program]
    progs += list(dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ()))
    for prog in progs:
        for ftb in getattr(prog, "foreign_type_binds", None) or []:
            fields = {
                f.name: resolve_typeref(f.type, universe)
                for f in (getattr(ftb, "fields", None) or [])
                if getattr(f, "type", None) is not None
            }
            if fields:
                idx.setdefault(ftb.name, {}).update(fields)
    return idx


def _build_conv_registry(program, dep_programs, universe=None) -> dict:
    """{(src_token, tgt_token): {ns, fn, module, fallible}} for every declared AS/INTO
    conversion operator (this program + deps). Port of bin's
    _build_conversion_registry (emit/emitter.py:8471)."""
    from compiler.common.conversions import conversion_type_token

    reg: dict = {}
    progs = [program]
    progs += list(dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ()))
    for prog in progs:
        for conv in getattr(prog, "conversions", None) or []:
            for op in conv.operators:
                src = conversion_type_token(
                    getattr(op.from_param.type, "name", None),
                    getattr(op.from_param.type, "is_array", False),
                )
                tgt = conversion_type_token(
                    getattr(op.return_type, "name", None),
                    getattr(op.return_type, "is_array", False),
                )
                if src and tgt:
                    reg[(src, tgt)] = {
                        "ns": conv.name,
                        "fn": _conv_fn_name(op),
                        # the module DECLARING the host, from the
                        # host's minted TypeId: the source the
                        # definition's `IrConversionOp.module` reads,
                        # so a call and its definition agree. The
                        # program's `module_name` is unset in a kernel
                        # build, which left all 198 kernel calls ''.
                        "module": (
                            (universe.type_id(conv.name).module if universe is not None else None)
                            or getattr(prog, "module_name", None)
                            or ""
                        ),
                        "fallible": getattr(op, "return_is_pipe", False),
                    }
    return reg


# DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a) — `_parent_of` reads the parent's
# name from its edge ref, so nothing strips a fused EXTENDS spelling any more;
# remove after a clean full-suite run.
# def _bare_parent(n) -> str:
#     """`Array<T>` / `Array[T]` -> `Array`, `None` -> `""`.
#
#     The parser keeps a generic parent's argument list attached; every class table
#     in this module is keyed on the bare declared name.
#     """
#     return str(n).split("<", 1)[0].split("[", 1)[0].strip() if n else ""


def _parent_of(decl) -> str:
    """`decl`'s EXTENDS target as a class-table key, read from its edge ref: the
    name without arguments, except an edge RETARGET pointed at a template instance,
    whose full name IS its key (#76 §6.4); `""` when it declares none."""
    parent = class_parent_ref(decl)
    return qualified_edge_name(parent) if parent is not None else ""


def _compute_override_sets(program, dep_programs) -> dict:
    """{class_name: set_of_signature_keys} — the methods that override an
    interface (walking its EXTENDS chain with type-param substitution) or the
    EXTENDS parent. Faithful port of emit/emitter.py:772-851. NOTE: the sibling
    `_iface_override_const_ref_params` (generic-interface params that must emit
    `const T&` at the class-side override) is deferred — it rides with param
    lowering (gap #2); a class implementing a *generic* interface surfaces there
    first."""
    iface_by_name: dict = {}
    classes_by_name: dict = {}
    for i in getattr(program, "interfaces", None) or []:
        iface_by_name.setdefault(i.name, i)
    for c in getattr(program, "classes", None) or []:
        classes_by_name.setdefault(c.name, c)
    _deps = dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ())
    for dp in _deps:
        for i in getattr(dp, "interfaces", None) or []:
            iface_by_name.setdefault(i.name, i)
        for c in getattr(dp, "classes", None) or []:
            classes_by_name.setdefault(c.name, c)

    def _iface_chain_with_subst(reference) -> list:
        """Every interface reachable from the edge ref `reference` through EXTENDS,
        each paired with the type-param substitution that applies ON ITS OWN BRANCH.

        A WORKLIST of `(cursor, incoming)` pairs since 2026-09-14, not a single
        cursor: an interface may EXTENDS several parents (I.K.ii(a)), and the
        substitution map is per-branch — `Tagged EXTENDS Countable OF int32,
        Named OF String` threads a different map down each. Carrying one
        `incoming` variable across a multi-parent walk would apply the first
        branch's bindings to the second.

        This feeds the `is_override` set, which is why the arity matters at emit
        and not only in the analyzer: a method inherited from the SECOND parent
        that the walk never reached emitted without `override`, and clang said
        so (`-Winconsistent-missing-override`) while still compiling — a warning
        in generated code nobody reads.
        """
        out: list = []
        visited: set = set()
        work: list = [(reference, None)]
        while work:
            cursor, incoming = work.pop(0)
            bare = qualified_edge_name(cursor)  # an instance keeps its whole name
            if bare in visited:
                continue  # diamond — one contract, indexed once
            visited.add(bare)
            iface = iface_by_name.get(bare)
            if iface is None:
                continue
            # The edge's arguments from its ref's `params`, each by its head —
            # never split out of the fused `Equatable<Dictionary<K, V, H>>`, whose
            # naive comma split once shredded a nested argument into three.
            raw_args: list = [qualified_edge_name(argument) for argument in (cursor.params or [])]
            if incoming:
                raw_args = [incoming.get(a, a) for a in raw_args]
            # BARE HEADS, the same rule `oop_diagnostics._iface_contract` states
            # for the analyzer side: a method parameter's `TypeRef.name` IS the
            # bare head (`OrderedArray[T] other` -> "OrderedArray"; the arguments
            # live in `.params`), so a substitution that keeps the tail compares
            # "OrderedArray<T>" against "OrderedArray" and the override signature
            # never matches. Substitution answers WHICH TYPE, not with which
            # arguments.
            #
            # The visible cost was eight `-Winconsistent-missing-override`
            # warnings: `equals`/`isLessThan` on OrderedArray, ChainedHashDictionary,
            # HashBucket and CollisionNode do override their `Equatable`/`Comparable`
            # slots, but were emitted without the keyword.
            tparams = list(getattr(iface, "type_params", []) or [])
            subst = dict(zip(tparams, raw_args)) if (tparams and raw_args) else {}
            out.append((iface, subst))
            work.extend((parent, subst) for parent in interface_parent_refs(iface))
        return out

    result: dict = {}
    for c in getattr(program, "classes", None) or []:
        override_names: set = set()
        for iface_ref in class_interface_refs(c):
            for iface, subst in _iface_chain_with_subst(iface_ref):
                override_names |= {_ev_method_sig(m, subst) for m in iface.methods}
        if class_parent_ref(c) is not None:
            # BARE NAME. The parser keeps a generic parent's argument list
            # attached (`Array<T>`) while `classes_by_name` is keyed on the
            # declared name, so this lookup returned None for EVERY templated
            # parent — no parent signatures, so no method of `Stack[T] EXTENDS
            # Array[T]` was ever recognised as an override. 5th site of this
            # defect family; it always fails open.
            parent = classes_by_name.get(_parent_of(c))
            if parent is not None:
                parent_sigs = {_ev_method_sig(m) for m in parent.methods}
                override_names |= {
                    _ev_method_sig(m) for m in c.methods if _ev_method_sig(m) in parent_sigs
                }
        result[c.name] = override_names
    return result


def _compute_virtual_sets(program, dep_programs) -> dict:
    """{class_name: set_of_signature_keys} — the BASE side of _compute_override_sets:
    for each concrete class method that some descendant overrides, the OWNER whose
    method must emit `virtual` so the descendant's `override` is legal C++ (clang
    rejects `override` on a non-virtual base — E9028).

    For each class C, every method C declares is matched up C's EXTENDS chain; the
    nearest ancestor that DECLARES the same signature roots the override chain and is
    marked. Intermediate ancestors that themselves override are already `override`
    (implicitly virtual), so the emitter skips the ones already emitting `override`
    (is_override wins). Intra-program only: a subclass in a DEP module can't
    retroactively virtualize a root-module parent — but the INTERFACE path already
    virtualizes cross-module (the interface method is pure-virtual), so this covers
    plain concrete-class inheritance within one program."""
    classes_by_name: dict = {}
    for c in getattr(program, "classes", None) or []:
        classes_by_name.setdefault(c.name, c)
    _deps = dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ())
    for dp in _deps:
        for c in getattr(dp, "classes", None) or []:
            classes_by_name.setdefault(c.name, c)

    result: dict = {}
    for c in getattr(program, "classes", None) or []:
        for m in getattr(c, "methods", None) or []:
            sig = _ev_method_sig(m)
            # BARE NAMES throughout — the PAIRED half of the override-set fix
            # above, and it must move with it. `_compute_override_sets` decides
            # which CHILD methods say `override`; this decides which PARENT
            # methods say `virtual`. Fixing only the first makes clang reject the
            # result outright: "only virtual member functions can be marked
            # 'override'". Both walked `c.extends` raw, so a templated parent
            # matched nothing in either.
            cursor = _parent_of(c)
            seen: set = set()
            while cursor and cursor not in seen:
                seen.add(cursor)
                parent = classes_by_name.get(cursor)
                if parent is None:
                    break
                if sig in {_ev_method_sig(pm) for pm in (getattr(parent, "methods", None) or [])}:
                    result.setdefault(parent.name, set()).add(sig)
                cursor = _parent_of(parent)
    return result


def _index_foreign_binds(program, dep_programs) -> dict:
    """{name: ForeignDecl} over the program + deps for `is_bind` FOREIGN BIND
    declarations — mirrors emitter._foreign_bind_by_name. Used to resolve the
    return type of a `FOREIGN::name(...)` call (the receiver is the FOREIGN
    pseudo-namespace, not a value)."""
    idx: dict = {}

    def add(prog):
        for fd in getattr(prog, "foreigns", []) or []:
            if getattr(fd, "is_bind", False):
                idx.setdefault(fd.name, fd)

    add(program)
    deps = dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ())
    for dp in deps:
        add(dp)
    return idx


def _index_foreign_constants(program, dep_programs, universe) -> dict:
    """{name: ResolvedType} over the program + deps for FOREIGN BIND CONSTANT
    declarations (e.g. `FOREIGN BIND CONSTANT int64 INT64_MIN`). A bare VarRef
    naming one resolves to the declared integer type — mirrors emitter's
    _foreign_constant_names (which only needs the name set; build_ir needs the type)."""
    idx: dict = {}

    def add(prog):
        for fc in getattr(prog, "foreign_constants", []) or []:
            nm = getattr(fc, "name", None)
            if nm and nm not in idx and getattr(fc, "type", None) is not None:
                idx[nm] = resolve_typeref(fc.type, universe)

    add(program)
    deps = dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ())
    for dp in deps:
        add(dp)
    return idx


def _index_foreign_constant_modules(program, dep_programs, root_module=None) -> dict:
    """{name: declaring module} for every file-scope FOREIGN BIND CONSTANT, in the
    precedence `_index_foreign_constants` uses (this program first, then deps), so
    a reference's `module` names the bind its type came from. `root_module` is the
    build target's name: a kernel build's Program carries no `module_name`."""
    idx: dict = {}

    def add(prog, module):
        for fc in getattr(prog, "foreign_constants", []) or []:
            nm = getattr(fc, "name", None)
            if nm and nm not in idx:
                idx[nm] = module or getattr(prog, "module_name", None)

    add(program, root_module or getattr(program, "module_name", None))
    items = (
        dep_programs.items()
        if isinstance(dep_programs, dict)
        else ((None, dp) for dp in (dep_programs or ()))
    )
    for name, dp in items:
        add(dp, name)
    return idx


def _index_class_decls(program, dep_programs) -> dict:
    """{class_name: ClassDecl} over the program + deps. build_ir's handle on a
    class's raw `implements`/`extends`/`type_params` — used to derive a class's
    FOR-IN element type from the iterator interface its `iterator()` returns
    (Bug #331). Own class wins the bare slot over a same-named dep."""
    idx: dict = {}
    progs = [program]
    progs += list(dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ()))
    for prog in progs:
        for c in getattr(prog, "classes", None) or []:
            idx.setdefault(c.name, c)
    return idx


def _index_class_methods(program, dep_programs) -> dict:
    """{class_name: {method_name: MethodDecl}} over the program + deps (classes
    and interfaces), INCLUDING methods inherited up the EXTENDS chain. Used by
    the step-48 pipe-IF/WHILE desugar to find a called method's return_is_pipe
    flag + slot signature — so e.g. `iter->next()` on a BidirectionalIterator
    resolves `next` declared on the parent ReferenceIterator. Own methods win
    over inherited; this mirrors how the first-gen emitter walks the chain."""
    by_name: dict = {}  # bare name -> decl (own-method source of truth)

    def register(decl):
        by_name.setdefault(getattr(decl, "name", None), decl)

    for c in getattr(program, "classes", []) or []:
        register(c)
    for i in getattr(program, "interfaces", []) or []:
        register(i)
    deps = dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ())
    for dp in deps:
        for c in getattr(dp, "classes", []) or []:
            register(c)
        for i in getattr(dp, "interfaces", []) or []:
            register(i)

    idx: dict = {}

    def collect(decl, bucket, seen):
        # Own methods first (so a child override shadows the parent's), then
        # recurse into each EXTENDS parent.
        for m in getattr(decl, "methods", []) or []:
            bucket.setdefault(getattr(m, "name", None), m)
        for pname in _extends_parents(decl):
            if pname in seen:
                continue
            seen.add(pname)
            parent = by_name.get(pname)
            if parent is not None:
                collect(parent, bucket, seen)

    for name, decl in by_name.items():
        collect(decl, idx.setdefault(name, {}), {name})
    return idx


def _index_class_method_overloads(program, dep_programs) -> dict:
    """{class_name: {method_name: [MethodDecl, ...]}} — EVERY overload, own +
    EXTENDS chain, own-first (so a child override shadows the parent's).

    The sibling `_index_class_methods` above collapses a name to ONE decl
    (`bucket.setdefault(name, m)`), silently dropping every overload. That is fine
    for its consumer (the pipe-desugar only needs a return shape) but fatal for
    method IDENTITY: Envzn overloads by arg TYPE, not just count, so a by-name (or
    by-arity) key collides — `DynamicString.equals/1`, `DynamicString.find/1`,
    `Convert.toString/1`, and 9 more across the tree.

    This index is what `type_inference.resolve_overload` picks from, so a `MethodId`
    can carry the RESOLVED callee's declared signature instead of a bare arity.
    Mirrors `_index_operator_overloads` below, which already had to keep every
    overload for exactly this reason (`DateTime - DateTime` vs `DateTime -
    TimeDuration`)."""
    by_name: dict = {}

    def register(decl):
        by_name.setdefault(getattr(decl, "name", None), decl)

    for c in getattr(program, "classes", []) or []:
        register(c)
    for i in getattr(program, "interfaces", []) or []:
        register(i)
    deps = dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ())
    for dp in deps:
        for c in getattr(dp, "classes", []) or []:
            register(c)
        for i in getattr(dp, "interfaces", []) or []:
            register(i)

    idx: dict = {}

    def collect(decl, bucket, seen):
        for m in getattr(decl, "methods", []) or []:
            bucket.setdefault(getattr(m, "name", None), []).append(m)
        for pname in _extends_parents(decl):
            if pname in seen:
                continue
            seen.add(pname)
            parent = by_name.get(pname)
            if parent is not None:
                collect(parent, bucket, seen)

    for name, decl in by_name.items():
        collect(decl, idx.setdefault(name, {}), {name})
    return idx


def _index_operator_overloads(program, dep_programs) -> dict:
    """{(class_name, op_method): [MethodDecl, ...]} — ALL overloads of the
    arithmetic operator methods, own + EXTENDS chain. Operators overload by
    arg type (`DateTime - DateTime → TimeDuration` vs `DateTime - TimeDuration
    → DateTime`), which the by-name `_class_methods` index collapses to one
    decl. This keeps every overload so `_lower_BinaryExpr` can pick the one
    matching the right operand's type."""
    by_name: dict = {}
    srcs = [program]
    srcs.extend(dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ()))
    for src in srcs:
        for c in getattr(src, "classes", []) or []:
            by_name.setdefault(getattr(c, "name", None), c)
    out: dict = {}

    def collect(cls_name, decl, seen):
        for m in getattr(decl, "methods", []) or []:
            nm = getattr(m, "name", None)
            if nm in _OP_METHOD_NAMES:
                out.setdefault((cls_name, nm), []).append(m)
        for pname in _extends_parents(decl):
            if pname not in seen:
                seen.add(pname)
                parent = by_name.get(pname)
                if parent is not None:
                    collect(cls_name, parent, seen)

    for name, decl in by_name.items():
        collect(name, decl, {name})
    return out
