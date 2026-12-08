# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/indexers.py — pre-pass catalog builders: class
# constants/fields/methods, operator overloads, override sets, conversion registry,
# foreign binds/constants.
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
    """Does:    indexes the declared type of every CONSTANT field, by class, over this program
             and its deps: {class_name: {const_name: ResolvedType}}.
    When:    build_ir's driver, filling builder._class_constants before lowering.
    Expects: program: the analyzed Program. dep_programs: the dependency Programs, as a
             {name: Program} dict, an iterable, or None. universe: the TypeUniverse the
             types resolve through.
    Returns: the dict. A class with no typed CONSTANT has no entry; same-named classes merge,
             a later program's constant replacing an earlier one's.
    Mutates: nothing.
    Fails:   leaves out a CONSTANT with no declared type.
    Errors:  none of its own; an error from resolve_typeref propagates.

    The universe leaves ClassInfo.constants empty (46a scope), so the `Class.CONST` ->
    `Class::CONST` desugar reads this index instead.
    """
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
    """Does:    indexes every FOREIGN BIND CONSTANT declared INSIDE a NAMESPACE body (a field
             marked `is_foreign_bind` on a declaration in a program's `classes`), over this
             program and its deps: {class_name: {const_name}}.
    When:    build_ir's driver, filling builder._class_foreign_constants before lowering.
    Expects: program: the analyzed Program. dep_programs: the dependency Programs, as a
             {name: Program} dict, an iterable, or None.
    Returns: the dict of name sets. A declaration with none has no entry; same-named
             declarations union their sets.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A `Namespace.NAME` read of one lowers to the bare `_ev_fbc_<NAME>` symbol, never
    `Namespace::NAME`.
    """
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
    """Does:    indexes the declared type of every non-constant field of every class, struct,
             union and class-nested struct, over this program and its deps: {class_name:
             {field_name: ResolvedType}}.
    When:    build_ir's driver, filling builder._class_fields before lowering; also
             tests/test_ir_instance_inheritance.py. It is build_ir's fallback for a
             FieldAccess the analyzer left untyped (`recv.field` -> the field's declared type).
    Expects: program: the analyzed Program. dep_programs: the dependency Programs, as a
             {name: Program} dict, an iterable, or None. universe: the TypeUniverse the
             types resolve through.
    Returns: the dict. A declaration with no typed field has no entry; same-named
             declarations merge, a later one's field replacing an earlier one's.
    Mutates: nothing.
    Fails:   leaves out a field with no declared type.
    Errors:  none of its own; an error from resolve_typeref propagates.
    """
    idx: dict = {}
    progs = [program]
    progs += list(dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ()))

    def _add(name, decl):
        """Does:    adds one declaration's typed, non-constant fields to the index under `name`.
        When:    _index_class_fields, for each class, struct, union and class-nested struct.
        Expects: name: the index key. decl: a declaration with `fields`.
        Returns: nothing.
        Mutates: `idx` of the enclosing _index_class_fields, merging into an existing entry.
        Fails:   does nothing when the declaration has no typed, non-constant field.
        Errors:  none of its own; an error from resolve_typeref propagates.
        """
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
    """Does:    indexes the fields of every `FOREIGN_TYPE BIND (struct X) Name { fields }` typed
             handle, over this program and its deps: {foreign_handle_name:
             {field_name: ResolvedType}}.
    When:    build_ir's driver, filling builder._foreign_type_fields before lowering.
    Expects: program: the analyzed Program. dep_programs: the dependency Programs, as a
             {name: Program} dict, an iterable, or None. universe: the TypeUniverse the
             types resolve through.
    Returns: the dict. A handle with no typed field has no entry; same-named handles merge.
    Mutates: nothing.
    Fails:   leaves out a field with no declared type.
    Errors:  none of its own; an error from resolve_typeref propagates.

    build_ir's structural fallback for a `handle.field` read the analyzer never
    typed — notably a node SYNTHESIZED by FINAL-method inlining (a copied,
    restamped FieldAccess whose nid is absent from the analyzer's type stash).
    The Envzn field name IS the bound C member; its declared type is resolved
    through the universe, so a field that is itself a foreign handle
    (`AddrInfo.ai_next: AddrInfo`) resolves FOREIGN_CONCRETE.
    """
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
    """Does:    registers every declared AS/INTO conversion operator, over this program and its
             deps: {(src_token, tgt_token): {ns, fn, module, fallible}}.
    When:    build_ir's driver, filling builder._conv_registry before lowering.
    Expects: program: the analyzed Program. dep_programs: the dependency Programs, as a
             {name: Program} dict, an iterable, or None. universe: the TypeUniverse, to read
             each host's declaring module from its minted TypeId, or None.
    Returns: the dict. `ns` is the host's name, `fn` the operator's free-function name
             (_conv_fn_name), `module` the host's declaring module (else the program's
             `module_name`, else ""), `fallible` True for a pipe-returning operator. Deps are
             read after the program, so a later operator for the same pair replaces an
             earlier one.
    Mutates: nothing.
    Fails:   leaves out an operator whose source or target type has no conversion token.
    Errors:  none of its own; an error from the universe's type_id propagates.

    A port of bin's _build_conversion_registry, from the first-gen emitter since retired.
    """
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


def _parent_of(decl) -> str:
    """Does:    names `decl`'s EXTENDS target as a class-table key, read from its edge ref: the
             name without arguments, except an edge RETARGET pointed at a template instance,
             whose full name IS its key.
    When:    _compute_override_sets and _compute_virtual_sets, walking to a parent class.
    Expects: decl: a class declaration.
    Returns: the key; "" when it declares no EXTENDS.
    Mutates: nothing.
    Fails:   returns "" as above.
    Errors:  none of its own; an error from class_parent_ref or qualified_edge_name
             propagates.
    """
    parent = class_parent_ref(decl)
    return qualified_edge_name(parent) if parent is not None else ""


def _compute_override_sets(program, dep_programs) -> dict:
    """Does:    collects, for each class of this program, the signature keys of the methods
             that override an interface (walking its EXTENDS chain with type-param
             substitution) or the EXTENDS parent: {class_name: set_of_signature_keys}.
    When:    build_ir's driver, filling builder._override_sets before lowering.
    Expects: program: the analyzed Program. dep_programs: the dependency Programs, as a
             {name: Program} dict, an iterable, or None.
    Returns: the dict, with an entry (possibly an empty set) for every class of the program;
             the deps only supply interfaces and parents. Every method of an implemented
             interface is in the set; from the parent, only the class's own methods whose
             signature the parent also declares.
    Mutates: nothing.
    Fails:   an interface or parent found in neither the program nor its deps adds nothing.
    Errors:  none of its own; an error from _ev_method_sig or an edge helper propagates.

    A port of the first-gen emitter's override walk (since retired). NOTE: the sibling
    `_iface_override_const_ref_params` (generic-interface params that must emit
    `const T&` at the class-side override) is deferred — it rides with param
    lowering; a class implementing a *generic* interface surfaces there
    first.
    """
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
        """Does:    lists every interface reachable from the edge ref `reference` through EXTENDS,
                 each paired with the type-param substitution that applies ON ITS OWN BRANCH.
        When:    _compute_override_sets, for each interface a class implements.
        Expects: reference: an interface edge ref (its arguments in `.params`).
        Returns: a list of (interface declaration, {type param: argument head}), breadth-first,
                 each interface once (a diamond is one contract, indexed once). The map is empty
                 when the interface takes no type parameters or the edge passes no arguments.
        Mutates: nothing.
        Fails:   skips an edge that names no known interface, and that interface's parents.
        Errors:  none of its own; an error from qualified_edge_name or interface_parent_refs
                 propagates.

        A WORKLIST of `(cursor, incoming)` pairs, not a single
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
    """Does:    collects the BASE side of _compute_override_sets: for each concrete class
             method that some descendant overrides, the OWNER whose method must emit
             `virtual` so the descendant's `override` is legal C++ (clang rejects `override`
             on a non-virtual base — E9028): {class_name: set_of_signature_keys}.
    When:    build_ir's driver, filling builder._virtual_sets before lowering; also
             tests/test_ir_instance_inheritance.py.
    Expects: program: the analyzed Program. dep_programs: the dependency Programs, as a
             {name: Program} dict, an iterable, or None.
    Returns: the dict, with an entry only for an ancestor that roots at least one override
             chain.
    Mutates: nothing.
    Fails:   a walk stops at a parent it cannot find and at a cycle.
    Errors:  none of its own; an error from _ev_method_sig or _parent_of propagates.

    For each class C, every method C declares is matched up C's EXTENDS chain; the
    nearest ancestor that DECLARES the same signature roots the override chain and is
    marked. Intermediate ancestors that themselves override are already `override`
    (implicitly virtual), so the emitter skips the ones already emitting `override`
    (is_override wins). Intra-program only: a subclass in a DEP module can't
    retroactively virtualize a root-module parent — but the INTERFACE path already
    virtualizes cross-module (the interface method is pure-virtual), so this covers
    plain concrete-class inheritance within one program.
    """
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
    """Does:    indexes the `is_bind` FOREIGN BIND declarations by name, over this program and
             its deps: {name: ForeignDecl}.
    When:    build_ir's driver, filling builder._foreign_binds before lowering. It resolves
             the return type of a `FOREIGN::name(...)` call (the receiver is the FOREIGN
             pseudo-namespace, not a value).
    Expects: program: the analyzed Program. dep_programs: the dependency Programs, as a
             {name: Program} dict, an iterable, or None.
    Returns: the dict; the first declaration of a name wins, the program's before a dep's.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Mirrors the retired emitter's _foreign_bind_by_name.
    """
    idx: dict = {}

    def add(prog):
        """Does:    adds one program's FOREIGN BIND declarations to the index.
        When:    _index_foreign_binds, for the program, then each dep.
        Expects: prog: a Program.
        Returns: nothing.
        Mutates: `idx` of the enclosing _index_foreign_binds; a name already there is kept.
        Fails:   skips a FOREIGN declaration that is not a bind.
        Errors:  never.
        """
        for fd in getattr(prog, "foreigns", []) or []:
            if getattr(fd, "is_bind", False):
                idx.setdefault(fd.name, fd)

    add(program)
    deps = dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ())
    for dp in deps:
        add(dp)
    return idx


def _index_foreign_constants(program, dep_programs, universe) -> dict:
    """Does:    indexes each FOREIGN BIND CONSTANT declaration (e.g. `FOREIGN BIND CONSTANT
             int64 INT64_MIN`) by name to its declared type, over this program and its deps:
             {name: ResolvedType}.
    When:    build_ir's driver, filling builder._foreign_constants before lowering. A bare
             VarRef naming one resolves to the declared integer type.
    Expects: program: the analyzed Program. dep_programs: the dependency Programs, as a
             {name: Program} dict, an iterable, or None. universe: the TypeUniverse the
             types resolve through.
    Returns: the dict; the first declaration of a name wins, the program's before a dep's.
    Mutates: nothing.
    Fails:   leaves out a constant with no name or no declared type.
    Errors:  none of its own; an error from resolve_typeref propagates.

    Mirrors the retired emitter's _foreign_constant_names (which only needed the name
    set; build_ir needs the type).
    """
    idx: dict = {}

    def add(prog):
        """Does:    adds one program's typed FOREIGN BIND CONSTANTs to the index.
        When:    _index_foreign_constants, for the program, then each dep.
        Expects: prog: a Program.
        Returns: nothing.
        Mutates: `idx` of the enclosing _index_foreign_constants; a name already there is kept.
        Fails:   skips a constant with no name or no declared type.
        Errors:  none of its own; an error from resolve_typeref propagates.
        """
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
    """Does:    maps every file-scope FOREIGN BIND CONSTANT to its declaring module, in the
             precedence `_index_foreign_constants` uses (this program first, then deps), so a
             reference's `module` names the bind its type came from: {name: module}.
    When:    build_ir's driver, filling builder._foreign_constant_modules before lowering,
             with the target's module name.
    Expects: program: the analyzed Program. dep_programs: the dependency Programs: a {name:
             Program} dict, whose key names each dep's module, an iterable, or None.
             root_module: the build target's name, since a kernel build's Program carries no
             `module_name`; or None.
    Returns: the dict; a module is None when neither the caller nor the Program names one.
    Mutates: nothing.
    Fails:   leaves out a constant with no name.
    Errors:  never.
    """
    idx: dict = {}

    def add(prog, module):
        """Does:    records the declaring module of each of one program's FOREIGN BIND CONSTANTs.
        When:    _index_foreign_constant_modules, for the program, then each dep.
        Expects: prog: a Program. module: its module name, or None to use `prog.module_name`.
        Returns: nothing.
        Mutates: `idx` of the enclosing _index_foreign_constant_modules; a name already there is
                 kept.
        Fails:   skips a constant with no name.
        Errors:  never.
        """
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
    """Does:    indexes class declarations by name, over this program and its deps:
             {class_name: ClassDecl}.
    When:    build_ir's driver, filling builder._class_decls before lowering; also
             tests/test_ir_instance_inheritance.py. It is build_ir's handle on a class's raw
             `implements`/`extends`/`type_params`, used to derive a class's FOR-IN element
             type from the iterator interface its `iterator()` returns.
    Expects: program: the analyzed Program. dep_programs: the dependency Programs, as a
             {name: Program} dict, an iterable, or None.
    Returns: the dict; the own class wins the bare slot over a same-named dep.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    idx: dict = {}
    progs = [program]
    progs += list(dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ()))
    for prog in progs:
        for c in getattr(prog, "classes", None) or []:
            idx.setdefault(c.name, c)
    return idx


def _index_class_methods(program, dep_programs) -> dict:
    """Does:    indexes methods by class and name, INCLUDING methods inherited up the EXTENDS
             chain, over this program and its deps (classes and interfaces): {class_name:
             {method_name: MethodDecl}}.
    When:    build_ir's driver, filling builder._class_methods before lowering; also
             tests/test_build_ir_expr.py. Used by the step-48 pipe-IF/WHILE desugar to find a
             called method's return_is_pipe flag + slot signature — so e.g. `iter->next()` on
             a BidirectionalIterator resolves `next` declared on the parent
             ReferenceIterator.
    Expects: program: the analyzed Program. dep_programs: the dependency Programs, as a
             {name: Program} dict, an iterable, or None.
    Returns: the dict, one declaration per method name: own methods win over inherited, and
             the first of several overloads wins. A declaration first seen in the program wins
             over a same-named dep.
    Mutates: nothing.
    Fails:   a parent it cannot find adds nothing.
    Errors:  none of its own; an error from _extends_parents propagates.

    This mirrors how the first-gen emitter walked the chain.
    """
    by_name: dict = {}  # bare name -> decl (own-method source of truth)

    def register(decl):
        """Does:    records a class or interface under its name, the first one seen winning.
        When:    _index_class_methods, over the program's classes and interfaces, then each dep's.
        Expects: decl: a class or interface declaration.
        Returns: nothing.
        Mutates: `by_name` of the enclosing _index_class_methods.
        Fails:   keeps the earlier declaration when the name is already there.
        Errors:  never.
        """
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
        """Does:    adds a declaration's methods to `bucket`, its own first, then recurses into
                 each EXTENDS parent.
        When:    _index_class_methods, for each indexed declaration; itself, for each parent.
        Expects: decl: a class or interface declaration. bucket: the class's {method_name:
                 MethodDecl}. seen: the names already walked, starting with the class's own.
        Returns: nothing.
        Mutates: `bucket` (the first declaration of a name wins, so a child override shadows the
                 parent's) and `seen`.
        Fails:   skips a parent already seen or not indexed.
        Errors:  none of its own; an error from _extends_parents propagates.
        """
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
    """Does:    indexes EVERY overload of each method by class and name, own + EXTENDS chain,
             own-first (so a child override shadows the parent's), over this program and its
             deps: {class_name: {method_name: [MethodDecl, ...]}}.
    When:    build_ir's driver, filling builder._method_overloads before lowering; also
             tests/test_build_ir_expr.py.
    Expects: program: the analyzed Program. dep_programs: the dependency Programs, as a
             {name: Program} dict, an iterable, or None.
    Returns: the dict. A declaration first seen in the program wins over a same-named dep.
    Mutates: nothing.
    Fails:   a parent it cannot find adds nothing.
    Errors:  none of its own; an error from _extends_parents propagates.

    The sibling `_index_class_methods` above collapses a name to ONE decl
    (`bucket.setdefault(name, m)`), silently dropping every overload. That is fine
    for its consumer (the pipe-desugar only needs a return shape) but fatal for
    method IDENTITY: Envzn overloads by arg TYPE, not just count, so a by-name (or
    by-arity) key collides — `DynamicString.equals/1`, `DynamicString.find/1`,
    `Convert.toString/1`, and 9 more across the tree.

    This index is what `type_inference.method_id` picks from, so a `MethodId`
    can carry the RESOLVED callee's declared signature instead of a bare arity.
    Mirrors `_index_operator_overloads` below, which already had to keep every
    overload for exactly this reason (`DateTime - DateTime` vs `DateTime -
    TimeDuration`).
    """
    by_name: dict = {}

    def register(decl):
        """Does:    records a class or interface under its name, the first one seen winning.
        When:    _index_class_method_overloads, over the program's classes and interfaces, then
                 each dep's.
        Expects: decl: a class or interface declaration.
        Returns: nothing.
        Mutates: `by_name` of the enclosing _index_class_method_overloads.
        Fails:   keeps the earlier declaration when the name is already there.
        Errors:  never.
        """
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
        """Does:    appends every method of a declaration to `bucket`, its own first, then recurses
                 into each EXTENDS parent.
        When:    _index_class_method_overloads, for each indexed declaration; itself, for each
                 parent.
        Expects: decl: a class or interface declaration. bucket: the class's {method_name:
                 [MethodDecl, ...]}. seen: the names already walked, starting with the class's
                 own.
        Returns: nothing.
        Mutates: `bucket` and `seen`.
        Fails:   skips a parent already seen or not indexed.
        Errors:  none of its own; an error from _extends_parents propagates.
        """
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
    """Does:    indexes ALL overloads of the arithmetic operator methods (_OP_METHOD_NAMES), own
             + EXTENDS chain, over the classes of this program and its deps:
             {(class_name, op_method): [MethodDecl, ...]}.
    When:    build_ir's driver, filling builder._op_overloads before lowering.
    Expects: program: the analyzed Program. dep_programs: the dependency Programs, as a
             {name: Program} dict, an iterable, or None.
    Returns: the dict; a class with no operator method has no entry. A class first seen in
             the program wins over a same-named dep.
    Mutates: nothing.
    Fails:   a parent it cannot find adds nothing.
    Errors:  none of its own; an error from _extends_parents propagates.

    Operators overload by arg type (`DateTime - DateTime → TimeDuration` vs `DateTime -
    TimeDuration → DateTime`), which the by-name `_class_methods` index collapses to one
    decl. This keeps every overload so `_lower_BinaryExpr` can pick the one matching the
    right operand's type.
    """
    by_name: dict = {}
    srcs = [program]
    srcs.extend(dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ()))
    for src in srcs:
        for c in getattr(src, "classes", []) or []:
            by_name.setdefault(getattr(c, "name", None), c)
    out: dict = {}

    def collect(cls_name, decl, seen):
        """Does:    appends a declaration's operator methods to `cls_name`'s lists, its own first,
                 then recurses into each EXTENDS parent.
        When:    _index_operator_overloads, for each indexed class; itself, for each parent.
        Expects: cls_name: the class the overloads are filed under. decl: that class or one of
                 its ancestors. seen: the names already walked, starting with the class's own.
        Returns: nothing.
        Mutates: `out` of the enclosing _index_operator_overloads, and `seen`.
        Fails:   skips a parent already seen or not indexed.
        Errors:  none of its own; an error from _extends_parents propagates.
        """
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
