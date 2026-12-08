# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/instances.py — template instances in the C++ backend.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.cxx_emit.instances
#
# THE RENAME AT THE ENTRANCE. The analyzer and the IR
# carry an instance's symbol (`ENVZN:Array[ENVZN:String]`); it is not a C++
# identifier. One walk over the verified IR, before the emitter sees it, swaps
# each known instance symbol for its C++ identifier (`_EV_IM5ENVZN5Array…E`), so
# none of the emitter's raw-name reads changes. The IR is frozen: the walk
# REBUILDS what it touches and leaves the serialized IR untouched. A receipt
# then searches the C++ for every symbol; a survivor fails the build.
#
# WHERE AN INSTANCE LIVES. In its TEMPLATE'S HOME namespace (`ENVZN::` for a
# kernel template), wherever it is emitted: two modules emitting `Array[String]`
# must declare ONE C++ type, or a value cannot cross between them. So each unit
# is rendered relative to a home — the module's own units relative to the
# module, an instance's units relative to the instance's home — and the walk
# qualifies what that home cannot name bare: an instance from a non-kernel home
# (`Json::_EV_I…`), and in an instance unit, the consumer's own types
# (`cSandbox::Widget`). The kernel's names resolve everywhere through
# `using namespace ENVZN`.
#
# EVERY INSTANCE, ITS OWN FILES. `<build>/_<stem>_<hash4>.hpp` declares
# the class, guarded by `_EV_INST_<hash16>` so every module's copy of one
# instance compiles once per unit; `.cpp` holds its bodies, WEAK with default
# visibility, so every image's copy coalesces. An interface instance is
# header-only. The `.cpp` includes the instantiating module's header, which
# places the instance headers after its own class layouts (the include rule:
# an instance storing a module class inline needs that class complete).
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import copy
import dataclasses

from compiler.common import primitives
import re
from dataclasses import dataclass

from compiler.cxx_emit import names as cxx_names

_KERNEL = "ENVZN"
_NO_NAMESPACE = {None, "", _KERNEL, "<language>"}


@dataclass(frozen=True)
class Instance:
    symbol: str  # type symbol, the analyzer's and the IR's name
    ident: str  # C++ class identifier
    home: str  # the template's home module — the instance's C++ namespace
    stem: str  # file name, without extension
    guard: str  # include guard
    is_interface: bool
    # A native array's backing class (NativeArray[T] / NativeNdArray[T]): it holds
    # only its C-struct store, and kernel classes hold IT by value (`String`'s
    # `char32[]`), so its class header precedes every kernel class.
    holds_store: bool = False


def instances_of(evir) -> list[Instance]:
    """Does:    lists every class and interface template instance in the module's IR, with
             its C++ identifier, home, file stem and guard.
    When:    cxx_emit/driver.emit_module and kernel_emit.render_kernel_units, before any
             rendering; also tests/test_cxx_instances.py.
    Expects: evir: the verified EvIR; an instance is a declaration with a `template_id`.
    Returns: the Instances, classes first then interfaces, each in IR order; empty when
             the module has none. `holds_store` is set for a native array's backing
             class.
    Mutates: the shape_queries instance-template table: each identifier is recorded
             against its template's name, so the shape predicates can ask by template.
    Fails:   never.
    Errors:  never.
    """
    out = []
    root = evir.root
    for decl, is_iface in [(c, False) for c in root.classes] + [(i, True) for i in root.interfaces]:
        tid = getattr(decl, "template_id", None)
        if tid is None:
            continue
        symbol = decl.id.name
        out.append(
            Instance(
                symbol=symbol,
                ident=cxx_names.instance_identifier(symbol),
                home=tid.module or _KERNEL,
                stem=cxx_names.instance_file_stem(symbol),
                guard=cxx_names.instance_guard(symbol),
                is_interface=is_iface,
                holds_store=getattr(tid, "name", None) in primitives.ARRAY_BACKING_CLASSES,
            )
        )
    # The emitter sees the identifier; the shape predicates ask by template.
    from compiler.evir import shape_queries

    shape_queries.record_instance_templates(
        {i.ident: shape_queries.template_name_of(i.symbol) for i in out}
    )
    return out


def drop_generic_methods(evir):
    """Does:    removes the generic METHODS from every class and namespace of `evir`.
    When:    cxx_emit/driver.emit_module and kernel_emit.render_kernel_units, for a
             monomorphized target; _instance_units, on every instance view; also
             tests/test_cxx_instances.py.
    Expects: evir: the EvIR (an IrModule).
    Returns: a copy whose classes and namespaces hold no method with type params; a
             declaration with none is kept as the same object. Interfaces are not
             touched.
    Mutates: nothing; the frozen IR is rebuilt.
    Fails:   never.
    Errors:  never.

    Monomorphized, every call names a member instance, so a `template <class T>`
    member is dead C++ — and one that names a generic class (`Mda.row[T]` returns
    `Column<T>`) no longer compiles, because the generic class emits nothing either.
    """

    def keep(ms):
        """Does:    filters a declaration's methods down to the non-generic ones.
        When:    drop_generic_methods, for each class or namespace holding a generic one.
        Expects: ms: the methods.
        Returns: a tuple of the methods with no type params, in order.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return tuple(m for m in ms if not getattr(m, "type_params", None))

    root = evir.root
    classes = tuple(
        dataclasses.replace(c, methods=keep(c.methods))
        if any(getattr(m, "type_params", None) for m in c.methods)
        else c
        for c in root.classes
    )
    spaces = tuple(
        dataclasses.replace(n, methods=keep(n.methods))
        if any(getattr(m, "type_params", None) for m in n.methods)
        else n
        for n in root.namespaces
    )
    return dataclasses.replace(
        evir, root=dataclasses.replace(root, classes=classes, namespaces=spaces)
    )


def rename(evir, instances: list[Instance], unit_home: str):
    """Does:    rebuilds `evir` with every instance symbol replaced by its C++ identifier,
             qualified for a unit whose namespace is `unit_home` (THE RENAME AT THE
             ENTRANCE).
    When:    emission, for the module's own view; _instance_units, once per home;
             kernel_emit.render_kernel_units, with "ENVZN"; also
             tests/test_cxx_instances.py.
    Expects: evir: the verified EvIR. instances: from instances_of. unit_home: the
             namespace the unit renders in.
    Returns: the rebuilt EvIR; any object the walk does not change is shared with the
             input, and `evir` itself comes back when nothing changes.
    Mutates: nothing; the frozen IR is rebuilt, never changed in place.
    Fails:   never.
    Errors:  never.

    Qualification of other modules' types is not done here: the instance unit's
    universe carries its home, and the emitter derives `cSandbox::Widget` from `ENVZN::`
    out of the type's module. A type nested in an instance class keeps its bare name.
    """
    by_symbol = {i.symbol: i for i in instances}
    pattern = (
        re.compile("|".join(re.escape(s) for s in sorted(by_symbol, key=len, reverse=True)))
        if by_symbol
        else None
    )
    memo: dict = {}
    from compiler.common.resolved_type import TypeId

    def qualifier(home: str) -> str | None:
        """Does:    gives the namespace qualifier a name from `home` needs in this unit.
        When:    spelled and tid, for each instance.
        Expects: home: an instance's home module.
        Returns: `home`; None when it is the unit's own home or the kernel, which
                 resolves everywhere through `using namespace ENVZN`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return None if home in (unit_home, _KERNEL) else home

    def spelled(i: Instance) -> str:
        """Does:    spells an instance's identifier as this unit must write it.
        When:    text, when a whole string is an instance symbol.
        Expects: i: the Instance.
        Returns: `<home>::<ident>` when qualifier asks for one, else the bare identifier.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        q = qualifier(i.home)
        return f"{q}::{i.ident}" if q else i.ident

    # A type NESTED in an instance class (`IntKeyedDictionary`'s PRIVATE ENUM
    # SlotState) is declared inside that class: its bare name is the only
    # spelling, never the consumer's namespace (monoIntKeyedDictionarySmoke).
    nested = {
        nt.id.name
        for c in getattr(evir.root, "classes", ()) or ()
        if c.id.name in by_symbol
        for nt in (getattr(c, "nested_types", ()) or ())
    }

    def tid(t):
        """Does:    renames one TypeId: an instance to its identifier, in its home module.
        When:    walk, on every TypeId.
        Expects: t: the TypeId.
        Returns: a new TypeId for an instance, `(ident, None, home)`; for a type nested in
                 an instance class, the same type homed in this unit, so it stays bare;
                 otherwise `t` itself.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        No TypeId is given a namespace here: the C++ qualifier is derived at emit time from
        the type's module against the unit's home (type_lowering.cxx_qualifier, the unit's
        universe carrying `home_module`), so a type of another module is still written
        `module::Name` from inside an instance unit.
        """
        inst = by_symbol.get(t.name)
        if inst is not None:
            return TypeId(inst.ident, None, inst.home)
        if t.name in nested and t.module != unit_home and t.module not in _NO_NAMESPACE:
            # Declared inside an instance class: its bare name is its only spelling.
            return TypeId(t.name, t.namespace, unit_home)
        return t

    def text(s: str) -> str:
        """Does:    renames instance symbols inside one string.
        When:    walk, on every string in the IR.
        Expects: s: the string.
        Returns: the spelled identifier when `s` is exactly a symbol; `s` with every
                 symbol inside it swapped for its bare identifier (longest first)
                 otherwise; `s` itself when it names none.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if s in by_symbol:
            return spelled(by_symbol[s])
        if pattern is not None and pattern.search(s):
            return pattern.sub(lambda m: by_symbol[m.group(0)].ident, s)
        return s

    def walk(x):
        """Does:    rebuilds one IR value with its instance symbols renamed, recursing
                 through lists, tuples (named tuples kept), sets, dicts and dataclasses.
        When:    rename, from the IrModule down; and itself, on every child.
        Expects: x: any IR value.
        Returns: the renamed value; `x` itself when nothing under it changed, or for a
                 scalar or an object of no handled kind. A changed dataclass comes back
                 as a shallow copy with only the changed fields set (frozen-safe).
        Mutates: the memo, keyed by object id, so a shared node is rebuilt once.
        Fails:   never.
        Errors:  never.
        """
        if isinstance(x, str):
            return text(x)
        if x is None or isinstance(x, (bytes, int, float, bool)):
            return x
        key = id(x)
        if key in memo:
            return memo[key]
        if isinstance(x, TypeId):
            res = tid(x)
        elif isinstance(x, list):
            out = [walk(v) for v in x]
            res = x if all(a is b for a, b in zip(out, x)) else out
        elif isinstance(x, tuple):
            out_t = tuple(walk(v) for v in x)
            if all(a is b for a, b in zip(out_t, x)):
                res = x
            elif hasattr(x, "_fields"):
                res = type(x)(*out_t)
            else:
                res = out_t
        elif isinstance(x, (set, frozenset)):
            out_s = type(x)(walk(v) for v in x)
            res = x if out_s == x else out_s
        elif isinstance(x, dict):
            items = [(walk(k), walk(v)) for k, v in x.items()]
            changed = any(a is not k or b is not v for (a, b), (k, v) in zip(items, x.items()))
            res = type(x)(items) if changed else x
        elif dataclasses.is_dataclass(x) and not isinstance(x, type):
            changes = {}
            for f in dataclasses.fields(x):
                v = getattr(x, f.name, None)
                nv = walk(v)
                if nv is not v:
                    changes[f.name] = nv
            if changes:
                res = copy.copy(x)  # frozen-safe rebuild
                for k, v in changes.items():
                    object.__setattr__(res, k, v)
            else:
                res = x
        else:
            res = x
        memo[key] = res
        return res

    return walk(evir)


def shown(symbol: str) -> str:
    """Does:    spells a symbol as a developer writes the type, every `module:` prefix
             removed: `ENVZN:Box[monoBoxSmoke:VPt]` -> `Box[VPt]`.
    When:    emission, _instance_units and kernel_instance_units, for the comments in
             generated C++, which the receipt must not match.
    Expects: symbol: a type symbol.
    Returns: the developer's spelling; a `::` is left alone.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return re.sub(r"[A-Za-z_][A-Za-z0-9_]*:(?!:)", "", symbol)


def leaks(text_: str, instances: list[Instance]) -> list[str]:
    """Does:    the receipt: finds every instance symbol that survived into C++ text.
    When:    cxx_emit/driver.emit_module's receipt, on every rendered unit.
    Expects: text_: the rendered C++. instances: the module's Instances.
    Returns: the surviving symbols, in instance order; empty when none survived.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return [i.symbol for i in instances if i.symbol in text_]


# ── units ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class InstanceEmission:
    """What a module build with instances renders: the module's own IR (instances
    and generic templates removed; the instances visible to lookup as a dependency),
    the lines its units carry, and the instance units."""

    module_evir: object
    prelude: list
    includes: list
    units: list  # [(relative file name, render callable, compiles)]
    instances: list
    iface_includes: list = dataclasses.field(default_factory=list)


def _named_class(t):
    """Does:    finds the class a return type names, looking through any REFERENCE.
    When:    _complete_before, for each covariant override's return type.
    Expects: t: the return ResolvedType, or None.
    Returns: the class or value class's TypeId (its `decl`).
    Mutates: nothing.
    Fails:   returns None for None and for a type that is not a class or value class.
    Errors:  never.
    """
    from compiler.common.resolved_type import TypeKind

    while t is not None and t.kind is TypeKind.REFERENCE and t.args:
        t = t.args[0]
    return t.decl if t is not None and t.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS) else None


def _include_order(instances: list[Instance], by_symbol_decl: dict) -> list[Instance]:
    """Does:    orders instances for inclusion: interfaces first, then classes, each after
             every instance _complete_before says it needs complete.
    When:    emission and kernel_instance_units, before building any unit.
    Expects: instances: the Instances. by_symbol_decl: identifier -> IR declaration,
             holding every instance.
    Returns: every instance once, in include order: a base must be complete where it is
             derived.
    Mutates: nothing.
    Fails:   never.
    Errors:  KeyError when an instance has no entry in `by_symbol_decl`: a compiler bug,
             never a user error.
    """
    ident = {i.ident: i for i in instances}
    done: list[Instance] = []
    seen: set = set()

    def visit(i: Instance) -> None:
        """Does:    places one instance after the instances it needs complete (depth-first).
        When:    _include_order, for each instance; and itself, for each dependency.
        Expects: i: the Instance.
        Returns: nothing.
        Mutates: `seen` and `done`, the enclosing order.
        Fails:   does nothing for an instance already visited, so a cycle ends.
        Errors:  KeyError from the declaration lookup: a compiler bug.
        """
        if i.symbol in seen:
            return
        seen.add(i.symbol)
        for b in _complete_before(by_symbol_decl[i.ident]):
            if b is not None and getattr(b, "name", None) in ident:
                visit(ident[b.name])
        done.append(i)

    for i in [i for i in instances if i.is_interface] + [
        i for i in instances if not i.is_interface
    ]:
        visit(i)
    return done


def _complete_before(decl) -> list:
    """Does:    lists the types that must be complete where `decl`'s header declares it.
    When:    _include_order, _early_instances.
    Expects: decl: an IR class or interface declaration.
    Returns: its bases (EXTENDS and IMPLEMENTS), the return class of each covariant
             override, each value class it stores inline, and stand-ins for the
             `NativeArray[T]` instances its array fields hold by value. Entries
             may be None (no EXTENDS, an override not returning a class); callers skip
             them.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ext = getattr(decl, "extends", None)  # a class's TypeId, an interface's tuple
    bases = (list(ext) if isinstance(ext, tuple) else [ext]) + list(
        getattr(decl, "implements", None) or ()
    )
    # A COVARIANT override (`Array[String].iterator()` returning
    # `ArrayIterator[String]` where the interface says `BidirectionalIterator`)
    # needs its return class complete where the override is declared.
    for m in getattr(decl, "methods", None) or ():
        if getattr(m, "is_override", False):
            bases.append(_named_class(getattr(m, "return_type", None)))
    # A VALUE CLASS instance stored INLINE (`RedBlackTreeDictionary[K, V]`'s
    # `RBNode[K, V]`) must be complete where the holder's layout is declared.
    from compiler.common.resolved_type import TypeKind

    for f in getattr(decl, "fields", None) or ():
        ft = getattr(f, "type", None)
        if ft is not None and ft.kind is TypeKind.VALUE_CLASS:
            bases.append(ft.decl)
    # Behind the switch gate a `T[]` field holds its `NativeArray[T]` instance by
    # value, so that instance is complete first, like an inline value class.
    bases += _native_array_fields(decl)
    return bases


def _native_array_fields(decl) -> list:
    """Does:    lists the native-array instances `decl`'s array fields hold by value.
    When:    _complete_before and _early_instances.
    Expects: decl: an IR class or interface declaration.
    Returns: one stand-in per ARRAY, SSO_ARRAY or NDARRAY field, a SimpleNamespace whose
             `name` is the instance identifier of `NativeArray[T]` (`NativeNdArray[T]`
             for an NDARRAY); empty when there is none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import types as _types
    from compiler.common.resolved_type import TypeKind

    out = []
    for f in getattr(decl, "fields", None) or ():
        ft = getattr(f, "type", None)
        if ft is not None and ft.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.NDARRAY):
            from compiler.cxx_emit.type_lowering import native_array_symbol

            sym = native_array_symbol(
                ft.inner, "NativeNdArray" if ft.kind is TypeKind.NDARRAY else "NativeArray"
            )
            out.append(_types.SimpleNamespace(name=cxx_names.instance_identifier(sym)))
    return out


def _early_instances(rest_classes, by_decl: dict, idents: set) -> set:
    """Does:    finds the instances that must precede the module's class layouts: those a
             module class EXTENDS or holds as a native array by value, closed over
             _complete_before.
    When:    emission, splitting the early include block from the late one; also
             tests/test_instance_include_order.py.
    Expects: rest_classes: the module's own classes. by_decl: identifier -> instance
             declaration. idents: every instance identifier.
    Returns: the early identifiers; empty when no module class needs one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `SubNameList EXTENDS LinkedList[String]` puts `LinkedList[String]` early, and its
    covariant `iterator()` puts `LinkedListIterator[String]` early with it.
    """
    early: set = set()
    work = [
        getattr(c.extends, "name", None)
        for c in rest_classes
        if getattr(c, "extends", None) is not None
    ]
    # A module class's own `T[]` field holds that instance by value: it is complete
    # before the module's class layouts (switch gate).
    work += [b.name for c in rest_classes for b in _native_array_fields(c)]
    while work:
        name = work.pop()
        if name in idents and name not in early:
            early.add(name)
            decl = by_decl.get(name)
            if decl is not None:
                work.extend(
                    getattr(b, "name", None) for b in _complete_before(decl) if b is not None
                )
    return early


def emission(
    evir, instances: list[Instance], *, module_name: str, single_file: bool = False
) -> InstanceEmission:
    """Does:    splits a module build with template instances into the module's own view
             and one unit pair per instance.
    When:    cxx_emit/driver.emit_module, when the module has instances or its target is
             monomorphized; also tests/test_cxx_instances.py.
    Expects: evir: the verified EvIR. instances: from instances_of. module_name: the
             module's namespace. single_file: True for a `--single` build, whose
             instance bodies include no module header.
    Returns: an InstanceEmission: the module's renamed EvIR with instances and generic
             templates removed and one lookup dependency per home; the forward-
             declaration prelude (empty for no instances); the early include block
             (interface instances, and class instances a module class needs complete)
             and the late one; and the instance units in include order.
    Mutates: nothing on its input. An interface instance unit is rendered at once,
             while the unit list is built, to learn whether it has bodies.
    Fails:   never.
    Errors:  none of its own; an error from rename or an interface instance's render
             propagates.
    """
    module_view = rename(evir, instances, module_name)
    root = module_view.root
    idents = {i.ident for i in instances}
    inst_classes = tuple(c for c in root.classes if c.id.name in idents)
    inst_ifaces = tuple(c for c in root.interfaces if c.id.name in idents)
    # The generic template emits no C++: every use of it is an instance now.
    rest_classes = tuple(c for c in root.classes if c.id.name not in idents and not c.type_params)
    rest_ifaces = tuple(
        c
        for c in root.interfaces
        if c.id.name not in idents and not getattr(c, "type_params", None)
    )
    # One lookup module PER HOME: the emitter qualifies a dependency's class by the
    # name of the module that lists it, and an instance lives in its home
    # namespace — `Array[HttpHeader]` is `ENVZN::`, never the consumer's.
    home_of = {i.ident: i.home for i in instances}
    lookups = tuple(
        dataclasses.replace(
            root,
            name=home,
            classes=tuple(c for c in inst_classes if home_of[c.id.name] == home),
            interfaces=tuple(c for c in inst_ifaces if home_of[c.id.name] == home),
            namespaces=(),
            structs=(),
            unions=(),
            enums=(),
            groups=(),
            conversions=(),
            foreign_binds=(),
            foreign_constants=(),
            foreign_type_binds=(),
            is_dep=True,
        )
        for home in sorted(set(home_of.values()))
    )
    module_evir = dataclasses.replace(
        module_view,
        root=dataclasses.replace(root, classes=rest_classes, interfaces=rest_ifaces),
        deps=tuple(module_view.deps) + lookups,
    )

    by_decl = {d.id.name: d for d in inst_classes + inst_ifaces}
    ordered = _include_order(instances, by_decl)
    prelude = [""] if instances else []  # no instances → no blank line (the unit stays as it was)
    for i in instances:
        kw = "class"
        prelude.append(f"namespace {i.home} {{ {kw} {i.ident}; }}   // {shown(i.symbol)}")

    def block(which: list[Instance]) -> list:
        """Does:    builds an include block: close the module's namespace, include each
                 instance header, reopen it.
        When:    emission, for the early (interface) and the late (class) block.
        Expects: which: the instances to include, in order.
        Returns: the lines; empty when `which` is empty.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if not which:
            return []
        return (
            [f"}} // namespace {module_name} (closed for the template instances)"]
            + [f'#include "{i.stem}.hpp"   // {shown(i.symbol)}' for i in which]
            + [f"namespace {module_name} {{", ""]
        )

    # An INTERFACE instance is a base a module class derives from, so it must be
    # complete before the module's class layouts; it names module classes only
    # through pointers, so the module's forward declarations suffice for it. A
    # CLASS instance may store a module class inline, so it follows the layouts —
    # unless a module class EXTENDS it: a base must be complete before the
    # subclass's layout (`Sub EXTENDS Base[Tag[int32]]`, nestedBaseArgSmoke). Such
    # an instance, and every instance its header needs complete (its own bases, its
    # covariant returns, its inline value classes), goes in the early block.
    early = _early_instances(rest_classes, by_decl, {i.ident for i in instances})
    iface_includes = block([i for i in ordered if i.is_interface or i.ident in early])
    includes = block([i for i in ordered if not i.is_interface and i.ident not in early])

    units = []
    # One renamed view per HOME, shared by every instance unit living there: the
    # rename walks the whole EvIR (the kernel dependency included), and doing it
    # per unit made a module with many instances quadratic — monoChainedHash-
    # DictionarySmoke ran 30+ CPU minutes flag-on.
    views: dict = {}
    for i in ordered:
        units.extend(
            _instance_units(evir, instances, i, module_name, views, single_file=single_file)
        )
    return InstanceEmission(
        module_evir=module_evir,
        prelude=prelude,
        includes=includes,
        units=units,
        instances=instances,
        iface_includes=iface_includes,
    )


def _instance_units(
    evir,
    instances: list[Instance],
    inst: Instance,
    module_name: str,
    views: dict | None = None,
    *,
    single_file: bool = False,
) -> list:
    """Does:    builds the units for one instance: its guarded header and its weak bodies.
    When:    emission, for each instance in include order.
    Expects: evir: the module's verified EvIR, not renamed. instances: every Instance.
             inst: this one. module_name: the module whose header the bodies include.
             views: home -> renamed view, shared across units, or None for no cache.
             single_file: True when the bodies must not include a module header.
    Returns: `(file name, render, compiles)` tuples: the `.hpp` (not compiled), then
             the `.cpp` (compiled) for a class, or for an interface that has bodies
             (its forwarders).
    Mutates: `views`, when a home's view is first built. An interface instance renders
             here and now, to learn whether it has bodies; a class renders lazily.
    Fails:   never.
    Errors:  none of its own; an error from the emitter propagates when the instance
             renders.
    """
    from compiler.cxx_emit.emitter import IrEmitter

    def emitter():
        """Does:    builds the IrEmitter for this instance over its home's renamed view,
                 and finds the instance's declaration in it.
        When:    rendered, on the first render.
        Expects: nothing; it closes over the instance, its EvIR and the view cache.
        Returns: (an IrEmitter writing weak definitions for a library in the instance's
                 home, the instance's class or interface declaration).
        Mutates: `views`, caching the home's view: renamed, generic methods dropped,
                 C++ keywords mangled once.
        Fails:   never.
        Errors:  StopIteration when the view lacks the instance's declaration: a
                 compiler bug, never a user error.
        """
        if views is not None and inst.home in views:
            view = views[inst.home]
        else:
            view = rename(evir, instances, inst.home)
            # Generic methods go, as in the module's view and the kernel's (driver.py,
            # kernel_emit.py): an instance's own generic members are monomorphized per call, so the
            # generic is dead C++ — and its body may convert through a type
            # parameter no operator exists for until a call binds it. Unconditional
            # here: an instance exists only because the template round ran, and that
            # round is what instantiates its members per call — a `--single` target,
            # which carries no `monomorphized` flag, included.
            view = drop_generic_methods(view)
            # The C++-keyword rename, applied ONCE per view rather than by
            # each instance's emitter: every instance of a home shares this view.
            view = cxx_names.mangle_keywords(view)
            if views is not None:
                views[inst.home] = view
        e = IrEmitter(
            dataclasses.replace(
                view,
                target=dataclasses.replace(
                    view.target, module_name=inst.home, is_executable=False, entry_class=None
                ),
                # The unit renders in the instance's home namespace: its universe says
                # so, and types of every other module are qualified from there.
                types=dataclasses.replace(view.types, home_module=inst.home),
            ),
            keywords_mangled=True,
        )
        e._weak_definitions = True
        return e, next(
            d
            for d in list(view.root.classes) + list(view.root.interfaces)
            if d.id.name == inst.ident
        )

    state: dict = {}

    def rendered():
        """Does:    renders the instance once and caches the parts both files share.
        When:    header, bodies, and _instance_units itself for an interface.
        Expects: nothing.
        Returns: the cache: `decl` (the declaration, with a class's template method
                 definitions), `defs` (the out-of-line bodies) and `statics` (A13: the
                 static accessors the bodies read, rendered last).
        Mutates: `state`, filled on the first call.
        Fails:   never.
        Errors:  none of its own; an emitter error propagates.
        """
        if not state:
            e, decl = emitter()
            if inst.is_interface:
                state["decl"] = e.emit_interface(decl)
                state["defs"] = list(getattr(e, "_pending_class_defs", None) or [])
            else:
                state["decl"] = e.emit_class(decl)
                state["defs"] = list(getattr(e, "_pending_class_defs", None) or [])
                # Template methods are instantiated by their callers (decl_class).
                state["decl"] = "\n\n".join(
                    [state["decl"]] + list(getattr(e, "_pending_class_template_defs", None) or [])
                )
            # A13: the static accessors the instance's bodies read, rendered last so
            # every body has recorded its uses. Both files carry them (guarded).
            state["statics"] = e.static_value_block()
        return state

    using = [] if inst.home == _KERNEL else ["using namespace ENVZN;"]

    def header() -> str:
        """Does:    renders the instance's guarded `.hpp`: statics, then the declaration in
                 its home namespace.
        When:    the header unit's render, called by the pipeline.
        Expects: nothing.
        Returns: the header text.
        Mutates: the render cache, through rendered.
        Fails:   never.
        Errors:  none of its own; an emitter error propagates.
        """
        r = rendered()
        return "\n".join(
            [
                f"// {shown(inst.symbol)} — a template instance, generated.",
                f"#ifndef {inst.guard}",
                f"#define {inst.guard}",
                "",
                *r["statics"],
                f"namespace {inst.home} {{",
                *using,
                "",
                r["decl"],
                "",
                f"}} // namespace {inst.home}",
                f"#endif // {inst.guard}",
                "",
            ]
        )

    def bodies() -> str:
        """Does:    renders the instance's `.cpp`: its weak bodies in its home namespace,
                 after an include of the module's header (none for a single file).
        When:    the bodies unit's render, called by the pipeline.
        Expects: nothing.
        Returns: the `.cpp` text.
        Mutates: the render cache, through rendered.
        Fails:   never.
        Errors:  none of its own; an emitter error propagates.
        """
        r = rendered()
        return "\n".join(
            [
                f"// {shown(inst.symbol)} — its bodies, weak.",
                # A single file has no header: its own `.cpp` includes these
                # bodies at its end, after every class they store.
                *(
                    []
                    if single_file
                    else [
                        f'#include "{module_name}.hpp"   // places this instance after the classes it stores'
                    ]
                ),
                "",
                *r["statics"],
                f"namespace {inst.home} {{",
                *using,
                "",
                *[d + "\n" for d in r["defs"]],
                f"}} // namespace {inst.home}",
                "",
            ]
        )

    out = [(f"{inst.stem}.hpp", header, False)]
    # An interface instance has bodies too:
    # its forwarding members, defined out of line like a class's methods.
    if not inst.is_interface or rendered()["defs"]:
        out.append((f"{inst.stem}.cpp", bodies, True))
    return out


# ── the kernel (its headers are included INSIDE `namespace ENVZN`) ──────────


def kernel_view(program):
    """Does:    gives the kernel's AST for the per-class orchestration, without template
             instances (each is rendered into units of its own), archetypes, or generic
             templates (they emit no C++).
    When:    kernel_emit.render_kernel_units; driver/pipeline._lower_and_emit_kernel,
             for the CONVERSIONS order check.
    Expects: program: the kernel Program.
    Returns: a copy with only the kept classes and interfaces; everything else shared.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """

    def keep(d):
        """Does:    tests whether a declaration belongs in the kernel's own view.
        When:    kernel_view, for each class and interface.
        Expects: d: the declaration.
        Returns: False for an instance, an archetype or a generic template; else True.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return not (
            getattr(d, "template_id", None)
            or getattr(d, "is_archetype", False)
            or getattr(d, "type_params", None)
        )

    return dataclasses.replace(
        program,
        classes=[d for d in program.classes if keep(d)],
        interfaces=[d for d in program.interfaces if keep(d)],
    )


@dataclass(frozen=True)
class KernelInstanceUnits:
    forward_decls: str  # EV_instance_decls.hpp text
    iface_stems: list  # header stems, interface instances, in order
    class_stems: list  # header stems, class instances, in order
    files: list  # [(file name, text)]
    sources: list  # the `.cpp` file names
    store_stems: list = dataclasses.field(default_factory=list)  # native-array instances, in order


def _signature_forward_decls(root, ordered, by_decl) -> list:
    """Does:    forward-declares every kernel class or struct that an INTERFACE instance's,
             or a native array instance's, method signatures name.
    When:    kernel_instance_units, building EV_instance_decls.hpp.
    Expects: root: the kernel's IR root. ordered: the instances in include order.
             by_decl: identifier -> declaration.
    Returns: `class N;` lines, sorted, then `struct N;` lines, sorted; an instance's own
             class is never listed.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Interface instances are included ahead of every
    class layout, and a generic interface used to be a C++ template that named
    no concrete type — `Equatable[DataValue]` names `DataValue` before its header
    is reached. The `EV_interfaces.hpp` rule (`_interface_forward_decls`), for
    instances.
    """
    from compiler.common.resolved_type import TypeKind

    instance_names = {i.ident for i in ordered}
    classes = {c.id.name for c in root.classes} - instance_names
    structs = {st.id.name for st in getattr(root, "structs", ()) or ()}
    named: set = set()

    def walk(t):
        """Does:    records every class, value class or struct a signature type names.
        When:    _signature_forward_decls, on each return, param and extra-return type;
                 and itself, on each type argument.
        Expects: t: a ResolvedType, or None.
        Returns: nothing.
        Mutates: `named`, the enclosing set of names.
        Fails:   does nothing for None.
        Errors:  never.
        """
        if t is None:
            return
        if t.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.STRUCT) and t.decl is not None:
            named.add(t.decl.name)
        for a in t.args:
            walk(a)

    for inst in ordered:
        # A native array's instance precedes every class layout too,
        # so the STRUCT its signatures name (`T remove(i)`) is declared ahead.
        if not inst.is_interface and not inst.holds_store:
            continue
        for m in by_decl[inst.ident].methods:
            walk(m.return_type)
            for p in tuple(m.params) + tuple(m.extra_returns):
                walk(p.type)
    return [f"class {n};" for n in sorted(named & classes)] + [
        f"struct {n};" for n in sorted((named & structs) - classes)
    ]


def kernel_instance_units(ir_emitter, instances: list[Instance]) -> KernelInstanceUnits:
    """Does:    renders every kernel instance's header (no namespace wrapper: the
             aggregator is included inside `namespace ENVZN`) and weak bodies, and the
             EV_instance_decls.hpp forward declarations.
    When:    kernel_emit.render_kernel_units, when the kernel has instances.
    Expects: ir_emitter: the kernel's ONE IrEmitter, whose temp counters run across
             every kernel unit. instances: from instances_of.
    Returns: a KernelInstanceUnits: the forward-declaration text, the interface,
             class and native-array (store) header stems in include order, every file
             as (name, text), and the `.cpp` names. A `.cpp` is written for a class
             and for an interface that has bodies (its forwarders).
    Mutates: ir_emitter: its emit state (static values, pending definitions);
             `_weak_definitions` is set for each render and cleared after it, even when
             it raises.
    Fails:   never.
    Errors:  none of its own; an emitter error propagates.
    """
    root = ir_emitter.ir.root
    by_decl = {d.id.name: d for d in list(root.classes) + list(root.interfaces)}
    ordered = _include_order(instances, by_decl)
    files: list = []
    sources: list = []
    for inst in ordered:
        decl = by_decl[inst.ident]
        before = set(ir_emitter._static_values)
        ir_emitter._weak_definitions = True
        try:
            if inst.is_interface:
                text = ir_emitter.emit_interface(decl)
                defs = list(getattr(ir_emitter, "_pending_class_defs", None) or [])
            else:
                text = ir_emitter.emit_class(decl)
                defs = list(getattr(ir_emitter, "_pending_class_defs", None) or [])
                # Template methods are instantiated by their callers (decl_class).
                text = "\n\n".join(
                    [text] + list(getattr(ir_emitter, "_pending_class_template_defs", None) or [])
                )
        finally:
            ir_emitter._weak_definitions = False
        files.append(
            (
                f"{inst.stem}.hpp",
                "\n".join(
                    [
                        f"// {shown(inst.symbol)} — a kernel template instance, generated.",
                        "// Included from EV_kernel_includes.hpp, inside `namespace ENVZN`.",
                        f"#ifndef {inst.guard}",
                        f"#define {inst.guard}",
                        "",
                        text,
                        "",
                        f"#endif // {inst.guard}",
                        "",
                    ]
                ),
            )
        )
        if not inst.is_interface or defs:
            # (An interface instance has bodies: its forwarders.)
            # The accessors this instance's bodies read, as in a module's
            # instance unit — inside the `namespace ENVZN` the bodies open, so
            # unwrapped. Guarded: EV_method_defs.hpp (through ENVZN.hpp) defines
            # the kernel's whole set too.
            own = set(ir_emitter._static_values) - before
            statics = ir_emitter.static_value_block(namespaced=False, keys=own) if own else []
            files.append(
                (
                    f"{inst.stem}.cpp",
                    "\n".join(
                        [
                            f"// {shown(inst.symbol)} — its bodies, weak.",
                            '#include "ENVZN.hpp"',
                            "",
                            "namespace ENVZN {",
                            "",
                            *statics,
                            *[d + "\n" for d in defs],
                            "} // namespace ENVZN",
                            "",
                        ]
                    ),
                )
            )
            sources.append(f"{inst.stem}.cpp")
    forward = (
        "\n".join(
            [
                "// AUTO-GENERATED — every kernel template instance, forward-declared.",
                "// Included first, inside `namespace ENVZN`.",
                "#pragma once",
                "",
            ]
            + _signature_forward_decls(root, ordered, by_decl)
            + [f"class {i.ident};   // {shown(i.symbol)}" for i in instances]
        )
        + "\n"
    )
    return KernelInstanceUnits(
        forward_decls=forward,
        iface_stems=[i.stem for i in ordered if i.is_interface],
        class_stems=[i.stem for i in ordered if not i.is_interface and not i.holds_store],
        store_stems=[i.stem for i in ordered if i.holds_store],
        files=files,
        sources=sources,
    )
