# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/instances.py — template instances in the C++ backend
# (#76 §9.1, §10.3, §10.4; plan Phase 6).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.cxx_emit.instances
#
# THE RENAME AT THE ENTRANCE (§9.1, Brian 2026-09-23). The analyzer and the IR
# carry an instance's §9 symbol (`ENVZN:Array[ENVZN:String]`); it is not a C++
# identifier. One walk over the verified IR, before the emitter sees it, swaps
# each known instance symbol for its §9.1 identifier (`_EV_IM5ENVZN5Array…E`), so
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
# EVERY INSTANCE, ITS OWN FILES (§10.3). `<build>/_<stem>_<hash4>.hpp` declares
# the class, guarded by `_EV_INST_<hash16>` so every module's copy of one
# instance compiles once per unit; `.cpp` holds its bodies, WEAK with default
# visibility (L1), so every image's copy coalesces. An interface instance is
# header-only. The `.cpp` includes the instantiating module's header, which
# places the instance headers after its own class layouts (§10.3's include rule:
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
    symbol: str  # §9 type symbol, the analyzer's and the IR's name
    ident: str  # §9.1 C++ class identifier
    home: str  # the template's home module — the instance's C++ namespace
    stem: str  # §9.2 file name, without extension
    guard: str  # §9.3 include guard
    is_interface: bool
    # A native array's backing class (NativeArray[T] / NativeNdArray[T]): it holds
    # only its C-struct store, and kernel classes hold IT by value (`String`'s
    # `char32[]`), so its class header precedes every kernel class (step 0b).
    holds_store: bool = False


def instances_of(evir) -> list[Instance]:
    """Every class and interface instance in the module's IR, in IR order."""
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
    """`evir` without its generic METHODS (§11): monomorphized, every call names a
    member instance, so a `template <class T>` member is dead C++ — and one that
    names a generic class (`Mda.row[T]` returns `Column<T>`) no longer compiles,
    because the generic class emits nothing either (§10.3)."""

    def keep(ms):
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
    """`evir` with every instance symbol replaced by its identifier, qualified for
    a unit whose namespace is `unit_home`. A unit that is not the compiled
    module's own (an instance unit) also qualifies every bare type of another
    module — the consumer's own `Widget` is `cSandbox::Widget` from `ENVZN::`."""
    by_symbol = {i.symbol: i for i in instances}
    pattern = (
        re.compile("|".join(re.escape(s) for s in sorted(by_symbol, key=len, reverse=True)))
        if by_symbol
        else None
    )
    memo: dict = {}
    from compiler.common.resolved_type import TypeId

    def qualifier(home: str) -> str | None:
        return None if home in (unit_home, _KERNEL) else home

    def spelled(i: Instance) -> str:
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
        inst = by_symbol.get(t.name)
        if inst is not None:
            return TypeId(inst.ident, qualifier(inst.home), inst.home)
        if (
            t.namespace is None
            and t.name not in nested
            and t.module not in _NO_NAMESPACE
            and t.module != unit_home
            and unit_home != getattr(evir.root, "name", None)
        ):
            # An instance unit names a type of the module that instantiated it, or of
            # a third module: from the home namespace it needs its module.
            return TypeId(t.name, t.module, t.module)
        return t

    def text(s: str) -> str:
        if s in by_symbol:
            return spelled(by_symbol[s])
        if pattern is not None and pattern.search(s):
            return pattern.sub(lambda m: by_symbol[m.group(0)].ident, s)
        return s

    def walk(x):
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
    """The symbol as a developer writes the type — `ENVZN:Box[monoBoxSmoke:VPt]` →
    `Box[VPt]` — for comments in generated C++, which the receipt must not match."""
    return re.sub(r"[A-Za-z_][A-Za-z0-9_]*:(?!:)", "", symbol)


def leaks(text_: str, instances: list[Instance]) -> list[str]:
    """The receipt: every instance symbol that survived into C++ text."""
    return [i.symbol for i in instances if i.symbol in text_]


# ── units ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class InstanceEmission:
    """What a module build with instances renders: the module's own IR (instances
    and generic templates removed; the instances visible to lookup as a dependency,
    §10.3's channel), the lines its units carry, and the instance units."""

    module_evir: object
    prelude: list
    includes: list
    units: list  # [(relative file name, render callable, compiles)]
    instances: list
    iface_includes: list = dataclasses.field(default_factory=list)


def _named_class(t):
    """The class `TypeId` a return type names, through a REFERENCE; else None."""
    from compiler.common.resolved_type import TypeKind

    while t is not None and t.kind is TypeKind.REFERENCE and t.args:
        t = t.args[0]
    return t.decl if t is not None and t.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS) else None


def _include_order(instances: list[Instance], by_symbol_decl: dict) -> list[Instance]:
    """Interfaces first, then classes with every instance a class EXTENDS or
    IMPLEMENTS ahead of it — a base must be complete where it is derived."""
    ident = {i.ident: i for i in instances}
    done: list[Instance] = []
    seen: set = set()

    def visit(i: Instance) -> None:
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
    """The types that must be complete where `decl`'s header declares it: its bases, the
    return class of each covariant override, and each value class it stores inline."""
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
    # value (§19.2), so that instance is complete first, like an inline value class.
    bases += _native_array_fields(decl)
    return bases


def _native_array_fields(decl) -> list:
    """The `NativeArray[T]` instances `decl`'s 1-D array fields hold by value, as
    named stand-ins for their declarations."""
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
    """The class instances a module class EXTENDS, closed over `_complete_before`:
    `SubNameList EXTENDS LinkedList[String]` puts `LinkedList[String]` early, and its
    covariant `iterator()` puts `LinkedListIterator[String]` early with it."""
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
    module_view = rename(evir, instances, module_name)
    root = module_view.root
    idents = {i.ident for i in instances}
    inst_classes = tuple(c for c in root.classes if c.id.name in idents)
    inst_ifaces = tuple(c for c in root.interfaces if c.id.name in idents)
    # The generic template emits no C++ (§10.3): every use of it is an instance now.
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
    """(file name, render, compiles) for one instance: its header and, for a class,
    its weak bodies. `views` caches the renamed EvIR per home across units."""
    from compiler.cxx_emit.emitter import IrEmitter

    def emitter():
        if views is not None and inst.home in views:
            view = views[inst.home]
        else:
            view = rename(evir, instances, inst.home)
            # §11, as the module's view and the kernel's (driver.py, kernel_emit.py):
            # an instance's own generic members are monomorphized per call, so the
            # generic is dead C++ — and its body may convert through a type
            # parameter no operator exists for until a call binds it. Unconditional
            # here: an instance exists only because the template round ran, and that
            # round is what instantiates its members per call — a `--single` target,
            # which carries no `monomorphized` flag, included.
            view = drop_generic_methods(view)
            # The C++-keyword rename (gh #485), applied ONCE per view rather than by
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
        r = rendered()
        return "\n".join(
            [
                f"// {shown(inst.symbol)} — a template instance, generated (#76 §10.3).",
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
        r = rendered()
        return "\n".join(
            [
                f"// {shown(inst.symbol)} — its bodies, weak (#76 §10.4 L1).",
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
    # An interface instance has bodies too since Phase 2 (LENS_LOWERING_DESIGN.md):
    # its forwarding members, defined out of line like a class's methods.
    if not inst.is_interface or rendered()["defs"]:
        out.append((f"{inst.stem}.cpp", bodies, True))
    return out


# ── the kernel (its headers are included INSIDE `namespace ENVZN`) ──────────


def kernel_view(program):
    """The kernel's AST for the per-class orchestration: no template instance (each
    is rendered into units of its own) and no generic template (it emits no C++,
    §10.3)."""

    def keep(d):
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
    """`class N;` / `struct N;` for every kernel class or struct an INTERFACE
    instance's signatures name. Interface instances are included ahead of every
    class layout, and a generic interface used to be a C++ template that named
    no concrete type — `Equatable[DataValue]` names `DataValue` before its header
    is reached. The `EV_interfaces.hpp` rule (`_interface_forward_decls`), for
    instances."""
    from compiler.common.resolved_type import TypeKind

    instance_names = {i.ident for i in ordered}
    classes = {c.id.name for c in root.classes} - instance_names
    structs = {st.id.name for st in getattr(root, "structs", ()) or ()}
    named: set = set()

    def walk(t):
        if t is None:
            return
        if t.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.STRUCT) and t.decl is not None:
            named.add(t.decl.name)
        for a in t.args:
            walk(a)

    for inst in ordered:
        # A native array's instance precedes every class layout too (step 0b),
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
    """Every kernel instance's header (no namespace wrapper: the aggregator is
    included inside `namespace ENVZN`) and weak bodies, rendered by the kernel's
    ONE emitter — its temp counters run across every kernel unit."""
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
                        f"// {shown(inst.symbol)} — a kernel template instance, generated (#76 §10.3).",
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
            # (An interface instance has bodies since Phase 2: its forwarders.)
            # A13: the accessors this instance's bodies read, as in a module's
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
                            f"// {shown(inst.symbol)} — its bodies, weak (#76 §10.4 L1).",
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
                "// AUTO-GENERATED — every kernel template instance, forward-declared",
                "// (#76 §10.3). Included first, inside `namespace ENVZN`.",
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
