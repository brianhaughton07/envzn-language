# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/instance_reach.py — which template-instance method bodies this
# image needs (#76 Phase 7).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.evir.instance_reach
#
# A C++ template compiled only the members a program called; an instance emits
# every one. This pass restores the template's economy: a method of an instance
# no reachable code calls is stamped `body_pruned`, and the backend writes its
# declaration and no body.
#
#   ROOTS   every body of every authored declaration (an instance's code is
#           reached only through them), and in each instance what the backend or
#           the runtime calls without an IrCall — every virtual (the vtable names
#           it), every INIT and the cleanup, operators, the AUTO clone, and the
#           `clone()` of a class with a CLEANUP: the backend writes that class's
#           copy constructor as a call to it (cxx_emit decl_class).
#   EDGES   an IrCall's callee, by (owner, name) — every overload of a called name
#           stays, and the name is followed up the EXTENDS chain, through authored
#           classes too; an IrCreate keeps the created class's INITs; a subscript
#           and a set-algebra operator keep the method the emitter writes for them.
#
# DECLARATIONS ARE NEVER PRUNED. A kernel instance's header is shared across
# images under one include guard, so every image must declare the full class; each
# image then emits weak bodies for exactly what IT reaches. A body pruned in error
# is an undefined symbol at link — a loud failure, never a silent one.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses

from compiler.common.kernel_names import SET_OP_METHOD
from compiler.evir import nodes as ir
from compiler.evir.ir_walker import iter_nodes
from compiler.evir.shape_queries import lowers_to_template


def _is_instance(c) -> bool:
    """Does:    tests whether a class is a template instance.
    When:    prune_instance_bodies (to find the instances, the authored roots, and which classes to
             stamp) and census.
    Expects: c: an IR class.
    Returns: True when the class carries a `template_id`; False for an authored class.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return getattr(c, "template_id", None) is not None


def _always_kept(m) -> bool:
    """Does:    tests whether a method's body must be kept whatever reaches it.
    When:    prune_instance_bodies, seeding the roots and again when it stamps each instance.
    Expects: m: an IR method.
    Returns: True for an override, a base virtual, an abstract or AUTO method, an operator (`__op_`
             name), or a method that lowers to a C++ TEMPLATE (a method type parameter, or a LAMBDA
             parameter, which is an abbreviated `auto`); False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The first four are methods the backend or the runtime reaches with no IrCall in
    sight. A template-lowered method's body is not this image's to prune: it lives in
    the instance's HEADER (cxx_emit decl_class), and that header is shared by every
    image under one include guard. Pruned by reach, it held the body only in an image
    that called it, so one instance had two headers and the other image's call met a
    declaration with no definition. An instance's header is a function of the instance
    alone; clang instantiates the template only where it is called, so keeping it costs
    nothing at run time.
    """
    return bool(
        m.is_override
        or m.is_base_virtual
        or m.is_abstract
        or m.is_auto
        or m.name.startswith("__op_")
        or lowers_to_template(m)
    )


def _bodies(c):
    """Does:    collects a class's construction and teardown bodies: its INITs and its cleanup.
    When:    prune_instance_bodies, for each authored root class and each instance, and its nested
             `construct` when an IrCreate reaches an instance.
    Expects: c: an IR class.
    Returns: a list of statement tuples: the primary INIT's body, each extra INIT's body, then the
             cleanup when there is one. Methods are NOT included; the caller adds them.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = []
    if c.init is not None:
        out.append(c.init.body)
    out += [x.body for x in (c.extra_inits or ())]
    if getattr(c, "cleanup", None):
        out.append(c.cleanup)
    return out


def _element_copyable(c, modules) -> bool:
    """Does:    decides whether a `NativeArray[X]` instance's elements can be copied, so its copy
             constructor (its `clone()`) can exist.
    When:    prune_instance_bodies, deciding whether an instance's `clone()` is a root because the
             backend writes its copy constructor as a call to it.
    Expects: c: an IR class. modules: the module and its dependencies, searched for the element
             class by its bare name.
    Returns: True for any class that is not a NativeArray instance, for an element that is not a
             class or interface (a primitive, STRUCT or ENUM), and for a class or interface with a
             `clone()` of its own or inherited through EXTENDS; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    When it is False, `clone()` is not kept for the copy, and the class's copy is
    deleted (decl_class): the array is move-only, as §19.2 says every array is, and a
    stray copy is a compile error instead of a call to a `clone()` the element does not
    have.
    """
    tid = getattr(c, "template_id", None)
    if getattr(tid, "name", tid) not in ("NativeArray", "ENVZN:NativeArray"):
        return True
    name = c.id.name
    if "[" not in name:
        return True
    elem = name.split("[", 1)[1].rsplit("]", 1)[0].rsplit(":", 1)[-1]
    by_name: dict[str, object] = {}
    for mod in modules:
        for k in list(getattr(mod, "classes", ()) or ()) + list(
            getattr(mod, "interfaces", ()) or ()
        ):
            by_name.setdefault(k.id.name.rsplit(":", 1)[-1], k)
    if elem not in by_name:
        return True  # a primitive, STRUCT or ENUM element
    # A class or an interface: a `clone()` of its own, or of anything it extends
    # (a class's base, an interface's parents).
    seen, work = set(), [by_name[elem]]
    while work:
        k = work.pop()
        if k is None or k.id.name in seen:
            continue
        seen.add(k.id.name)
        if any(m.name == "clone" for m in (getattr(k, "methods", None) or ())):
            return True
        ext = getattr(k, "extends", None)
        for e in ext if isinstance(ext, tuple) else ([ext] if ext is not None else []):
            work.append(by_name.get(e.name.rsplit(":", 1)[-1]))
    return False


def _virtual_names(root, deps, instances) -> dict:
    """Does:    maps each instance to the method names its vtable needs: every name declared by an
             interface it implements (transitively, through EXTENDS) or by a base class.
    When:    prune_instance_bodies, once, before it walks.
    Expects: root: the module's IR. deps: the dependency modules, which supply interfaces and base
             classes. instances: instance name mapped to its IR class.
    Returns: `{instance name: set of method names}`; an empty set for an instance with no interface
             and no base.
    Mutates: nothing.
    Fails:   an interface or base class not found in `root` or `deps` contributes no names.
    Errors:  never.

    The IR marks an interface implementation neither `is_override` nor
    `is_base_virtual`, yet C++ makes it virtual (it implements a pure virtual), so
    pruning it drops the vtable (`mda:Column[int32]` implements `IColumn`).
    """
    ifaces: dict = {}
    classes: dict = {}
    for mod in (root, *deps):
        for i in getattr(mod, "interfaces", ()) or ():
            ifaces.setdefault(i.id.name, i)
        for c in getattr(mod, "classes", ()) or ():
            classes.setdefault(c.id.name, c)

    def iface_names(name: str, seen: set) -> set:
        """Does:    collects the method names an interface and every interface it extends declare.
        When:    _virtual_names, for each interface an instance or its bases implement, and
                 recursively on itself.
        Expects: name: an interface name. seen: the interfaces already visited for this instance.
        Returns: the set of method names; empty for an unknown or already-visited interface.
        Mutates: `seen`, adding each interface it visits.
        Fails:   an empty set for an interface not in the world.
        Errors:  never.
        """
        i = ifaces.get(name)
        if i is None or name in seen:
            return set()
        seen.add(name)
        out = {m.name for m in i.methods}
        for parent in getattr(i, "extends", ()) or ():
            out |= iface_names(getattr(parent, "name", ""), seen)
        return out

    out: dict = {}
    for name, c in instances.items():
        names: set = set()
        seen: set = set()
        cur, chain = c, set()
        while cur is not None and cur.id.name not in chain:
            chain.add(cur.id.name)
            for impl in getattr(cur, "implements", ()) or ():
                names |= iface_names(getattr(impl, "name", ""), seen)
            if cur is not c:
                names |= {m.name for m in cur.methods}
            cur = classes.get(getattr(getattr(cur, "extends", None), "name", None))
        out[name] = names
    return out


def _class_of(expr) -> "str | None":
    """Does:    names the class an expression's value is, through REFERENCE / OPTIONAL wrappers.
    When:    prune_instance_bodies, for a set-algebra operator's left operand and a subscript's
             object.
    Expects: expr: an IR expression, or None.
    Returns: the declared name of the first type, peeling the first argument of each wrapper; None
             when no declared type is found.
    Mutates: nothing.
    Fails:   None for an untyped expression or one that never reaches a declaration.
    Errors:  never.
    """
    t = getattr(expr, "type", None)
    while t is not None and getattr(t, "decl", None) is None and t.args:
        t = t.args[0]
    return getattr(getattr(t, "decl", None), "name", None)


def prune_instance_bodies(root, deps=()):
    """Does:    stamps `body_pruned` on every template-instance method no reachable code calls (#76
             Phase 7).
    When:    build_ir's driver (evir/build_ir/driver.py), when the target is monomorphized and
             `EV_MONO_PRUNE` is not `0`.
    Expects: root: the module's IR. deps: the dependency modules, which supply the interfaces and
             base classes an instance's vtable answers to.
    Returns: a copy of `root` whose instance classes have their unreached methods stamped
             `body_pruned`; `root` itself when it holds no instance.
    Mutates: nothing; `root` is rebuilt with dataclasses.replace, never changed.
    Fails:   never.
    Errors:  never.

    The roots are every body of every authored class, namespace and conversion, and in
    each instance its INITs, cleanup, the always-kept methods, its vtable names and,
    for a class with a CLEANUP, the `clone()` its copy constructor calls. The walk
    follows calls, CREATEs, set-algebra operators and subscripts. A body pruned in
    error is an undefined symbol at link: a loud failure, never a silent one.
    """
    instances = {c.id.name: c for c in root.classes if _is_instance(c)}
    if not instances:
        return root
    # Every class, authored or instance, so a call through an authored subclass
    # reaches the instance base it EXTENDS (`Sub EXTENDS Base OF Tag[int32]`).
    classes: dict = {}
    for mod in (root, *deps):
        for c in getattr(mod, "classes", ()) or ():
            classes.setdefault(c.id.name, c)
    classes.update(instances)
    virtual = _virtual_names(root, deps, instances)
    kept: set = set()  # (instance name, method name)
    work: list = []  # node tuples still to walk

    def keep(owner: "str | None", name: str) -> None:
        """Does:    marks a called method kept on its owner and every class up the EXTENDS chain,
                 and queues each newly kept instance body for walking.
        When:    prune_instance_bodies' walk, for an IrCall's callee, a set-algebra operator's
                 method, and a subscript's `subscript` / `__op_index__`.
        Expects: owner: the class name the call is on, or None. name: the method name; every
                 overload of that name stays.
        Returns: nothing.
        Mutates: the enclosing `kept` set and `work` list.
        Fails:   does nothing for a None or unknown owner; an authored class in the chain is passed
                 through without being kept.
        Errors:  never.
        """
        seen: set = set()
        while owner is not None and owner in classes and owner not in seen:
            seen.add(owner)
            c = classes[owner]
            if owner in instances:
                for m in c.methods:
                    if m.name == name and (owner, name) not in kept:
                        kept.add((owner, name))
                        work.append(m.body)
            parent = getattr(c, "extends", None)
            owner = getattr(parent, "name", None)

    def construct(owner: "str | None") -> None:
        """Does:    marks an instance's INITs kept and queues its construction and cleanup bodies.
        When:    prune_instance_bodies' walk, for each IrCreate.
        Expects: owner: the created class's name, or None.
        Returns: nothing.
        Mutates: the enclosing `kept` set and `work` list.
        Fails:   does nothing for a class that is not an instance, or one already constructed.
        Errors:  never.
        """
        c = instances.get(owner)
        if c is not None and (owner, "INIT") not in kept:
            kept.add((owner, "INIT"))
            work.extend(_bodies(c))

    # roots — authored code, whole
    for c in root.classes:
        if not _is_instance(c):
            work.extend(_bodies(c))
            work.extend(m.body for m in c.methods)
    for ns in getattr(root, "namespaces", ()) or ():
        work.extend(m.body for m in ns.methods)
    for cv in getattr(root, "conversions", ()) or ():
        work.extend(getattr(op, "body", ()) for op in getattr(cv, "operators", ()) or ())
        work.extend(h.body for h in getattr(cv, "helpers", ()) or ())
    # roots — what each instance's backend and runtime call without an IrCall
    for name, c in instances.items():
        work.extend(_bodies(c))
        for m in c.methods:
            copy_is_clone = (
                m.name == "clone"
                and bool(getattr(c, "cleanup", None))
                and _element_copyable(c, (root, *deps))
            )
            if (_always_kept(m) or m.name in virtual[name] or copy_is_clone) and (
                name,
                m.name,
            ) not in kept:
                kept.add((name, m.name))
                work.append(m.body)

    while work:
        body = work.pop()
        for stmt in body or ():
            for nd in iter_nodes(stmt):
                if isinstance(nd, ir.IrCall):
                    callee = getattr(nd, "callee", None)
                    owner = getattr(getattr(callee, "owner", None), "name", None)
                    if owner is not None:
                        keep(owner, callee.name)
                elif isinstance(nd, ir.IrCreate):
                    construct(getattr(nd.cls, "name", None))
                elif isinstance(nd, ir.IrBinary) and nd.op in SET_OP_METHOD:
                    # `a |+| b` is `a->unionWith(b)`, written by the emitter.
                    keep(_class_of(nd.left), SET_OP_METHOD[nd.op])
                elif isinstance(nd, ir.IrIndex):
                    # A subscript on a class is a call the emitter writes:
                    # `->subscript(i)` (Array and its subclasses) or
                    # `->__op_index__(i)` — no IrCall carries it.
                    owner = _class_of(getattr(nd, "obj", None))
                    if owner is not None:
                        keep(owner, "subscript")
                        keep(owner, "__op_index__")

    def stamp(c):
        """Does:    stamps `body_pruned` on the methods of one instance that nothing reached.
        When:    prune_instance_bodies, for each class of `root`, after the walk.
        Expects: c: an IR class.
        Returns: `c` itself for an authored class; for an instance, a copy whose methods are kept as
                 they are when reached, always kept or a vtable name, and stamped otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if not _is_instance(c):
            return c
        methods = tuple(
            m
            if ((c.id.name, m.name) in kept or _always_kept(m) or m.name in virtual[c.id.name])
            else dataclasses.replace(m, body_pruned=True)
            for m in c.methods
        )
        return dataclasses.replace(c, methods=methods)

    return dataclasses.replace(root, classes=tuple(stamp(c) for c in root.classes))


def census(root) -> tuple[int, int]:
    """Does:    counts a module's instance methods and how many were pruned: the Phase 7
             measurement.
    When:    build_ir's driver, after prune_instance_bodies, when `EV_MONO_PRUNE_REPORT` is set.
    Expects: root: the module's IR.
    Returns: (instance methods, pruned); (0, 0) when the module holds no instance.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ms = [m for c in root.classes if _is_instance(c) for m in c.methods]
    return len(ms), sum(1 for m in ms if m.body_pruned)
