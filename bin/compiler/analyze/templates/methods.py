# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/methods.py — generic-METHOD instances.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.methods
#
# `Mda.row[T]`, `Picker.echo[T]`: the type arguments belong to the MEMBER, not to
# the type, so an instance is a member — a concrete method of the same owner,
# named `member_identifier` (`echo[int32]` → `_EV_IN4echoA5int32E`). The steps are
# the class path's, one level down:
#
#   COLLECT     every call written with type arguments (E2133 makes them explicit),
#               ground, in an authored body; the owner is the RECEIVER's type
#   SUBSTITUTE  copy the generic method, bind its type parameters, clear them
#   (fixpoint)  an instance body's own generic calls are collected in turn
#   PLACE       the instance joins its owner as one more member
#   RETARGET    the call names the instance and carries no type arguments
#
# Runs before the class path's COLLECT: `row[int64]` returns `Column[int64]`, a
# class use that only exists once the method is substituted.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses
import types as _types

from compiler.common import ast_nodes as ast
from compiler.common import primitives
from compiler.common.instance_names import member_identifier

from compiler.common import template_names
from .substitute import (
    _deepcopy,
    _qualifier_admits,
    _resolve_when_arms,
    _restamp,
    _stamp_presence_tests,
    _stamp_type_param_ownership,
    _subst_tree,
)

# DEAD-CANDIDATE 2026-12-03 — no reader in compiler/ or tests/: `Json::Codec.parse[T]` is an
# ordinary generic method now, so nothing skips these names. Remove after a clean full run:
# # The serde facade (`Json::Codec.parse[T]`) is concretized by codec synthesis,
# # which repoints each call at the synthesized `T__Codec` before emit and finds the
# # calls BY NAME. Instantiating them here would hide them from it. The serde
# # redesign owns this facade; until then its calls stay as written.
# _CODEC_SYNTHESIZED = frozenset({"parse", "parseStrict"})


@dataclasses.dataclass
class MethodInstance:
    owner: str  # the owner's declared name (`Picker`, `Mda`)
    method: str  # the generic method (`echo`)
    name: str  # the instance member (`_EV_IN4echoA5int32E`)
    decl: object  # the substituted MethodDecl
    home: str | None  # the owner's module


def _walk(node, want, out: list, depth: int = 0, seen: set | None = None) -> None:
    """Does:    collects every dataclass node under `node` that is an instance of `want`,
             walking lists, tuples and every dataclass field.
    When:    instantiate_methods (the calls in each body), _substitute_creates,
             _repoint_self, _point_self_calls_home; tests import it as a general AST walker.
    Expects: node: any AST value. want: a class or tuple of classes. out: the list to fill.
             depth, seen: recursion state; callers leave both at their defaults.
    Returns: nothing; matches are appended to `out` in walk order, outer node first.
    Mutates: out; seen, the identity set shared by one walk.
    Fails:   stops quietly below depth 90 and at a node already seen, so a cyclic AST ends;
             scalars, strings, None and classes are skipped.
    Errors:  never.
    """
    if seen is None:
        seen = set()
    if node is None or isinstance(node, (str, bytes, int, float, bool)) or depth > 90:
        return
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, (list, tuple)):
        for x in node:
            _walk(x, want, out, depth + 1, seen)
        return
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return
    if isinstance(node, want):
        out.append(node)
    for f in dataclasses.fields(node):
        _walk(getattr(node, f.name, None), want, out, depth + 1, seen)


def _names_type_param(t, tparams: set) -> bool:
    """Does:    tests whether a TypeRef names one of `tparams`, at the top or in any
             type argument.
    When:    instantiate_methods._instantiate_call, deferring a call whose type argument
             is an enclosing generic's own parameter.
    Expects: t: a TypeRef, or None. tparams: the type-parameter names in scope.
    Returns: True when `t` or a nested argument is named for one; False for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None:
        return False
    if getattr(t, "name", None) in tparams:
        return True
    return any(_names_type_param(p, tparams) for p in (getattr(t, "params", None) or ()))


def _owner_of(call, enclosing: str, expr_types: dict, owners: dict) -> str | None:
    """Does:    finds the declared name of the class or namespace a generic call's method
             belongs to.
    When:    instantiate_methods._instantiate_call, before looking up the generic.
    Expects: call: a MethodCallExpr. enclosing: the name of the class whose body holds it.
             expr_types: run 1's nid -> type table, or None. owners: name -> declaration of
             every class and dependency owner in reach.
    Returns: `enclosing` for `.echo[T](...)` (no receiver, or SELF); otherwise the receiver's
             type from `expr_types` when run 1 typed it, else the receiver as written (a
             namespace named directly, as an instance body's calls are: copies carry no
             types). Each candidate is tried whole, then with its `ns::` prefix dropped.
    Mutates: nothing.
    Fails:   returns None when no candidate is in `owners`.
    Errors:  never.
    """
    obj = getattr(call, "obj", None)
    if obj is None or isinstance(obj, ast.SelfRef):
        return enclosing
    t = (expr_types or {}).get(getattr(obj, "nid", None))
    candidates = [getattr(t, "name", None) if t is not None else None]
    if isinstance(obj, ast.VarRef):
        candidates.append(obj.name)
    for name in candidates:
        if not name:
            continue
        if name in owners:
            return name
        bare = name.rpartition("::")[2]
        if bare in owners:
            return bare
    return None


_DEFERRED = object()


def _receiver_template(call, expr_types: dict, class_templates: dict):
    """Does:    finds the template class whose instance receives a generic-method call.
    When:    instantiate_methods._request_class_member.
    Expects: call: a MethodCallExpr. expr_types: run 1's nid -> type table, or None.
             class_templates: template name -> declaration, the templates in reach.
    Returns: (template name, its declaration, the class's type arguments) when the receiver
             is typed as an instance of a template in `class_templates`. A native array IS
             its backing instance: `NativeArray[elem]` for one axis, `NativeNdArray`
             for N-D, so its argument list is `[elem]`.
    Mutates: nothing.
    Fails:   returns None for a call with no receiver or a SELF receiver, an untyped
             receiver, a native array whose backing template is not in reach, and any
             receiver that is not a template instance.
    Errors:  never.
    """
    obj = getattr(call, "obj", None)
    if obj is None or isinstance(obj, ast.SelfRef):
        return None
    t = (expr_types or {}).get(getattr(obj, "nid", None))
    if t is None:
        return None
    from .substitute import _native_backing

    _nb = _native_backing(t)
    if _nb is not None:
        decl = class_templates.get(_nb[0])
        return (_nb[0], decl, [_nb[1]]) if decl is not None else None
    if getattr(t, "params", None) and t.name in class_templates:
        return t.name, class_templates[t.name], list(t.params)
    return None


def _opaque_route(call, symbols) -> "tuple[str, list] | None":
    """Does:    maps an `opaque[T]->wrap(x)` / `->unwrap(d)` call to the generic of opaque's
             backing PRIMITIVE that serves it.
    When:    instantiate_methods, for each call in a body, before _instantiate_call.
    Expects: call: a MethodCallExpr. symbols: the module's symbol tables (not read).
    Returns: (the backing generic's name, [T]): `wrap` or `unwrap` for those methods,
             `peek` for a peek that carries `opaque_type_arg`. One `wrap[T]` / `unwrap[T]`
             serves every shape of T: its `MATCH T` arms (`WHEN IS ARRAY:`,
             `WHEN IS FOREIGN_TYPE:`, ...) are decided per instance.
    Mutates: nothing.
    Fails:   returns None when the receiver is not an OpaqueReceiver or the method is not
             one of the three. A T the qualifier refuses, a fixed-size array among them,
             makes no instance, and the caller puts the call back as written (E2114 / E2171
             in run 2).
    Errors:  never.

    `peek` is the non-destructive read of a C handle a FOREIGN argument takes inside
    UNSAFE, written (and marked) by analyze/opaque_calls; a developer's
    `opaque[H]->peek(x)` carries no `opaque_type_arg`, is never routed, and stays as
    written (E2078).
    """
    obj = getattr(call, "obj", None)
    if not isinstance(obj, ast.OpaqueReceiver):
        return None
    if call.method == "peek" and call.opaque_type_arg is not None:
        # The non-destructive read of a C handle a FOREIGN argument takes inside
        # UNSAFE, written by analyze/opaque_calls (which marks it): never routed
        # from a developer's `opaque[H]->peek(x)`, which stays as written (E2078).
        return "peek", [obj.type_arg]
    if call.method not in ("wrap", "unwrap"):
        return None
    return call.method, [obj.type_arg]


def _generic(owner_decl, method: str, arity: int):
    """Does:    finds the generic method of a given name and type-parameter count.
    When:    instantiate_methods._instantiate_call and _request_class_member.
    Expects: owner_decl: a ClassDecl or namespace declaration. method: the method name.
             arity: the number of type arguments the call wrote.
    Returns: the first method whose name and type-parameter count both match.
    Mutates: nothing.
    Fails:   returns None when none matches, or the owner has no methods.
    Errors:  never.
    """
    for m in getattr(owner_decl, "methods", None) or ():
        tps = getattr(m, "type_params", None) or ()
        if m.name == method and len(tps) == arity:
            return m
    return None


def _substitute_creates(decl, binding: dict) -> None:
    """Does:    points each unqualified `CREATE T()` in a substituted method at the type `T`
             is bound to.
    When:    instantiate_method, after the WHEN arms are resolved (genericCreateSmoke's
             `make[T]`).
    Expects: decl: the substituted MethodDecl. binding: type-parameter name -> bound TypeRef.
    Returns: nothing.
    Mutates: each matching CreateExpr in `decl`: class_name, class_namespace and, when the
             bound type has arguments and the CREATE wrote none, type_args (restamped copies).
    Fails:   never; a qualified CREATE, or one naming no bound parameter, is left alone.
    Errors:  never.

    `CREATE T()` names its class as a STRING, which TypeRef substitution does not reach.
    """
    creates: list = []
    _walk(decl, ast.CreateExpr, creates)
    for cx in creates:
        if cx.class_namespace is not None:
            continue  # a qualified CREATE target never names a type parameter
        bound = binding.get(getattr(cx, "class_name", None))
        if bound is None:
            continue
        cx.class_name = bound.name
        cx.class_namespace = getattr(bound, "namespace", None) or None
        if getattr(bound, "params", None) and not cx.type_args:
            cx.type_args = [_restamp(_deepcopy(p)) for p in bound.params]


def instantiate_method(
    generic, args, *, declared_in: dict, hierarchy=None, symbols=None
) -> tuple[str, ast.MethodDecl]:
    """Does:    builds one generic method's instance: a copy with its type parameters bound
             to ground arguments, its WHEN arms decided, and its member name.
    When:    instantiate_methods._instantiate_call (a namespace's or class's own generic)
             and _lift_to_host (a template class's generic, lifted to a host function).
    Expects: generic: the generic MethodDecl. args: ground TypeRefs, one per type parameter,
             in order. declared_in: bare name -> module, for naming the arguments.
             hierarchy: the type hierarchy, or None. symbols: the module's tables, or None.
    Returns: (instance name, substituted MethodDecl); the name is `member_identifier`'s
             (`echo[int32]` -> `_EV_IN4echoA5int32E`).
    Mutates: nothing passed in; it works on deep copies of `generic` and `args`. The new
             decl carries dropped_arm_reads (read by W10091, substitute.py), instance_args,
             and empty type_params and qualifier.
    Fails:   never quietly.
    Errors:  InstanceNameError (a ValueError) when an argument has no name or no module, and
             FixedArrayArgumentError for a fixed-size array argument; errors from
             substitution propagate.

    instance_args holds the type arguments as symbols (`appb:Thing`): a dependency's
    instance is checked from its HOME's view, where the caller's types resolve only as the
    arguments it supplied (cross_module_diagnostics._validate_as_home).
    """
    args = tuple(_deepcopy(a) for a in args)
    tparams = [
        p if isinstance(p, str) else getattr(p, "name", str(p)) for p in (generic.type_params or ())
    ]
    binding = {p: a for p, a in zip(tparams, args)}
    undecided: list = []
    decl = _deepcopy(generic)
    holder = _types.SimpleNamespace(
        methods=[decl], fields=[], init=None, extra_inits=[], operators=[]
    )
    _stamp_presence_tests(holder, binding)
    _stamp_type_param_ownership(holder, set(tparams))
    decl = _subst_tree(decl, binding, undecided)
    dropped: set = set()
    decl = _resolve_when_arms(decl, binding, hierarchy, undecided, symbols=symbols, dropped=dropped)
    decl.dropped_arm_reads = frozenset(dropped)  # W10091 reads it (substitute.py)
    _substitute_creates(decl, binding)
    _restamp(decl)
    rendered = [template_names.render(template_names._arg(a, declared_in)) for a in args]
    name = member_identifier(generic.name, rendered)
    decl.name = name
    # The type arguments, as symbols (`appb:Thing`): a dependency's instance is checked
    # from its HOME's view, where the caller's types resolve only as the arguments it
    # supplied (cross_module_diagnostics._validate_as_home).
    decl.instance_args = rendered
    decl.type_params = []
    decl.qualifier = None
    return name, decl


def instantiate_methods(
    program, *, dep_owners: dict | None = None, class_templates: dict | None = None
) -> list[MethodInstance]:
    """Does:    makes every generic-method instance `program` needs, places each in its
             owner, and retargets every call to its instance, to a fixpoint.
    When:    templates/flip, before the class path's COLLECT (a method's return type may be
             a class use that exists only once the method is substituted).
    Expects: program: the run-1 Program, with symbols and expr_types. dep_owners: a
             dependency's published owner (a namespace or PRIMITIVE with generic methods)
             -> its declaration, or None. class_templates: a dependency's template classes
             -> declaration, or None.
    Returns: one MethodInstance per distinct (owner, instance name); [] when nothing calls
             a generic method with ground type arguments.
    Mutates: program.classes (each host appended) and their methods; this module's owners'
             methods (each own instance appended); every retargeted MethodCallExpr (method,
             type_args, obj, args, used_arrow).
    Fails:   a call it cannot instantiate (no generic of that name and arity, an argument
             the qualifier refuses, an argument with no module) is left as written for
             run 2 to report.
    Errors:  none of its own; an error from substitution or a template member's naming
             propagates.

    An instance of a dependency's owner is returned with `home` set and is NOT placed in
    the owner, whose declaration is closed: the instance lives in a host this module
    declares. An instance body's own generic calls are scanned in turn.
    """
    symbols = getattr(program, "symbols", None)
    declared_in = dict(getattr(symbols, "declared_in", {}) or {})
    # A typed C handle is a template argument now (`opaque[SSL]->wrap(h)`): its
    # identity's module is the FOREIGN pseudo-module, as in every TypeId the IR
    # mints for it — so the instance is named `…[FOREIGN:SSL]`.
    from compiler.common.resolved_type import FOREIGN_MODULE

    for handle_name in getattr(symbols, "foreign_type_names", None) or ():
        declared_in.setdefault(handle_name, FOREIGN_MODULE)
    current = getattr(symbols, "current_module", None)
    expr_types = getattr(program, "expr_types", None) or {}
    own = {c.name: c for c in (getattr(program, "classes", None) or ())}
    owners = {**(dep_owners or {}), **own}
    templates_in_reach = {
        **(class_templates or {}),
        **{n: c for n, c in own.items() if getattr(c, "type_params", None)},
    }

    made: dict = {}  # (owner, instance name) → MethodInstance
    work: list = []  # (enclosing class, member) to scan
    hosts: dict = {}  # dependency owner → its host ClassDecl here

    def host(owner: str, decl=None, home=None):
        """Does:    returns the host for `owner`'s instances, making it on first use.
        When:    instantiate_methods, for a dependency namespace's instance, and
                 _request_class_member, for a template class's lifted member.
        Expects: owner: the owner's declared name. decl: the template class, for a TEMPLATE
                 class's host; None for a dependency owner (read from `owners`). home: the
                 owner's module, or None to look it up.
        Returns: the host ClassDecl: a copy of the published namespace without its members,
                 named host_name(home, owner) and carrying the HOME's identity (D-a:
                 `template_id = home:Owner`) so its code is read as the home's. A PRIMITIVE's
                 host, and a TEMPLATE class's (`decl`, `home` given), is a NAMESPACE of its
                 lifted members, with no fields, INITs, CLEANUP or implements_refs.
        Mutates: hosts; program.classes, which the new host is appended to.
        Fails:   never.
        Errors:  never; with no `decl`, `owner` always comes from `owners`.
        """
        if owner not in hosts:
            src = decl if decl is not None else owners[owner]
            home = home or declared_in.get(owner) or getattr(src, "module_name", None) or ""
            h = _deepcopy(src)
            if decl is not None:
                h.is_primitive = True  # → the NAMESPACE arm below: no fields, no INIT
                h.type_params = []
                h.qualifier = None
            h.methods = []
            if getattr(h, "is_primitive", False):
                # A PRIMITIVE's generics are its static members (`Opaque.wrap[T]`
                # builds the value it returns): its host is a NAMESPACE of their
                # instances, carrying none of the value's fields, INITs or CLEANUP.
                h.is_primitive = False
                h.class_kind = ast.ClassKind.NAMESPACE
                h.fields = []
                h.init = None
                h.extra_inits = []
                h.cleanup = []
                h.implements_refs = []  # the structured edge readers use
            h.name = host_name(home, owner)
            h.template_id = f"{home}:{owner}"
            if hasattr(h, "is_forward_decl"):
                h.is_forward_decl = False
            _restamp(h)
            hosts[owner] = h
            program.classes.append(h)
        return hosts[owner]

    _h: list = []

    def _hierarchy():
        """Does:    returns the type hierarchy, built once on first need.
        When:    instantiate_methods._instantiate_call and _request_class_member, passing it to
                 instantiate_method and _lift_to_host.
        Expects: nothing.
        Returns: symbols.hierarchy, else a freshly built one; None when the program has no
                 symbols.
        Mutates: _h, the one-slot cache.
        Fails:   never.
        Errors:  none of its own; build_type_hierarchy's errors propagate.

        Without it a `WHEN T IMPLEMENTS I` in a generic METHOD could not be decided, kept both
        arms, and left `T` in the instance (E1096). `WHEN T IS <primitive>` needs no hierarchy,
        which is why MATCH T over primitives worked.
        """
        if not _h:
            from compiler.analyze.type_hierarchy import build_type_hierarchy

            _h.append(
                None if symbols is None else (symbols.hierarchy or build_type_hierarchy(symbols))
            )
        return _h[0]

    def bodies(c):
        """Does:    lists the bodies of a class whose calls are generic-method uses.
        When:    instantiate_methods, seeding the work list from each non-template own class.
        Expects: c: a ClassDecl.
        Returns: its non-generic methods, then its INIT and extra INITs, then its CLEANUP when
                 it has one (`opaque[H]->unwrap(.blob)` on close is a use too).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        out = [
            m for m in (getattr(c, "methods", None) or ()) if not getattr(m, "type_params", None)
        ]
        out += [
            x
            for x in [getattr(c, "init", None)] + list(getattr(c, "extra_inits", None) or ())
            if x is not None
        ]
        if getattr(c, "cleanup", None):
            # A CLEANUP's calls are uses too (`opaque[H]->unwrap(.blob)` on close).
            out.append(c.cleanup)
        return out

    for c in own.values():
        if getattr(c, "type_params", None):
            continue  # a class template's bodies are its instances'
        for m in bodies(c):
            work.append((c.name, m, set()))
    # A CONVERSIONS host's operators and helpers are bodies too: a conversion may
    # call a generic method (`cps->convertFrom[binary](…)` in TextConverter).
    for cv in getattr(program, "conversions", None) or ():
        for m in list(getattr(cv, "operators", None) or ()) + list(
            getattr(cv, "helpers", None) or ()
        ):
            work.append((cv.name, m, set()))

    def _instantiate_call(call, enclosing, tparams):
        """Does:    makes the instance a call to a namespace's or this module's generic method
                 needs, or routes a template class's to _request_class_member.
        When:    instantiate_methods, for each MethodCallExpr in a body on the work list.
        Expects: call: the MethodCallExpr. enclosing: the name of the class holding it.
                 tparams: the enclosing body's type-parameter names.
        Returns: (owner, generic, instance name, instance decl), the decl marked
                 qualifier_admitted; _DEFERRED when an argument names an enclosing type
                 parameter (each instance of the enclosing generic makes its own).
        Mutates: through _request_class_member, when the owner is unknown or a template
                 class: the call and the host it is retargeted to.
        Fails:   returns None for a call with no type arguments, a template-class or unknown
                 owner (after _request_class_member), no generic of that name and arity, an
                 argument the qualifier rejects (the call stays as written, so run 2
                 reports E2114 at the use site), and an argument with no module (the
                 ValueError from instantiate_method is caught).
        Errors:  none of its own; _request_class_member's propagate.
        """
        targs = list(getattr(call, "type_args", None) or ())
        if not targs:
            return None
        if any(_names_type_param(a, tparams) for a in targs):
            return _DEFERRED
        owner = _owner_of(call, enclosing, expr_types, owners)
        if owner is None or getattr(owners.get(owner), "type_params", None):
            _request_class_member(call, targs)
            return None
        generic = _generic(owners[owner], call.method, len(targs))
        if generic is None:
            return None
        if not _qualifier_admits(
            generic, targs, symbols, home=declared_in.get(owner) if owner not in own else None
        ):
            # As for a class: no instance over an argument the
            # qualifier rejects. The call stays as written, so the use site's
            # E2114 is reported by run 2.
            return None
        try:
            name, decl = instantiate_method(
                generic, targs, declared_in=declared_in, hierarchy=_hierarchy(), symbols=symbols
            )
        except ValueError:
            return None  # an argument with no module: left as written
        decl.qualifier_admitted = True  # admitted above (QUALIFIER_ADMITS_INSTANCE)
        return owner, generic, name, decl

    def _request_class_member(call, targs):
        """Does:    instantiates a TEMPLATE class's generic method, called on one of its
                 instances, as a function of a host this module declares, and retargets the call.
        When:    instantiate_methods._instantiate_call, when the call's owner is unknown or a
                 template class (`wide->convertFrom[int32](a, n)` on `NativeArray[int64]`).
        Expects: call: the MethodCallExpr. targs: its written type arguments, all ground.
        Returns: nothing.
        Mutates: hosts and program.classes (through host); the host's methods and `made` and
                 the work list, on the member's first use; the call, which becomes
                 `Host.member(wide, a, n)`: receiver moved to the first argument, obj the host,
                 method the member, no type arguments, used_arrow False.
        Fails:   does nothing when the receiver is not a template instance in reach, the
                 template has no generic of that name and arity, or the qualifier refuses an
                 argument (the call stays as written: run 2 reports E2114).
        Errors:  none of its own; InstanceNameError from naming the instance or its arguments
                 propagates (it is not caught here, unlike in _instantiate_call).

        The instance may be another module's (the kernel's), and one C++ class cannot carry
        different members in different modules, so the member instance lives in a host THIS
        module declares, as a function taking the receiver first.
        """
        found = _receiver_template(call, expr_types, templates_in_reach)
        if found is None:
            return
        tname, tdecl, class_args = found
        generic = _generic(tdecl, call.method, len(targs))
        if generic is None:
            return
        if not _qualifier_admits(
            generic, targs, symbols, home=declared_in.get(tname) if tname not in own else None
        ):
            return  # the call stays as written: run 2 reports E2114
        home = template_names_home(tname)
        instance = template_names.mangled_name(home, tname, class_args, declared_in)
        rendered = [
            template_names.render(template_names._arg(a, declared_in))
            for a in list(class_args) + list(targs)
        ]
        member = member_identifier(call.method, rendered)
        h = host(tname, decl=tdecl, home=home)
        if (tname, member) not in made:
            decl = _lift_to_host(
                tdecl,
                generic,
                class_args,
                targs,
                member,
                instance,
                declared_in=declared_in,
                hierarchy=_hierarchy(),
                symbols=symbols,
            )
            decl.qualifier_admitted = True  # admitted above (QUALIFIER_ADMITS_INSTANCE)
            made[(tname, member)] = MethodInstance(tname, generic.name, member, decl, home)
            h.methods.append(decl)
            work.append((h.name, decl, set()))
        call.args = [call.obj] + list(call.args or [])
        call.obj = ast.VarRef(name=h.name)
        call.method = member
        call.type_args = []
        call.used_arrow = False

    def template_names_home(tname):
        """Does:    names the module a template class is declared in, its home.
        When:    instantiate_methods._request_class_member, naming the instance and the host.
        Expects: tname: the template's declared name.
        Returns: substitute._home's answer: the declaring module, else the current module.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        from .substitute import _home

        return _home(tname, symbols, current)

    while work:
        enclosing, member, tparams = work.pop()
        calls: list = []
        _walk(member, ast.MethodCallExpr, calls)
        for call in calls:
            opq = _opaque_route(call, symbols)
            written = None
            if opq is not None:
                # `opaque[T]->wrap(x)` / `->unwrap(d)`: the generic of opaque's backing
                # PRIMITIVE, chosen by T's shape.
                written = (
                    call.method,
                    call.type_args,
                    call.opaque_type_arg,
                    call.obj,
                    call.used_arrow,
                )
                call.method, call.type_args = opq
                call.opaque_type_arg = call.obj.type_arg  # E3050 still sees the T
                call.obj = ast.VarRef(name=primitives.backing_class("opaque") or "")
                call.used_arrow = False  # a hosted member: `.`
            made_one = _instantiate_call(call, enclosing, tparams)
            if written is not None and made_one is None:
                # No instance (a T the qualifier refuses, a fixed-size array): the
                # call goes back to `opaque[T]->…` as written, so run 2 reports it
                # there (E2114 / E2171) and not as a call on the class `Opaque`.
                (call.method, call.type_args, call.opaque_type_arg, call.obj, call.used_arrow) = (
                    written
                )
            if made_one is None or made_one is _DEFERRED:
                continue
            owner, generic, name, decl = made_one
            call.method = name
            call.type_args = []
            if owner not in own:
                # A DEPENDENCY's namespace: its declaration is closed, so the
                # instance lives in a host this module declares, and the call is
                # pointed at it.
                h = host(owner)
                call.obj = _replace_receiver(call.obj, h.name)
            if (owner, name) in made:
                continue
            home = declared_in.get(owner) or current
            made[(owner, name)] = MethodInstance(owner, generic.name, name, decl, home)
            if owner in own:
                own[owner].methods.append(decl)
            else:
                _point_self_calls_home(decl, owner, home)
                host(owner).methods.append(decl)
            work.append((owner, decl, set()))
    return list(made.values())


def _lift_to_host(
    tdecl,
    generic,
    class_args,
    targs,
    member: str,
    instance: str,
    *,
    declared_in: dict,
    hierarchy=None,
    symbols=None,
):
    """Does:    turns `generic`, a method of the template class `tdecl`, into a host
             function instance: the class's parameters bound to `class_args`, the method's
             to `targs`, the receiver an explicit first parameter.
    When:    instantiate_methods._request_class_member, on a member's first use.
    Expects: tdecl: the template ClassDecl. generic: its generic MethodDecl. class_args: the
             receiver instance's type arguments. targs: the call's type arguments. member:
             the instance member name. instance: the class instance's mangled name.
             declared_in, hierarchy, symbols: as for instantiate_method.
    Returns: the instance MethodDecl, named `member`, with `member_of` naming the class
             instance (so the body's visibility is the class's) and `member_elem` a copy of
             the class's first argument (the element the body's array cells use, since the
             enclosing class of a host function is the host, which has no `T`), or None.
    Mutates: nothing passed in; it works on a deep copy of `generic`.
    Fails:   never quietly.
    Errors:  none of its own; instantiate_method's propagate.

    The receiver parameter is `receiver`, a MUTABLE REFERENCE for a MODIFY method and a
    REFERENCE otherwise, typed as the class instance; every SELF in the body is re-pointed
    at it (_repoint_self), and the copy's MODIFY flag is cleared.
    """
    class_tps = [
        p if isinstance(p, str) else getattr(p, "name", str(p))
        for p in (getattr(tdecl, "type_params", ()) or ())
    ]
    g = _deepcopy(generic)
    g.type_params = class_tps + list(generic.type_params or [])
    recv_t = ast.TypeRef(name=tdecl.name, params=[ast.TypeRef(name=p) for p in class_tps])
    mutable = bool(getattr(generic, "is_modify", False))
    recv_t.is_mutable_reference = mutable
    recv_t.is_reference = not mutable
    g.params = [
        ast.Param(
            name="receiver", type=recv_t, is_reference=not mutable, is_mutable_reference=mutable
        )
    ] + list(g.params or [])
    _repoint_self(g)
    g.is_modify = False
    _name, decl = instantiate_method(
        g,
        list(class_args) + list(targs),
        declared_in=declared_in,
        hierarchy=hierarchy,
        symbols=symbols,
    )
    decl.name = member
    decl.member_of = instance
    # The class's element, for the body's array cells (`_ev_setArrAt(receiver.store,
    # …)`): the enclosing class of a host function is the host, which has no `T`.
    decl.member_elem = _deepcopy(class_args[0]) if class_args else None
    return decl


def _repoint_self(decl) -> None:
    """Does:    makes every SELF in `decl`'s body read the explicit `receiver` instead.
    When:    _lift_to_host, before the lifted copy is instantiated.
    Expects: decl: a MethodDecl copy whose first parameter is `receiver`.
    Returns: nothing.
    Mutates: decl's body: a field `.f` (FieldAccess on SelfRef) gets a `receiver` VarRef;
             a sibling call `m()` (obj None or SelfRef) gets it and used_arrow True; a field
             write `.f.g = v` (SelfAssignStmt) becomes the AssignStmt `receiver.f.g = v`.
    Fails:   never.
    Errors:  never.
    """

    def stmts(body):
        """Does:    replaces each SelfAssignStmt in a statement tree with the matching
                 AssignStmt on `receiver`.
        When:    _repoint_self, on the method body; itself, for nested lists and nodes.
        Expects: body: a statement list, a dataclass node, or anything else (ignored).
        Returns: nothing.
        Mutates: the lists it walks, in place.
        Fails:   never.
        Errors:  never.
        """
        if isinstance(body, list):
            for k, st in enumerate(body):
                if isinstance(st, ast.SelfAssignStmt):
                    body[k] = ast.AssignStmt(
                        name="receiver",
                        expr=st.expr,
                        op=st.op,
                        chain=[st.field] + list(st.chain or []),
                        line=st.line,
                        is_move=st.is_move,
                    )
                else:
                    stmts(st)
        elif dataclasses.is_dataclass(body) and not isinstance(body, type):
            for f in dataclasses.fields(body):
                v = getattr(body, f.name, None)
                if isinstance(v, list) or (dataclasses.is_dataclass(v) and not isinstance(v, type)):
                    stmts(v)

    stmts(getattr(decl, "body", None))
    nodes: list = []
    _walk(getattr(decl, "body", None), (ast.FieldAccess, ast.MethodCallExpr), nodes)
    for n in nodes:
        if isinstance(n, ast.FieldAccess) and isinstance(n.obj, ast.SelfRef):
            n.obj = ast.VarRef(name="receiver", line=getattr(n, "line", 0))
        elif isinstance(n, ast.MethodCallExpr) and (
            n.obj is None or isinstance(n.obj, ast.SelfRef)
        ):
            n.obj = ast.VarRef(name="receiver", line=getattr(n, "line", 0))
            n.used_arrow = True


def host_name(home: str, owner: str) -> str:
    """Does:    names the namespace a consumer declares to hold a dependency's
             generic-method instances: `mda::Mda` -> `_EV_NS3mda3Mda`.
    When:    instantiate_methods.host, naming each host it makes.
    Expects: home: the owner's module. owner: the owner's declared name.
    Returns: `_EV_NS`, then each of home and owner prefixed by its length.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The name is compiler-made (E1020 keeps `_` off every authored name), so it can collide
    with nothing a developer wrote.
    """
    return f"_EV_NS{len(home)}{home}{len(owner)}{owner}"


def _replace_receiver(obj, name: str):
    """Does:    builds a VarRef naming `name` that keeps the old receiver's source span.
    When:    instantiate_methods, pointing a dependency call at its host;
             _point_self_calls_home, naming the home namespace.
    Expects: obj: the receiver being replaced. name: the receiver name to write.
    Returns: the new VarRef, carrying obj's source_file, line, col, end_line and end_col
             where obj has them.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ref = ast.VarRef(name)
    for f in ("source_file", "line", "col", "end_line", "end_col"):
        if hasattr(obj, f):
            setattr(ref, f, getattr(obj, f))
    return ref


def _point_self_calls_home(decl, owner: str, home: str | None) -> None:
    """Does:    points a hosted instance's `.helper(...)` calls at the home namespace,
             which the host does not hold.
    When:    instantiate_methods, placing a dependency owner's instance in its host.
    Expects: decl: the instance MethodDecl. owner: the owner's declared name. home: its
             module, or None.
    Returns: nothing.
    Mutates: each SELF-receiver call in decl: its obj becomes a VarRef naming `home::owner`
             (or `owner` alone when home is None).
    Fails:   never; a call to another instance (already retargeted, `_EV_IN...`) stays on the
             host, where it lives.
    Errors:  never.
    """
    calls: list = []
    _walk(decl, ast.MethodCallExpr, calls)
    for c in calls:
        if isinstance(getattr(c, "obj", None), ast.SelfRef) and not c.method.startswith("_EV_IN"):
            c.obj = _replace_receiver(c.obj, f"{home}::{owner}" if home else owner)
