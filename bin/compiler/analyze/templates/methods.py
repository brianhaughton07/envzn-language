# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/methods.py — generic-METHOD instances (#76 §11,
# plan Phase 9).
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

# The serde facade (`Json::Codec.parse[T]`) is concretized by codec synthesis,
# which repoints each call at the synthesized `T__Codec` before emit and finds the
# calls BY NAME. Instantiating them here would hide them from it. The serde
# redesign owns this facade; until then its calls stay as written.
_CODEC_SYNTHESIZED = frozenset({"parse", "parseStrict"})


@dataclasses.dataclass
class MethodInstance:
    owner: str  # the owner's declared name (`Picker`, `Mda`)
    method: str  # the generic method (`echo`)
    name: str  # the instance member (`_EV_IN4echoA5int32E`)
    decl: object  # the substituted MethodDecl
    home: str | None  # the owner's module


def _walk(node, want, out: list, depth: int = 0, seen: set | None = None) -> None:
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
    if t is None:
        return False
    if getattr(t, "name", None) in tparams:
        return True
    return any(_names_type_param(p, tparams) for p in (getattr(t, "params", None) or ()))


def _owner_of(call, enclosing: str, expr_types: dict, owners: dict) -> str | None:
    """The declared name of the class or namespace the call's method belongs to:
    the enclosing class for `.echo[T](…)`, else the receiver's type — from
    `expr_types` when run 1 typed it, else the receiver as written (a namespace
    named directly, as an instance body's calls are: copies carry no types)."""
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
    """(template name, its declaration, the class's type arguments) when the call's
    receiver is an instance of a template class that declares the generic method;
    else None. A 1-D array behind the switch gate IS `NativeArray[elem]` (§19.2)."""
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
    """(the backing generic's name, [T]) for `opaque[T]->wrap(x)` / `->unwrap(d)`,
    or None for any other call. One `wrap[T]` / `unwrap[T]` serves every shape of
    T — its `MATCH T` arms (`WHEN IS ARRAY:`, `WHEN IS FOREIGN_TYPE:`, …) are decided
    per instance. A T the qualifier refuses — a fixed-size array among them — makes
    no instance, and the call is put back as written (E2114 / E2171 in run 2)."""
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
    for m in getattr(owner_decl, "methods", None) or ():
        tps = getattr(m, "type_params", None) or ()
        if m.name == method and len(tps) == arity:
            return m
    return None


def _substitute_creates(decl, binding: dict) -> None:
    """`CREATE T()` names its class as a STRING, which TypeRef substitution does not
    reach: point it at the bound type (genericCreateSmoke's `make[T]`)."""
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
    """`(instance name, substituted MethodDecl)` for one generic method and its
    ground type arguments."""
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
    # supplied (cross_module_diagnostics._validate_as_home, #468).
    decl.instance_args = rendered
    decl.type_params = []
    decl.qualifier = None
    return name, decl


def instantiate_methods(
    program, *, dep_owners: dict | None = None, class_templates: dict | None = None
) -> list[MethodInstance]:
    """Every generic-method instance `program` needs, each placed in its owner and
    every call retargeted to it. `dep_owners` maps a dependency's published
    owner (a namespace with generic methods) to its declaration; an instance of one
    is returned with `home` set and NOT placed — the caller hosts it (§7)."""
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
        """The host for `owner`'s instances, made on first use: the published
        namespace without its members, carrying the HOME's identity (D-a:
        `template_id = home:Owner`) so its code is read as the home's. A TEMPLATE
        class's host is a namespace of its lifted members (`decl`, `home` given)."""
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
        """The type hierarchy, built once on first need: without it a
        `WHEN T IMPLEMENTS I` in a generic METHOD could not be decided, kept both
        arms, and left `T` in the instance (E1096). `WHEN T IS <primitive>`
        needs no hierarchy, which is why MATCH T over primitives worked."""
        if not _h:
            from compiler.analyze.type_hierarchy import build_type_hierarchy

            _h.append(
                None if symbols is None else (symbols.hierarchy or build_type_hierarchy(symbols))
            )
        return _h[0]

    def bodies(c):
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
        """(owner, generic, instance name, instance decl) for a call to a dependency's
        or this module's generic method over concrete arguments; _DEFERRED when an
        argument names an enclosing type parameter (each instance of the enclosing
        generic makes its own); otherwise None."""
        targs = list(getattr(call, "type_args", None) or ())
        if not targs:
            return None
        if any(_names_type_param(a, tparams) for a in targs):
            return _DEFERRED
        owner = _owner_of(call, enclosing, expr_types, owners)
        if owner is None or getattr(owners.get(owner), "type_params", None):
            _request_class_member(call, targs)
            return None
        # DEAD-CANDIDATE 2026-10-21 explicit AUTO codecs: `Json::Codec.parse[T]` is an
        # ordinary generic method now (design §4.5); remove after a clean full run.
        # if call.method in _CODEC_SYNTHESIZED and owner == "Codec":
        #     return None
        generic = _generic(owners[owner], call.method, len(targs))
        if generic is None:
            return None
        if not _qualifier_admits(
            generic, targs, symbols, home=declared_in.get(owner) if owner not in own else None
        ):
            # §6.0.8 #3, as for a class: no instance over an argument the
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
        """A generic method of a TEMPLATE class, called on one of its instances
        (`wide->convertFrom[int32](a, n)` on `NativeArray[int64]`). The instance may
        be another module's (the kernel's), and one C++ class cannot carry
        different members in different modules, so the member instance lives in a
        host THIS module declares, as a function taking the receiver first (Brian,
        2026-11-03): `Host.member(wide, a, n)`. The call is retargeted to it."""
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
                # PRIMITIVE, chosen by T's shape (Formatter/opaque plan Phase 5).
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
    """`generic` (a method of the template class `tdecl`) as a host function: the
    class's parameters bound to `class_args` and the method's to `targs`, the
    receiver an explicit first parameter `receiver` (MUTABLE REFERENCE for a MODIFY
    method) typed as the class instance, and every SELF in the body re-pointed at
    it. `member_of` names the instance, so the body's visibility is the class's."""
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
    """Every SELF in `decl`'s body reads the explicit `receiver` instead: a field
    `.f` (FieldAccess on SelfRef), a sibling call `m()` (obj None or SelfRef), and a
    field write `.f.g = v` (SelfAssignStmt → `receiver.f.g = v`)."""

    def stmts(body):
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
    """The namespace a consumer declares to hold a dependency's generic-method
    instances: `mda::Mda` → `_EV_NS3mda3Mda`. Compiler-named (E1020 keeps `_` off
    every authored name), so it can collide with nothing a developer wrote."""
    return f"_EV_NS{len(home)}{home}{len(owner)}{owner}"


def _replace_receiver(obj, name: str):
    ref = ast.VarRef(name)
    for f in ("source_file", "line", "col", "end_line", "end_col"):
        if hasattr(obj, f):
            setattr(ref, f, getattr(obj, f))
    return ref


def _point_self_calls_home(decl, owner: str, home: str | None) -> None:
    """In a hosted instance, `.helper(…)` meant the home namespace's `helper`, which
    the host does not hold: name the home namespace explicitly. A call to another
    instance (already retargeted, `_EV_IN…`) stays on the host, where it lives."""
    calls: list = []
    _walk(decl, ast.MethodCallExpr, calls)
    for c in calls:
        if isinstance(getattr(c, "obj", None), ast.SelfRef) and not c.method.startswith("_EV_IN"):
            c.obj = _replace_receiver(c.obj, f"{home}::{owner}" if home else owner)
