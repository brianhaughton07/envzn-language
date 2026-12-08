# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/dispatch.py — DispatchMixin — lens dispatch, no `virtual`.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A parent class or an interface is a LENS on the object, never a vtable. A call
# through a lens is a `switch` on the object's tag in a DISPATCHER that every module
# DECLARES and only the EXECUTABLE DEFINES, over its closed world (Option A).
#
#   * An interface is an empty, non-polymorphic struct whose methods forward to the
#     interface method's dispatcher. A class keeps it as an empty base (zero bytes,
#     offset 0), so every lens is the object's own address.
#   * A class method that is dispatched today — an override, an interface method's
#     implementation, a base some descendant overrides, an ABSTRACT method — has its
#     body emitted as `_ev_<m>`, and `m` becomes a non-virtual ENTRY that calls the
#     class method's dispatcher (or, in a FINAL class, the body directly).
#   * A dispatcher's signature is published as a type alias (`<D>_t`) beside its
#     declaration, and the executable defines it FROM that alias, so the definition
#     can never drift from the declaration a library compiled against.
#   * The `default` arm is `ev_panic_dispatch_miss` (Q22): it never falls back.
#
# Dispatcher names are a pure function of the owner's type symbol and the method's
# symbol (X19 withdrawn: names come from the Envzn mangling), so every module
# computes the same name alone.
# ────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from compiler.common.instance_names import _parse_symbol, instance_identifier
from compiler.common.method_symbol import type_symbol

# A dispatcher's NAME moved to `common/dispatch_names` (LLVM_EMIT_WORKLIST B11): the
# LLVM backend names the same dispatchers and must not import this backend. Re-exported, so every
# `dispatch.<name>` caller is unchanged.
from compiler.common.dispatch_names import (  # noqa: F401
    _fnv64,
    dispatcher_name,
    looks_like_identifier,
    method_sym,
    owner_symbol,
    unrename,
)


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


def cxx_namespace(osym: str) -> str:
    """Does:    names the C++ namespace a type is emitted in: its module, or for a template
             instance its template's home (`ENVZN::_EV_IM5ENVZN5ArrayAM…`).
    When:    DispatchMixin.emit_dispatch_definitions, qualifying a dispatcher's alias and a
             case's body function, and shell's IrEmitter._emit_main.
    Expects: osym: a type symbol (`ENVZN:Array[ENVZN:String]`).
    Returns: the module part of the parsed symbol.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; _parse_symbol's error on a malformed symbol propagates.
    """
    return _parse_symbol(osym)[0]


def cxx_qualified(osym: str, singleton: bool = False) -> str:
    """Does:    spells a type's fully qualified C++ name from its symbol.
    When:    DispatchMixin.emit_dispatch_definitions (each case's cast and declarer, and
             each drop case), and decl_class's DeclClassMixin._lens_set_line.
    Expects: osym: a type symbol. singleton: True when the type is a SINGLETON CLASS,
             emitted under its `_`-prefixed name.
    Returns: `::<module>::<instance identifier>` for a template instance, else
             `::<module>::<name>` (`::<module>::_<name>` for a singleton).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; _parse_symbol's error on a malformed symbol propagates.
    """
    module, name, args, _ = _parse_symbol(osym)
    if args:
        return f"::{module}::{instance_identifier(osym)}"
    return f"::{module}::{'_' + name if singleton else name}"


# `is_object_class` / `is_dispatched` live in evir/lens.py, shared with the plan
# (verify/dispatch_plan.py) so the two never disagree.
from compiler.evir.lens import is_dispatched, is_object_class, is_tagged_class  # noqa: E402


def body_name(name_cpp: str) -> str:
    """Does:    names the C++ member that holds a dispatched method's body, `_ev_<m>`, since
             `m` itself becomes the non-virtual entry.
    When:    decl_method's DeclMethodMixin.emit_method, call_core's
             _emit_call_raw_nonforeign, and in this file _dispatch_call and
             emit_dispatch_definitions.
    Expects: name_cpp: the method's C++ name.
    Returns: `_ev_` + the name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return f"_ev_{name_cpp}"


def slot_key(m) -> str:
    """Does:    spells a method's slot as text: its name and its parameters' type symbols.
             An override fills its parent's slot, so a slot names the same function
             whichever class's body fills it (`evir/flatten._key`).
    When:    function_name and super_helper_name, hashing the slot into a name, and
             call_core's _emit_call_raw_nonforeign, matching a call to a flattened slot.
    Expects: m: an IrMethod (or signature) with `name` and `params`.
    Returns: `name(sym,sym,…)` with every embedded instance identifier decoded back
             to its symbol, and "?" for a parameter with no type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A renamed instance view spells its types as instance identifiers; they are decoded so
    the declaring module and a dispatcher's executable name one function.
    """
    params = ",".join(type_symbol(p.type) if p.type is not None else "?" for p in m.params)
    # A renamed instance view spells its types as instance identifiers; decode them,
    # so the declaring module and a dispatcher's executable name one function.
    # (A renamed type's symbol is `<module>:_EV_I…`; the identifier names its own home.)
    return unrename(re.sub(r"\b\w+:(?=_EV_I)", "", f"{m.name}({params})"))


def function_name(osym: str, m, form: "str | None" = None) -> str:
    """Does:    names a class method as the free function it lowers to,
             `_EV_F<owner>_<member>[_<form>]_<hash>`:
             `self` is its first parameter.
    When:    decl_method's emit_method (defining it), call_free (_slot_callee,
             _call_by_name, _iface_call_on), call_core's _emit_call_raw_nonforeign,
             decl_interface_enum's emit_interface, and emit_dispatch_definitions.
    Expects: osym: the owner's type symbol. m: the method. form: a mirror-accessor
             form (`c` / `m`), or None.
    Returns: the name, built like dispatcher_name from the owner's encoded symbol and the
             FNV-1a 64 hash of its slot_key plus the form, so every module computes the
             same name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ident = instance_identifier(osym)[len("_EV_I") :]
    tag = f"_{form}" if form else ""
    return f"_EV_F{ident}_{m.name}{tag}_{_fnv64(slot_key(m) + '#' + (form or '')):016x}"


def super_helper_name(osym: str, owner_sym: str, m) -> str:
    """Does:    names `owner`'s body of `m` as kept in `class`, because an override there
             SUPER-calls it: `_EV_F<class>_S<owner>_<member>_<hash>`.
    When:    decl_class's DeclClassMixin.emit_class (defining the helper) and call_core's
             _emit_call_raw_nonforeign (calling it).
    Expects: osym: the class's type symbol. owner_sym: the ancestor's symbol. m: the
             method.
    Returns: the name, hashed from the method's slot_key.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ident = instance_identifier(osym)[len("_EV_I") :]
    oident = instance_identifier(owner_sym)[len("_EV_I") :]
    return f"_EV_F{ident}_S{oident}_{m.name}_{_fnv64(slot_key(m) + '#'):016x}"


class DispatchMixin(_MixinBase):
    # Dispatcher declarations owed by the class / interface being emitted:
    # (name, ret, self_type, param_types). Prepended to its definition.
    _pending_dispatch_decls: list

    def _param_type(self, p) -> str:
        """Does:    renders a parameter's C++ type alone: `_param(p)` without the name.
        When:    decl_method's emit_method and decl_interface_enum's emit_interface, building
                 an owed dispatcher declaration; call_core's _emit_args, testing for a
                 pointer parameter.
        Expects: p: an IrParam.
        Returns: the declaration text with the trailing name and whitespace removed.
        Mutates: nothing.
        Fails:   never.
        Errors:  AssertionError when the declaration does not end with the parameter's name:
                 a compiler bug, never a user error.
        """
        decl = self._param(p)
        name = p.name
        assert decl.endswith(name), (decl, name)
        return decl[: -len(name)].rstrip()

    def _dispatch_entry(
        self,
        *,
        ret: str,
        name_cpp: str,
        params: str,
        const_kw: str,
        args: list,
        dname: "str | None",
        tmpl_kw: str = "",
    ) -> str:
        """Does:    emits a dispatched method `m` as an inline ENTRY whose body calls the
                 dispatcher with `this`, or (dname None, a FINAL class) the body directly.
        When:    decl_method's emit_method, for a dispatched method defined in the class.
        Expects: ret: the C++ return type. name_cpp: the method's C++ name. params: the
                 parameter list text. const_kw: " const" or "". args: the parameter names.
                 dname: the dispatcher's name, or None. tmpl_kw: a template prefix, or "".
        Returns: the one-line definition, `ret name(params) const { return <call>; }`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        call = self._dispatch_call(name_cpp=name_cpp, args=args, dname=dname)
        return f"{tmpl_kw}    {ret} {name_cpp}({params}){const_kw} {{ return {call}; }}"

    def _dispatch_call(self, *, name_cpp: str, args: list, dname: "str | None") -> str:
        """Does:    spells an entry's call: the dispatcher with `this` first, or (dname None)
                 the `_ev_<m>` body on this object, each argument perfect-forwarded.
        When:    _dispatch_entry and _dispatch_entry_def.
        Expects: name_cpp: the method's C++ name. args: the parameter names. dname: the
                 dispatcher's name, or None for a FINAL class.
        Returns: the call expression text.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        fwd = [f"std::forward<decltype({a})>({a})" for a in args]
        if dname is None:
            return self._this_call(body_name(name_cpp), ", ".join(fwd))
        return f"{dname}({', '.join([self._this(), *fwd])})"

    def _dispatch_entry_def(
        self,
        *,
        qual: str,
        ret: str,
        name_cpp: str,
        params: str,
        const_kw: str,
        args: list,
        dname: "str | None",
    ) -> str:
        """Does:    emits a dispatched method's entry defined OUT OF LINE, as `Qual::m`.
        When:    decl_method's emit_method, for an out-of-line dispatched method.
        Expects: qual: the class's qualified C++ name. The rest as for _dispatch_entry.
        Returns: the definition text, prefixed by _definition_kw (`inline` or weak).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        A by-value parameter or return of a type defined later must be complete at a
        definition, so entries and forwarders go where every method body already goes,
        after every class is complete.
        """
        call = self._dispatch_call(name_cpp=name_cpp, args=args, dname=dname)
        return (
            f"{self._definition_kw()}{ret} {qual}::{name_cpp}({params}){const_kw} {{\n"
            f"        return {call};\n    }}"
        )

    def _owe_dispatch_decl(self, dname: str, ret: str, const_kw: str, param_types: list) -> None:
        """Does:    records a dispatcher declaration the class or interface being emitted owes.
        When:    decl_method's emit_method and decl_interface_enum's emit_interface, for each
                 method with a dispatcher.
        Expects: dname: the dispatcher's name. ret: its C++ return type. const_kw: " const"
                 for a const method, else "". param_types: the parameters' C++ types.
        Returns: nothing.
        Mutates: appends (dname, ret, self type, param types) to
                 self._pending_dispatch_decls; the self type is `const void*` for a const
                 method, else `void*`.
        Fails:   never.
        Errors:  never.
        """
        self_t = "const void*" if const_kw.strip() == "const" else "void*"
        self._pending_dispatch_decls.append((dname, ret, self_t, tuple(param_types)))

    def _dispatch_decl_block(self, self_decl: "str | None" = None) -> list:
        """Does:    renders the owed dispatcher declarations: a forward declaration of the class
                 itself (`self_decl`), which an alias may name before its definition opens,
                 then one `using <D>_t` alias and one `extern "C"` declaration per
                 dispatcher, inside a pragma that silences -Wreturn-type-c-linkage.
        When:    decl_class's emit_class and decl_interface_enum's emit_interface, ahead of
                 the type's definition.
        Expects: self_decl: the forward-declaration line, or None.
        Returns: the lines; a dispatcher owed twice is declared once; an empty list when
                 nothing is owed.
        Mutates: empties self._pending_dispatch_decls (when it held anything).
        Fails:   never.
        Errors:  never.
        """
        if not self._pending_dispatch_decls:
            return []
        out = [self_decl] if self_decl else []
        out += [
            "#pragma clang diagnostic push",
            '#pragma clang diagnostic ignored "-Wreturn-type-c-linkage"',
        ]
        seen: set = set()
        for dname, ret, self_t, ptypes in self._pending_dispatch_decls:
            if dname in seen:
                continue
            seen.add(dname)
            out.append(f"using {dname}_t = {ret}({', '.join([self_t, *ptypes])});")
            out.append(f'extern "C" {dname}_t {dname};')
        out.append("#pragma clang diagnostic pop")
        self._pending_dispatch_decls = []
        return out

    # ── the executable's definitions (Option A) ──────────────────────────────

    def emit_dispatch_definitions(self, plan) -> list:
        """Does:    renders the executable's DispatchPlan (verify/dispatch_plan.py): every
                 dispatcher of its world, each a `switch` on the object's tag, and
                 `_ev_dispatch_drop`. The plan decided each case; this only spells it.
        When:    shell's IrEmitter.emit_cpp, for the executable only.
        Expects: plan: the DispatchPlan, with its classes, interfaces, dispatchers and drop
                 cases.
        Returns: the C++ lines. A mirror accessor gets two dispatchers (forms `c` and `m`);
                 a case calls the concrete class's body function, or for a generic declarer
                 the declarer's member; a covariant or class-shaped return goes through
                 `_ev_lens_return`; every `default` arm is `ev_panic_dispatch_miss`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; a KeyError for an owner or class missing from the plan
                 propagates.
        """
        classes = plan.classes
        owners = {**plan.interfaces, **classes}
        out = [
            "",
            "// ── lens dispatchers: the executable's closed world ──",
            "#pragma clang diagnostic push",
            '#pragma clang diagnostic ignored "-Wreturn-type-c-linkage"',
        ]
        for d in plan.dispatchers:
            m = d.method
            node = owners[d.owner]
            display = f"{getattr(node, 'display_fullname', None) or d.owner}.{m.name}"
            for form in ("c", "m") if getattr(m, "is_mirror_accessor", False) else (None,):
                dname = dispatcher_name(d.owner, m.name, method_sym(m, node), form)
                alias = f"::{cxx_namespace(d.owner)}::{dname}_t"
                fn = f"::ENVZN::_ev_fn<{alias}>"
                n = len(m.params)
                params = ", ".join(
                    [
                        f"typename {fn}::template arg<0> self",
                        *(f"typename {fn}::template arg<{k + 1}> a{k}" for k in range(n)),
                    ]
                )
                fwd = ", ".join(f"static_cast<decltype(a{k})&&>(a{k})" for k in range(n))
                cq = "const " if (form == "c" or (form is None and not m.is_modify)) else ""
                out.append(f'extern "C" typename {fn}::ret {dname}({params}) {{')
                out.append("    switch (::ev_tag_of(self)->name_hash) {")
                for k in d.cases:
                    c, dc = classes[k.cls], classes[k.declarer]
                    obj = f"static_cast<{cq}{cxx_qualified(k.cls, c.is_singleton)}*>(self)"
                    if not dc.type_params:
                        # The case calls the body's free function on the object.
                        # The concrete class's own copy of the slot.
                        body_fn = (
                            f"::{cxx_namespace(owner_symbol(c))}::"
                            f"{function_name(owner_symbol(c), k.method)}"
                        )
                        call = f"{body_fn}({obj}{', ' + fwd if fwd else ''})"
                    else:
                        callee = (
                            body_name(_cpp_name(k.method))
                            if is_dispatched(k.method, dc)
                            else _cpp_name(k.method)
                        )
                        call = (
                            f"{obj}->"
                            f"{cxx_qualified(k.declarer, dc.is_singleton)[2:]}::{callee}({fwd})"
                        )
                    from compiler.evir import shape_queries as _sq

                    if k.method.return_type != m.return_type or _sq.is_class_shaped(m.return_type):
                        # a covariant body (a `clone()`) returns a narrower lens
                        call = f"::ENVZN::_ev_lens_return<typename {fn}::ret>({call})"
                    out.append(f"        case 0x{c.type_hash:016x}ULL: return {call};")
                out.append(f'        default: ::ev_panic_dispatch_miss(self, "{display}");')
                out.append("    }")
                out.append("}")
        out.append("#pragma clang diagnostic pop")
        # Drop through the tag: every concrete object class in the world.
        out.append('extern "C" void _ev_dispatch_drop(void* self) {')
        out.append("    switch (::ev_tag_of(self)->name_hash) {")
        for csym in plan.drop_cases:
            c = classes[csym]
            out.append(
                f"        case 0x{c.type_hash:016x}ULL: ::ENVZN::_ev_drop_exact(static_cast<"
                f"{cxx_qualified(csym, c.is_singleton)}*>(self)); return;"
            )
        out.append('        default: ::ev_panic_dispatch_miss(self, "drop");')
        out.append("    }")
        out.append("}")
        return out


def _cpp_name(m) -> str:
    """Does:    spells a method's C++ name.
    When:    DispatchMixin.emit_dispatch_definitions, for a generic declarer's case.
    Expects: m: an IrMethod.
    Returns: names.cpp_method_name of its name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.cxx_emit import names as nm

    return nm.cpp_method_name(m.name)


__all__ = [
    "DispatchMixin",
    "dispatcher_name",
    "is_dispatched",
    "is_object_class",
    "is_tagged_class",
    "body_name",
    "owner_symbol",
    "method_sym",
    "cxx_namespace",
    "cxx_qualified",
]
