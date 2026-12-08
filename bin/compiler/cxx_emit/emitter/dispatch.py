# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/dispatch.py — DispatchMixin — lens dispatch, no `virtual`.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# LENS_LOWERING_DESIGN.md Phase 2 (§2.5, §6.2, Q22; the C++ shape ruled 2026-11-09):
# a parent class or an interface is a LENS on the object, never a vtable. A call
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
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from compiler.common.instance_names import _parse_symbol, instance_identifier
from compiler.common.method_symbol import type_symbol

# A dispatcher's NAME moved to `common/dispatch_names` (2026-11-12, LLVM_EMIT_WORKLIST B11): the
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


# DEAD-CANDIDATE 2026-11-12 — moved verbatim to common/dispatch_names.py (B11) and
# re-exported above. Remove after a clean full run:
# def _fnv64(text: str) -> int:
#     h = _FNV64_OFFSET
#     for b in text.encode("utf-8"):
#         h = ((h ^ b) * _FNV64_PRIME) & 0xFFFFFFFFFFFFFFFF
#     return h
#
#
# _IDENT_AT = re.compile(r"(?:[A-Za-z_][A-Za-z0-9_]*::)?(_EV_I[A-Za-z0-9_]*)")
#
#
# def unrename(text: str) -> str:
#     """`text` with every embedded §9.1 instance identifier (and the `Home::` a
#     renamed unit may qualify it with) decoded back to its §9 symbol. The renamed
#     view (`cxx_emit/instances.py`) rewrites every string it carries, symbols
#     included; a dispatcher's NAME must come out the same in every module, renamed
#     view or not, so names are always built from the symbols as written."""
#     out, i = [], 0
#     for m in _IDENT_AT.finditer(text):
#         run = m.group(1)
#         best = None
#         for k in range(len(run), 5, -1):          # the LONGEST prefix that decodes
#             try:
#                 best = (symbol_of_identifier(run[:k]), k)
#                 break
#             except (ValueError, IndexError):
#                 continue
#         if best is None:
#             continue
#         out.append(text[i:m.start()])
#         out.append(best[0])
#         i = m.start(1) + best[1]
#     out.append(text[i:])
#     return "".join(out)
#
#
# def owner_symbol(node) -> str:
#     """The §9 type symbol of a class or interface (`ENVZN:Array[ENVZN:String]`),
#     decoded from the renamed view's identifier when it carries one."""
#     sym = getattr(node, "symbol", None)
#     if sym:
#         return unrename(sym)
#     name = node.id.name
#     if looks_like_identifier(name):
#         return symbol_of_identifier(name)
#     return type_owner_symbol(node.id)
#
#
# def looks_like_identifier(name: str) -> bool:
#     return name.startswith("_EV_I")
#
#
# def method_sym(m, node) -> str:
#     """The method's symbol (constitution II.D(c)), as stamped, else computed alike."""
#     if getattr(m, "symbol", None):
#         return unrename(m.symbol)
#     returns = [m.return_type] + [p.type for p in (m.extra_returns or ())]
#     return method_symbol(node.id, m.name, [p.type for p in m.params], returns)
#
#
# def dispatcher_name(osym: str, member: str, msym: str, form: "str | None" = None) -> str:
#     """`_EV_D<owner>_<member>[_<form>]_<hash>` — the owner's §9.1 encoding, the
#     member, a mirror form (`c`/`m`), and FNV-1a 64 of the method symbol, which
#     separates overloads."""
#     ident = instance_identifier(osym)[len("_EV_I"):]
#     tag = f"_{form}" if form else ""
#     return f"_EV_D{ident}_{member}{tag}_{_fnv64(msym + '#' + (form or '')):016x}"


def cxx_namespace(osym: str) -> str:
    """The namespace a type is emitted in: its module, or for an instance its
    template's home (`ENVZN::_EV_IM5ENVZN5ArrayAM…`)."""
    return _parse_symbol(osym)[0]


def cxx_qualified(osym: str, singleton: bool = False) -> str:
    """The type's fully qualified C++ name, from its symbol."""
    module, name, args, _ = _parse_symbol(osym)
    if args:
        return f"::{module}::{instance_identifier(osym)}"
    return f"::{module}::{'_' + name if singleton else name}"


# `is_object_class` / `is_dispatched` live in evir/lens.py, shared with the plan
# (verify/dispatch_plan.py) so the two never disagree.
from compiler.evir.lens import is_dispatched, is_object_class, is_tagged_class  # noqa: E402


def body_name(name_cpp: str) -> str:
    return f"_ev_{name_cpp}"


def slot_key(m) -> str:
    """A method's slot as text: its name and its parameters' type symbols. An
    override fills its parent's slot, so a slot names the same function whichever
    class's body fills it (`evir/flatten._key`)."""
    params = ",".join(type_symbol(p.type) if p.type is not None else "?" for p in m.params)
    # A renamed instance view spells its types as §9.1 identifiers; decode them,
    # so the declaring module and a dispatcher's executable name one function.
    # (A renamed type's symbol is `<module>:_EV_I…`; the identifier names its own home.)
    return unrename(re.sub(r"\b\w+:(?=_EV_I)", "", f"{m.name}({params})"))


def function_name(osym: str, m, form: "str | None" = None) -> str:
    """`_EV_F<owner>_<member>[_<form>]_<hash>` — a class method as the free
    function it lowers to (LENS_LOWERING_DESIGN §2.7, Phase 3): `self` is its first
    parameter. Named like a dispatcher (`dispatcher_name`), from the owner's §9.1
    encoding and FNV-1a 64 of its slot, so every module computes the same name."""
    ident = instance_identifier(osym)[len("_EV_I") :]
    tag = f"_{form}" if form else ""
    return f"_EV_F{ident}_{m.name}{tag}_{_fnv64(slot_key(m) + '#' + (form or '')):016x}"


def super_helper_name(osym: str, owner_sym: str, m) -> str:
    """`_EV_F<class>_S<owner>_<member>_<hash>` — `owner`'s body of `m`, kept in
    `class` because an override there SUPER-calls it (§2.4)."""
    ident = instance_identifier(osym)[len("_EV_I") :]
    oident = instance_identifier(owner_sym)[len("_EV_I") :]
    return f"_EV_F{ident}_S{oident}_{m.name}_{_fnv64(slot_key(m) + '#'):016x}"


class DispatchMixin(_MixinBase):
    # Dispatcher declarations owed by the class / interface being emitted:
    # (name, ret, self_type, param_types). Prepended to its definition.
    _pending_dispatch_decls: list

    def _param_type(self, p) -> str:
        """`_param(p)` without the name — the parameter's C++ type alone."""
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
        """`m` as an ENTRY: call the dispatcher with `this`, or (dname None, a FINAL
        class) the body directly."""
        call = self._dispatch_call(name_cpp=name_cpp, args=args, dname=dname)
        return f"{tmpl_kw}    {ret} {name_cpp}({params}){const_kw} {{ return {call}; }}"

    def _dispatch_call(self, *, name_cpp: str, args: list, dname: "str | None") -> str:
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
        """The entry, defined OUT OF LINE: a by-value parameter or return of a type
        defined later must be complete at a definition, so entries and forwarders go
        where every method body already goes, after every class is complete."""
        call = self._dispatch_call(name_cpp=name_cpp, args=args, dname=dname)
        return (
            f"{self._definition_kw()}{ret} {qual}::{name_cpp}({params}){const_kw} {{\n"
            f"        return {call};\n    }}"
        )

    def _owe_dispatch_decl(self, dname: str, ret: str, const_kw: str, param_types: list) -> None:
        self_t = "const void*" if const_kw.strip() == "const" else "void*"
        self._pending_dispatch_decls.append((dname, ret, self_t, tuple(param_types)))

    def _dispatch_decl_block(self, self_decl: "str | None" = None) -> list:
        """The owed declarations: one alias and one `extern "C"` declaration each,
        after a forward declaration of the class itself (`self_decl`), which an
        alias may name before its definition opens."""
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
        """Render the executable's DispatchPlan (verify/dispatch_plan.py): every
        dispatcher of its world, and `_ev_dispatch_drop`. The plan decided each
        case; this only spells it."""
        classes = plan.classes
        owners = {**plan.interfaces, **classes}
        out = [
            "",
            "// ── lens dispatchers: the executable's closed world (LENS_LOWERING_DESIGN.md §6.2) ──",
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
                        # Phase 3: the case calls the body's free function on the object.
                        # 5d: the concrete class's own copy of the slot (§2.4).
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
                        # a covariant body (Bug #308 `clone()`) returns a narrower lens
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
