# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/decl_interface_enum.py — DeclInterfaceEnumMixin — interface / enum / group declaration emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common.resolved_type import TypeKind, RefShape
from compiler.evir import nodes as ir
from compiler.cxx_emit import type_lowering as tl

# (`names as nm`: unused since the forwarding members went — Phase 3, I1)
from compiler.cxx_emit.emitter import dispatch


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class DeclInterfaceEnumMixin(_MixinBase):
    def emit_interface(self, i: ir.IrInterface) -> str:
        """INTERFACE → an EMPTY, non-polymorphic C++ struct (LENS_LOWERING_DESIGN.md
        Phase 2, the C++ shape ruled 2026-11-09). A class keeps it as an empty base,
        so every lens is the object's own address; each method is a forwarding
        member that calls the interface method's DISPATCHER (dispatch.py), which the
        executable defines over the classes that implement it. No vtable, no
        `virtual`: an interface pointer reaches the object's tag at offset 0.

        FLAT (Brian, 2026-11-09): interfaces do not inherit each other in C++. Two
        interfaces sharing an ancestor (`Speaker`, `Mover` EXTENDS `PolyNamed`) would
        put two `PolyNamed` sub-objects in a class implementing both, and two
        sub-objects of one type cannot share an address. So the struct forwards its
        ANCESTORS' methods itself, nearest first, and each class lists every
        interface of its lens closure as a direct base (decl_class._class_bases)."""
        self._cur_class_tparams = tuple(i.type_params)
        name = i.id.name
        prefix = ""
        if i.type_params:
            prefix = "template<" + ", ".join(f"typename {p}" for p in i.type_params) + ">\n"
        # dummy owner for _return_type's class-shaped/covariance logic (no
        # implements → no covariant rewrite, so a class-shaped return is `Iface*`).
        dummy = ir.IrClass(id=i.id, fields=(), init=None, extra_inits=(), methods=(), span=i.span)
        self._pending_dispatch_decls = []
        self._pending_class_defs = []
        lines = [
            f"{prefix}class {name} {{",
            "public:",
            f"    using _ev_lens_self = {name};   // a lens type (EV_handles.hpp `_ev_is_lens_type`)",
            *self.ev_type_descriptor(i, None),
        ]
        # A template DECLARATION is never an object's lens (X13): its instances are
        # interfaces of their own, each with its own dispatchers.
        if not i.type_params:
            ancestors = self._interface_ancestors(i)
            # Every lens this interface IS — itself and each ancestor — for a static
            # `WHEN T IMPLEMENTS I` over an interface T (`ENVZN::_ev_implements_v`).
            lens_names = [name] + [tl.lower_base(e, self.u) for e, _ in ancestors]
            lines.append(
                "    template <class _EvI> static constexpr bool _ev_has_lens = "
                + " || ".join(f"std::is_same_v<_EvI, {n}>" for n in lens_names)
                + ";"
            )
            cloneable = self.u.is_cloneable(i.id)
            own_clone = any(m.name == "clone" for m in i.methods)
            seen: set = set()
            fn_protos: list = []
            for owner, methods in [(i, i.methods)] + [(a, a.methods) for _, a in ancestors]:
                osym = dispatch.owner_symbol(owner)
                for m in methods:
                    ptypes = [self._param_type(p) for p in m.params]
                    key = (m.name, tuple(ptypes))
                    if key in seen:
                        continue  # nearer declaration wins (a narrowed clone())
                    seen.add(key)
                    params = ", ".join(self._param(p) for p in m.params)
                    args = [p.name for p in m.params]
                    # (`name_cpp`: the forwarding member is gone — Phase 3, I1)
                    for form, ret, const_kw in self._interface_forms(m, dummy):
                        dname = dispatch.dispatcher_name(
                            osym, m.name, dispatch.method_sym(m, owner), form
                        )
                        self._owe_dispatch_decl(dname, ret, const_kw, ptypes)
                        # Phase 3: an interface has no members to call. A call through
                        # it is its dispatcher (call_free); a mirror's two forms are one
                        # overload pair on `self`'s constness; a clone is `ev_clone`.
                        self_t = "const void*" if const_kw.strip() == "const" else "void*"
                        fwd = ", ".join(f"static_cast<decltype({a})&&>({a})" for a in args)
                        call = f"{dname}(_self{', ' + fwd if fwd else ''})"
                        if getattr(m, "is_mirror_accessor", False):
                            fn = dispatch.function_name(dispatch.owner_symbol(i), m)
                            proto = f"{ret} {fn}({self_t} _self{', ' + params if params else ''})"
                            fn_protos.append(f"{proto};")
                            self._pending_class_defs.append(
                                f"{self._definition_kw()}{proto} {{\n        return {call};\n    }}"
                            )
                            continue
                        if m.name == "clone" and not m.params:
                            narrowed = owner is not i and cloneable and not own_clone
                            cret = f"{name}*" if narrowed else ret
                            body = (
                                f"static_cast<{name}*>(static_cast<void*>({call}))"
                                if narrowed
                                else call
                            )
                            fn_protos.append(f"{cret} ev_clone(const {name}* _self);")
                            self._pending_class_defs.append(
                                f"{self._definition_kw()}{cret} ev_clone(const {name}* _self) {{\n"
                                f"        return {body};\n    }}"
                            )
                            continue
                        # DEAD-CANDIDATE 2026-11-10 — an interface's forwarding members
                        # (Phase 2); remove after a clean full run:
                        #     if owner is not i and m.name == "clone" and cloneable and not own_clone:
                        #         # Bug #308: a Cloneable-extending interface's clone() yields
                        #         # its own `Iface*`. The ancestor's dispatcher answers it, and
                        #         # the result is the same object, at the same address.
                        #         lines.append(f"    {name}* clone() const;")
                        #         self._pending_class_defs.append(
                        #             f"{self._definition_kw()}{name}* {name}::clone() const {{\n"
                        #             f"        return static_cast<{name}*>(static_cast<void*>({dname}({self._this()})));\n    }}")
                        #         continue
                        #     # Declared here, defined with the out-of-line bodies: a by-value
                        #     # parameter or return must be complete where it is defined.
                        #     lines.append(f"    {ret} {name_cpp}({params}){const_kw};")
                        #     self._pending_class_defs.append(self._dispatch_entry_def(
                        #         qual=name, ret=ret, name_cpp=name_cpp, params=params,
                        #         const_kw=const_kw, args=args, dname=dname))
        lines.append("};")
        if not i.type_params and fn_protos:
            lines.append("")
            lines.extend(fn_protos)
        return "\n".join(self._dispatch_decl_block(f"class {name};") + lines)

    def _interface_ancestors(self, i) -> list:
        """`[(edge, IrInterface)]` — every interface `i` EXTENDS, transitively, once
        each, nearest first (breadth-first), from its resolved edges."""
        out: list = []
        seen: set = set()
        queue = list(i.extends_resolved or ())
        while queue:
            e = queue.pop(0)
            key = e.decl if e.decl is not None else None  # a TypeId (qualified)
            if key is None or key in seen:
                continue
            seen.add(key)
            node = self._iface_node(key)
            assert node is not None, (
                f"interface {i.id.name}: ancestor {key} is not in this build's world"
            )
            out.append((e, node))
            queue.extend(node.extends_resolved or ())
        return out

    def _interface_forms(self, m, dummy) -> list:
        """(form, return, const) per C++ form of an interface method: two for a
        mirror accessor (`c` const, `m` mutable), one otherwise."""
        if getattr(m, "is_mirror_accessor", False):
            import dataclasses as _dc

            rt = m.return_type
            out = []
            for shape, label, const_kw in (
                (RefShape.IMMUT, "c", " const"),
                (RefShape.MUTABLE, "m", ""),
            ):
                if m.extra_returns:
                    s0 = (
                        _dc.replace(rt, ref_shape=shape)
                        if rt is not None and rt.kind is TypeKind.REFERENCE
                        else rt
                    )
                    ret = (
                        "_EvTuple<"
                        + ", ".join([self._ty(s0)] + [self._ty(p.type) for p in m.extra_returns])
                        + ">"
                    )
                elif rt is not None and rt.kind is TypeKind.REFERENCE:
                    ret = self._ty(_dc.replace(rt, ref_shape=shape))
                else:
                    ret = self._ty(rt) if rt is not None else "void"
                out.append((label, ret, const_kw))
            return out
        if m.extra_returns:
            slots = [m.return_type] + [p.type for p in m.extra_returns]
            ret = "_EvTuple<" + ", ".join(self._ty(t) for t in slots) + ">"
        else:
            ret = self._return_type(m, dummy)
        return [(None, ret, "" if m.is_modify else " const")]

    # DEAD-CANDIDATE 2026-11-09 — the pure-virtual interface emitter, replaced by
    # empty lens structs and dispatchers (LENS_LOWERING_DESIGN.md Phase 2). Remove
    # after a clean full-suite run:
    # def emit_interface(self, i: ir.IrInterface) -> str:
    #     """INTERFACE → C++ abstract class of pure-virtual members. Ports
    #     emit/emitter.py:emit_interface(7740): `template<…>` prefix for a
    #     parametric interface, `: public Base` for EXTENDS, multi/pipe-return →
    #     `_EvTuple<…>`, REFERENCE/class-shaped return → raw pointer, and
    #     bare type-param params as `const T&` (so a concrete override's
    #     `const Person&` matches the vtable slot)."""
    #     self._cur_class_tparams = tuple(i.type_params)
    #     name = i.id.name
    #     header = f"class {name}"
    #     # One or more pure-virtual bases. C++ multiple inheritance of
    #     # interface classes is exactly what this already lowered onto for a
    #     # single parent; N parents is the same construct, comma-separated.
    #     # Lowered from the RESOLVED edges (gh #325), the same `tl.lower_base` the
    #     # class header uses; the fused names are the fallback for an interface
    #     # whose edges were not computed.
    #     ext = i.extends_resolved
    #     parents = ([tl.lower_base(e, self.u) for e in ext]
    #                if ext is not None and len(ext) == len(i.extends)
    #                else [e.name for e in i.extends])
    #     if parents:
    #         header += " : " + ", ".join(f"public {p}" for p in parents)
    #     prefix = ""
    #     if i.type_params:
    #         prefix = "template<" + ", ".join(f"typename {p}" for p in i.type_params) + ">\n"
    #     # dummy owner for _return_type's class-shaped/covariance logic (no
    #     # implements → no covariant rewrite, so a class-shaped return is `Iface*`).
    #     dummy = ir.IrClass(id=i.id, fields=(), init=None, extra_inits=(), methods=(), span=i.span)
    #     lines = [f"{prefix}{header} {{", "public:",
    #              *self.ev_type_descriptor(i, None),
    #              f"    virtual ~{name}() = default;"]
    #     for m in i.methods:
    #         param_strs = []
    #         for p in m.params:
    #             # A pure-virtual slot spells its param exactly as a concrete
    #             # method does (param-modes §4.2): the slot and every override
    #             # declare the same mode, so they lower to the same C++ type.
    #             param_strs.append(self._param(p))
    #         params = ", ".join(param_strs)
    #         name_cpp = nm.cpp_method_name(m.name)
    #         if getattr(m, "is_mirror_accessor", False):
    #             # Mirror accessor: emit TWO pure-virtual forms so each concrete
    #             # override (const `const T* f() const` + mutable `T* f()`, from
    #             # decl_class's two-form emit) has a matching vtable slot. The
    #             # per-form return re-lowers the reference shape of the bare
    #             # return or the pipe-XOR success slot — parallels emit_method's
    #             # form logic (decl_method.py); kept here for the abstract-decl
    #             # path. emit_method stays untouched, so concrete-class golden is
    #             # byte-identical and no non-mirror interface method changes.
    #             import dataclasses as _dc
    #             rt = m.return_type
    #             rets = {}
    #             for shape, label in ((RefShape.IMMUT, "c"), (RefShape.MUTABLE, "m")):
    #                 if m.extra_returns:
    #                     s0 = (_dc.replace(rt, ref_shape=shape)
    #                           if rt is not None and rt.kind is TypeKind.REFERENCE
    #                           else rt)
    #                     rets[label] = ("_EvTuple<" + ", ".join(
    #                         [self._ty(s0)]
    #                         + [self._ty(p.type) for p in m.extra_returns]) + ">")
    #                 elif rt is not None and rt.kind is TypeKind.REFERENCE:
    #                     rets[label] = self._ty(_dc.replace(rt, ref_shape=shape))
    #                 else:
    #                     # Unreachable for a true mirror (its primary return is
    #                     # always a MUTABLE REFERENCE); `_ty` avoids a second
    #                     # IrMethodSig-vs-IrMethod arg-type hit on the ratchet.
    #                     rets[label] = self._ty(rt) if rt is not None else "void"
    #             lines.append(f"    virtual {rets['c']} {name_cpp}({params}) const = 0;")
    #             lines.append(f"    virtual {rets['m']} {name_cpp}({params}) = 0;")
    #         else:
    #             if m.extra_returns:
    #                 slots = [m.return_type] + [p.type for p in m.extra_returns]
    #                 ret = "_EvTuple<" + ", ".join(self._ty(t) for t in slots) + ">"
    #             else:
    #                 ret = self._return_type(m, dummy)
    #             const_kw = "" if m.is_modify else " const"
    #             lines.append(f"    virtual {ret} {name_cpp}({params}){const_kw} = 0;")
    #     # Bug #308 — a Cloneable-extending interface must re-declare clone() with a
    #     # COVARIANT `Iface*` return (narrowing Cloneable's `Cloneable* clone()`), so
    #     # a `Iface*` receiver's clone() yields `Iface*` — the type the collection
    #     # clone path's `_ev_adopt_clone<_ev_unique<Iface>>(p->clone())` needs. Without
    #     # it the inherited `Cloneable*` mismatches. Skip when the interface already
    #     # declares clone() itself (its own decl wins).
    #     if (self.u.is_cloneable(i.id)
    #             and not any(m.name == "clone" for m in i.methods)):
    #         lines.append(f"    virtual {name}* clone() const override = 0;")
    #     lines.append("};")
    #     return "\n".join(lines)
    def emit_enum(self, e: ir.IrEnum) -> str:
        # `enum class {Name} : <backing> { CASE = 1, ... };` — over the backing the
        # IR stamped (the narrowest signed width, I.K.viii(b)); every case (incl.
        # the last) gets a trailing comma.
        lines = [f"enum class {e.id.name} : {enum_backing_cpp(e)} {{"]
        # Use each case's actual value (explicit `CASE = 10` or auto-incremented),
        # falling back to 1-indexed when the IR carries no values.
        vals = e.values if e.values else tuple(range(1, len(e.cases) + 1))
        for case, val in zip(e.cases, vals):
            lines.append(f"    {case} = {val},")
        lines.append("};")
        return "\n".join(lines)

    def emit_group(self, g: ir.IrGroup) -> str:
        # Top-level GROUP → `using EvGroup_X = std::variant<members…>` (Numeric →
        # EvNumeric). Members lowered (primitive → cpp). emit/emitter.py:8655-8663.
        members = ", ".join(self._ty(mt) for mt in g.member_types)
        return f"using {tl._group_cpp(g.id.name)} = std::variant<{members}>;"


def enum_backing_cpp(e) -> str:
    """The C++ spelling of the backing build_ir stamped on an IrEnum (`int8_t` …)."""
    from compiler.common import primitives
    from compiler.common.ces import CompilerInvariantError

    backing = getattr(e, "backing", "") or ""
    cpp = primitives.lower(backing) if backing else None
    if cpp is None:
        raise CompilerInvariantError(f"IrEnum {e.id.name} reached emit with no backing")
    return cpp
