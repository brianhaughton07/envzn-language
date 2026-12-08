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

# (`names as nm` is not imported: an interface has no forwarding members)
from compiler.cxx_emit.emitter import dispatch


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class DeclInterfaceEnumMixin(_MixinBase):
    def emit_interface(self, i: ir.IrInterface) -> str:
        """Does:    emits an INTERFACE as an EMPTY, non-polymorphic C++ struct, preceded
                 by the declarations of the dispatchers its methods call.
        When:    _emit_decls for a module's interfaces, kernel_emit._render_kernel_header, and
                 the template-instance renderers in instances.py (rendered,
                 kernel_instance_units).
        Expects: i: the IrInterface, its EXTENDS edges resolved; every ancestor must be an
                 interface in this build's world.
        Returns: the C++ text: the owed dispatcher declarations, then the struct (its lens
                 alias, type descriptor and `_ev_has_lens` test), then the prototypes of the
                 free functions it owns: the two forms of each mirror accessor and `ev_clone`
                 for a zero-argument clone(). A template interface gets only the struct head,
                 with no lens test and no methods (X13).
        Mutates: sets the emitter's current class type parameters; resets
                 `_pending_dispatch_decls` and `_pending_class_defs`, then fills them with each
                 method form's owed dispatcher declaration and the free functions' bodies,
                 which are emitted later with the out-of-line definitions.
        Fails:   never.
        Errors:  AssertionError when an ancestor is not in this build's world: a compiler bug,
                 never a user error. An error lowering a type propagates.

        A class keeps the struct as an empty base, so every lens is the object's own address.
        An interface has no members to call: a call through it is the interface
        method's DISPATCHER (dispatch.py), which the executable defines over the classes that
        implement it. No vtable, no `virtual`: an interface pointer reaches the object's tag at
        offset 0. A clone() inherited from a Cloneable ancestor is narrowed to return this
        interface's own pointer.

        FLAT: interfaces do not inherit each other in C++. Two interfaces
        sharing an ancestor (`Speaker`, `Mover` EXTENDS `PolyNamed`) would put two `PolyNamed`
        sub-objects in a class implementing both, and two sub-objects of one type cannot share
        an address. So the interface handles its ANCESTORS' methods itself, nearest first (a
        nearer declaration of the same name and parameter types wins), and each class lists
        every interface of its lens closure as a direct base (decl_class._class_bases).
        """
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
                    # (no `name_cpp`: an interface has no forwarding member)
                    for form, ret, const_kw in self._interface_forms(m, dummy):
                        dname = dispatch.dispatcher_name(
                            osym, m.name, dispatch.method_sym(m, owner), form
                        )
                        self._owe_dispatch_decl(dname, ret, const_kw, ptypes)
                        # An interface has no members to call. A call through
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
        lines.append("};")
        if not i.type_params and fn_protos:
            lines.append("")
            lines.extend(fn_protos)
        return "\n".join(self._dispatch_decl_block(f"class {name};") + lines)

    def _interface_ancestors(self, i) -> list:
        """Does:    lists every interface `i` EXTENDS, transitively, once each, nearest first
                 (breadth-first), from its resolved edges.
        When:    emit_interface, for the lens test and the inherited methods.
        Expects: i: an IrInterface whose `extends_resolved` is set, or None for no parents.
        Returns: `[(edge, IrInterface)]`; [] when it extends nothing. An edge with no
                 declaration is skipped.
        Mutates: nothing.
        Fails:   never.
        Errors:  AssertionError when an ancestor is not in this build's world: a compiler bug,
                 never a user error.
        """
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
        """Does:    lists the C++ forms of one interface method, each with its return type and
                 const qualifier.
        When:    emit_interface, for each method it emits a dispatcher declaration for.
        Expects: m: the interface's IrMethodSig. dummy: a stand-in IrClass for the interface,
                 which _return_type needs for its class-shaped return logic.
        Returns: `[(form, return, const)]`: two entries for a mirror accessor (`c` with
                 " const" and an immutable reference return, `m` with "" and a mutable one);
                 else one entry with form None, " const" unless the method is MODIFY. A
                 multi-return method's return is an `_EvTuple<...>`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering a type propagates.
        """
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

    def emit_enum(self, e: ir.IrEnum) -> str:
        """Does:    emits an ENUM as `enum class Name : <backing> { CASE = value, ... };`, over the
                 backing the IR stamped (the narrowest signed width, I.K.viii(b)).
        When:    _emit_decls, emit_class (a nested enum), _ns_decl_lines (an enum in a
                 namespace), and kernel_emit._render_kernel_header.
        Expects: e: an IrEnum with its backing stamped.
        Returns: the C++ text. Each case takes its value from the IR (explicit `CASE = 10` or
                 auto-incremented), falling back to 1, 2, 3 ... when the IR carries no values;
                 every case, the last included, ends in a comma.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError from enum_backing_cpp when no backing was stamped.
        """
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
        """Does:    emits a top-level GROUP as `using EvGroup_X = std::variant<members...>;`
                 (Numeric lowers to EvNumeric).
        When:    _emit_decls, for each of the module's groups.
        Expects: g: an IrGroup with its member types resolved.
        Returns: the alias line, each member lowered to its C++ type (a primitive to its C++
                 primitive).
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering a member type propagates.
        """
        # Top-level GROUP → `using EvGroup_X = std::variant<members…>` (Numeric →
        # EvNumeric). Members lowered (primitive → cpp).
        members = ", ".join(self._ty(mt) for mt in g.member_types)
        return f"using {tl._group_cpp(g.id.name)} = std::variant<{members}>;"


def enum_backing_cpp(e) -> str:
    """Does:    spells the backing build_ir stamped on an IrEnum in C++ (`int8_t` ...).
    When:    emit_enum, emit_struct (a nested enum), and emit_cpp / emit_hpp (an enum's
             opaque forward declaration).
    Expects: e: an IrEnum; its `backing` names a primitive.
    Returns: the C++ primitive spelling.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  CompilerInvariantError when the enum reached emit with no backing, or with one
             that primitives.lower does not know.
    """
    from compiler.common import primitives
    from compiler.common.ces import CompilerInvariantError

    backing = getattr(e, "backing", "") or ""
    cpp = primitives.lower(backing) if backing else None
    if cpp is None:
        raise CompilerInvariantError(f"IrEnum {e.id.name} reached emit with no backing")
    return cpp
