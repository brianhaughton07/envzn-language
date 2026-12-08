# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/decl_struct.py — DeclStructMixin — struct emit (deep-copy members, all-POD detection).
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common.resolved_type import TypeKind
from compiler.evir import nodes as ir


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class DeclStructMixin(_MixinBase):
    def emit_struct(self, s: ir.IrStruct, is_class_nested: bool = False) -> str:
        if s.type_params:
            raise NotImplementedError("templated struct: later 49d")
        if s.is_boundary_pod:
            raise NotImplementedError("boundary-POD struct: later 49d")
        name = s.id.name
        # constexpr-tag the ctors only when every field is POD (primitive/enum/
        # nested-POD-struct) — a String/class/array field makes the struct a non-
        # literal type. emit/emitter.py:8004.
        cx = "constexpr " if self._struct_all_pod(s) else ""
        lines = [f"struct {name} {{"]
        # gh #151 borrow-ABI: a STRUCT borrows as `const T&`, like a VALUE
        # CLASS — see decl_class. Members are public by default in a struct,
        # so no access label is needed.
        lines.append("    using _ev_borrows_by_ref = void;")
        # Bug #61: nested GROUP / ENUM decls emit before the fields so a field
        # can reference them by bare name. emit/emitter.py:7983 (struct-nested-*).
        for nd in getattr(s, "nested_types", ()) or ():
            if isinstance(nd, ir.IrGroup):
                members_cpp = ", ".join(self._ty(mt) for mt in nd.member_types)
                lines.append(f"    using {nd.id.name} = std::variant<{members_cpp}>;")
            elif isinstance(nd, ir.IrEnum):
                # The same enum a top-level one is: its backing and its values.
                from .decl_interface_enum import enum_backing_cpp

                vals = nd.values if nd.values else tuple(range(1, len(nd.cases) + 1))
                body = ", ".join(f"{c} = {v}" for c, v in zip(nd.cases, vals))
                lines.append(f"    enum class {nd.id.name} : {enum_backing_cpp(nd)} {{ {body} }};")
        for f in s.fields:
            lines.append(f"    {self._ty(f.type)} {f.name};")
        # A class-nested PRIVATE struct emits as a pure C++ aggregate (NO ctors):
        # constexpr member fns of a struct nested in a still-incomplete enclosing
        # class can't be used in a constant expression. emit/emitter.py:8003.
        if s.fields and not is_class_nested:
            dflt = ", ".join(f"{f.name}{{}}" for f in s.fields)
            lines.append(f"    {cx}{name}() : {dflt} {{}}")
            params = ", ".join(f"{self._ty(f.type)} {f.name}" for f in s.fields)
            # A move-only `_ev_unique<String>` scalar field must be std::move'd
            # into the member-init list (copy-init would fail); other fields
            # copy. emit/emitter.py:8037 (struct-value-ctor).
            inits = ", ".join(
                f"{f.name}(std::move({f.name}))"
                if self._is_str_scalar(f.type)
                else f"{f.name}({f.name})"
                for f in s.fields
            )
            lines.append(f"    {cx}{name}({params}) : {inits} {{}}")
            # Option A — STRUCT value semantics. A String / String[] field makes
            # the implicit copy ctor deleted (`_ev_unique` is move-only); generate
            # a deep-copy copy-ctor + copy-assign (String fields clone, String[]
            # loop-clone, others copy) and re-default the move ops the user copy
            # ops would suppress. emit/emitter.py:8048.
            if any(self._is_str_scalar(f.type) or self._is_str_array(f.type) for f in s.fields):
                lines.extend(self._struct_deep_copy_members(s))
        elif not s.fields and not is_class_nested:
            lines.append(f"    {cx}{name}() {{}}")
        lines.append("};")
        return "\n".join(lines)

    def emit_union(self, u: ir.IrUnion) -> str:
        # A C++ `union` of the arms. The enclosing value class owns the tag and
        # says which arm is live; the union says nothing about it. What C++ needs
        # beyond the arms depends on what they are (I.D(h)):
        #   - all trivial (scalars, enums, UNSAFE.HANDLE, REFERENCE arms, which
        #     lower to raw pointers): nothing — a plain, copyable POD union;
        #   - an OWNING arm (a class or interface handle) deletes C++'s implicit
        #     members, so: a ctor that ZEROES every byte (an owning arm starts
        #     null), an EMPTY dtor (the holder drops the live arm by its tag), a
        #     DELETED copy (an owning arm is never duplicated by bits), and a move
        #     that RELOCATES the bytes and zeroes the source — sound because every
        #     legal arm is trivially relocatable (the arm rule, E6110);
        #   - no owning arm but a value class (`number`, `complex`, `decimal128`,
        #     which lower to classes with constructors): the same zeroing ctor and
        #     empty dtor, and a byte COPY — the arm rule admits only blittable
        #     value classes, so the bytes are the value.
        name = u.id.name
        lines = [f"union {name} {{"]
        for f in u.fields:
            lines.append(f"    {self._ty(f.type)} {f.name};")
        owning = any(self._union_arm_owning(f.type) for f in u.fields)
        valued = any(self._union_arm_value_class(f.type) for f in u.fields)
        if owning or valued:
            lines.append(
                f"    {name}() noexcept {{ __builtin_memset((void*)this, 0, sizeof *this); }}"
            )
            lines.append(f"    ~{name}() {{}}")
        if owning:
            lines.append(f"    {name}(const {name}&) = delete;")
            lines.append(f"    {name}& operator=(const {name}&) = delete;")
            lines.append(
                f"    {name}({name}&& __o) noexcept {{ __builtin_memcpy((void*)this, (const void*)&__o, sizeof *this);"
                f" __builtin_memset((void*)&__o, 0, sizeof __o); }}"
            )
            lines.append(
                f"    {name}& operator=({name}&& __o) noexcept {{ if (this != &__o) {{"
                f" __builtin_memcpy((void*)this, (const void*)&__o, sizeof *this);"
                f" __builtin_memset((void*)&__o, 0, sizeof __o); }} return *this; }}"
            )
        elif valued:
            lines.append(
                f"    {name}(const {name}& __o) noexcept {{ __builtin_memcpy((void*)this, (const void*)&__o, sizeof *this); }}"
            )
            lines.append(
                f"    {name}& operator=(const {name}& __o) noexcept {{ if (this != &__o) {{"
                f" __builtin_memcpy((void*)this, (const void*)&__o, sizeof *this); }} return *this; }}"
            )
        lines.append("};")
        return "\n".join(lines)

    @staticmethod
    def _union_arm_owning(t) -> bool:
        """An arm that OWNS what it points at: a class or interface handle. A
        REFERENCE arm is a raw pointer that owns nothing."""
        if t.kind is TypeKind.REFERENCE:
            return False
        return t.kind in (TypeKind.CLASS, TypeKind.INTERFACE) or bool(t.is_wrapper)

    @staticmethod
    def _union_arm_value_class(t) -> bool:
        """An arm whose C++ type is a class with constructors but no heap: a
        VALUE CLASS, or a primitive a kernel value class backs (`number`)."""
        if t.kind is TypeKind.VALUE_CLASS:
            return True
        return t.kind is TypeKind.PRIMITIVE and t.backing is not None

    def _union_has_owning_arm(self, t) -> bool:
        """`t` names a UNION of this program with an owning arm (the `obj` arm of
        `Opaque`'s `OpaqueType`) — the case decl_class gives its holder explicit
        copy and move members for."""
        name = t.decl.name if (t is not None and t.decl is not None) else None
        for u in getattr(self.ir.root, "unions", ()):
            if u.id.name == name:
                return any(self._union_arm_owning(f.type) for f in u.fields)
        return False

    @classmethod
    def _union_arm_nontrivial(cls, t) -> bool:
        """An arm that makes the union need members C++ will not supply."""
        return cls._union_arm_owning(t) or cls._union_arm_value_class(t)

    def _struct_deep_copy_members(self, s) -> list:
        """The Option-A copy-ctor + copy-assign + re-defaulted move ops for a
        struct with String/String[] fields. emit/emitter.py:8064-8110."""
        name = s.id.name
        # A String[] field needs NO manual element-clone loop: the kernel's
        # `_ObjectArray` copy ctor / copy-assign already deep-clone every element
        # (EV_object_array.hpp — "clone (or share) every live element"), so a
        # plain value copy of the array member IS the deep copy. Only a scalar
        # move-only `_ev_unique<String>` field needs the explicit `->clone()`.
        cc_inits = []
        for f in s.fields:
            if self._is_str_scalar(f.type):
                cc_inits.append(
                    f"{f.name}(__o.{f.name} ? "
                    f"_ev_unique<String>(ev_clone(_ev_self(__o.{f.name}))) "
                    f": _ev_unique<String>())"
                )
            else:
                cc_inits.append(f"{f.name}(__o.{f.name})")
        out = []
        out.append(f"    {name}(const {name}& __o) : {', '.join(cc_inits)} {{}}")
        out.append(f"    {name}& operator=(const {name}& __o) {{")
        for f in s.fields:
            if self._is_str_scalar(f.type):
                out.append(
                    f"        {f.name} = __o.{f.name} ? "
                    f"_ev_unique<String>(ev_clone(_ev_self(__o.{f.name}))) "
                    f": _ev_unique<String>();"
                )
            else:
                out.append(f"        {f.name} = __o.{f.name};")
        out.append("        return *this;")
        out.append("    }")
        out.append(f"    {name}({name}&&) = default;")
        out.append(f"    {name}& operator=({name}&&) = default;")
        return out

    def _struct_all_pod(self, s) -> bool:
        """Every field POD (primitive/enum/nested-POD-struct) → a literal type."""
        if self._struct_by_name is None:
            self._struct_by_name = {st.id.name: st for st in self.ir.root.structs}
        for f in s.fields:
            t = f.type
            if t.is_wrapper:
                return False
            if t.kind in (TypeKind.PRIMITIVE, TypeKind.ENUM):
                continue
            if t.kind is TypeKind.STRUCT:
                nested = self._struct_by_name.get(t.decl.name)
                if nested is not None and nested is not s and self._struct_all_pod(nested):
                    continue
            return False
        return True

    @staticmethod
    def _is_str_scalar(t) -> bool:
        return (
            not t.is_wrapper
            and t.decl is not None
            and t.decl.name == "String"
            and t.kind is TypeKind.CLASS
        )

    @staticmethod
    def _is_str_array(t) -> bool:
        return (
            t.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY)
            and t.inner is not None
            and not t.inner.is_wrapper
            and t.inner.decl is not None
            and t.inner.decl.name == "String"
        )
