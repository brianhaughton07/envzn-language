# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/expr_ref.py — ExprRefMixin — variable / self / field-read expression emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.cxx_emit import names as nm
from compiler.cxx_emit import type_lowering as tl
from compiler.cxx_emit.type_lowering import is_lazy_always_present
from compiler.common.resolved_type import TypeKind, RefShape
from compiler.evir import nodes as ir
from compiler.evir import shape_queries as sq
from compiler.cxx_emit.emitter.constant_tables import is_c_cells


def _is_string_constant(e) -> bool:
    """Does:    asks whether an expression reads a CONSTANT String member, which decl_class
             emits as a lazy accessor (`static const String& NAME()`), so the read must
             call it.
    When:    ExprRefMixin._e_IrVarRef for a CONSTANT binding, and _e_IrFieldRead for a
             namespace's leading-dot constant read.
    Expects: e: an IR expression already known to read a CONSTANT member.
    Returns: True when its type is a bare String and it is not a FOREIGN BIND CONSTANT;
             False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A FOREIGN BIND CONSTANT is a captured `_ev_fbc_` value, not an accessor, and is
    excluded: a VarRef whose C++ spelling starts with `_ev_fbc_` returns False.
    """
    t = getattr(e, "type", None)
    if t is None or t.is_wrapper or t.decl is None or t.decl.name != "String":
        return False
    return not str(nm.cxx_spelling(e) if isinstance(e, ir.IrVarRef) else "").startswith("_ev_fbc_")


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class ExprRefMixin(_MixinBase):
    # ── references / access ───────────────────────────────────────────────────
    def _e_IrVarRef(self, e):
        """Does:    emits a variable reference as C++, by its binding: a bare SELF field, a
                 LOCAL or PARAM, an enum case, a CONSTANT or a SINGLETON instance.
        When:    node_lowering's IrVarRef entry, through emit_expr, for every variable read.
        Expects: e: an IrVarRef with its binding, owner and symbol stamped by build_ir.
        Returns: the C++ text: a SELF field by its collision rename or bare name (C++
                 implicit member access, never `this->`); a LOCAL/PARAM by its FINAL-inline
                 splice rename or C++ spelling, a lazily always-present LOCAL wrapped in
                 `_ev_lazy(...)`; an enum case as `Enum::CASE`, qualified by its dependency
                 namespace (a kernel enum stays bare); a CONSTANT as `Owner::NAME` (`_Owner`
                 for a SINGLETON, module-qualified for a dependency's, `()` appended for a
                 String accessor) or a FOREIGN BIND CONSTANT's bare `_ev_fbc_` symbol; a
                 SINGLETON as its global instance name.
        Mutates: nothing.
        Fails:   never.
        Errors:  NotImplementedError for any other binding: a compiler bug, never a user
                 error (the driver's catch-all reports it as E9039).
        """
        if e.binding is ir.Binding.SELF_FIELD:
            # A BARE field identifier (no `.` prefix) emits bare — C++ implicit
            # member access, never `this->`; the dotted `.field` form is an
            # IrFieldRead(IrSelf) instead.
            return self._active_field_renames().get(e.name) or nm.cxx_spelling(e)
        if e.binding in (ir.Binding.LOCAL, ir.Binding.PARAM):
            # FINAL-inline body: params/locals are renamed with the splice prefix.
            if e.name in self._inline_renames:
                return self._inline_renames[e.name]
            _nm = nm.cxx_spelling(e)
            # The LOCAL half of lazy materialisation. A field of an always-present built-in
            # starts NULL and materialises `""` on first access (_e_IrFieldRead
            # below); a LOCAL had neither half — it was emitted `_ev_unique<T> s;`
            # and any touch dereferenced null. Creation stays free, which is the
            # whole point of lazy: the allocation happens HERE, at the access, so
            # `String s` costs nothing until something reads it and there is no
            # reachable path that segfaults.
            #
            # LOCAL only, never PARAM: an always-present PARAM is already a borrow
            # POINTER (`const String*`) under the borrow ABI, not an owning handle,
            # so it is never null and `_ev_lazy` could not bind to it anyway.
            # An assignment's bare-local LHS does not come through here
            # (_s_IrAssign builds it directly), so a rebind still costs no alloc.
            if e.binding is ir.Binding.LOCAL and is_lazy_always_present(getattr(e, "type", None)):
                return f"_ev_lazy({_nm})"
            return _nm
        if e.binding is ir.Binding.ENUM_CASE:
            # `Enum::CASE`, module-qualified for a DEP enum. build_ir drops the
            # module qualifier (name carries the bare `Enum::CASE`, owner is the
            # bare TypeId), so re-qualify the enum head with its
            # dep namespace here: `Logger::LogLevel::INFO` cross-module, bare
            # `LogValueKind::K_EMPTY` intra-module.
            if "::" in e.name:
                enum_head, _, case = e.name.rpartition("::")
            else:
                enum_head, case = (e.owner.name if e.owner is not None else ""), e.name
            if "::" in enum_head:  # already module-qualified
                return f"{enum_head}::{case}"
            ns = (
                tl.cxx_qualifier(e.owner, self.u) if e.owner is not None else None
            ) or self._enum_namespace(enum_head)
            if ns == "ENVZN":
                ns = None  # kernel enums are in scope via `using namespace ENVZN`
            head = f"{ns}::{enum_head}" if ns else enum_head
            return f"{head}::{case}"
        if e.binding is ir.Binding.CONSTANT:
            # owner=None ⇒ a FOREIGN BIND CONSTANT (`INT64_MIN`, `O_RDONLY`, …):
            # build_ir classifies a bare VarRef naming a foreign constant as
            # CONSTANT with no owner and stamps its `symbol`, `_ev_fbc_<NAME>`.
            if e.owner is None:
                return nm.cxx_spelling(e)
            # `Class::CONST` static constexpr access; a SINGLETON's constant
            # qualifies through the `_`-prefixed type (`_Math::PI`).
            cls = f"_{e.owner.name}" if self.u.is_singleton(e.owner) else e.owner.name
            # A DEPENDENCY's constant qualifies to its module (`liba::Codec::LIMIT`),
            # by the owner's provenance, as a dependency class does; a local or kernel owner
            # stays bare.
            ns = self._wrap_namespace(
                e.owner.name, include_kernel=False, module=getattr(e.owner, "module", None)
            )
            if ns and "::" not in cls:
                cls = f"{ns}::{cls}"
            # A namespace's `FOREIGN BIND CONSTANT` member reads by its `symbol`
            # (`Limits::_ev_fbc_INT8_MIN`), since `Limits::INT8_MIN` is a macro.
            # A CONSTANT String is a lazy accessor (decl_class), read by calling it.
            call = "()" if _is_string_constant(e) else ""
            return f"{cls}::{nm.cxx_spelling(e)}{call}"
        if e.binding is ir.Binding.SINGLETON:
            # Bare reference to the singleton's global instance (`Math`, `Stdio`);
            # member access is value-dot (`Math.PI`, `Math.floor(...)`).
            # The singleton instance is a global object, not `::`.
            return e.name
        raise NotImplementedError(f"VarRef binding {e.binding}: 49c/d")

    def _e_IrSelf(self, e):
        """Does:    emits SELF as an expression.
        When:    node_lowering's IrSelf entry, through emit_expr.
        Expects: e: the IrSelf node (unused).
        Returns: _self_ref's text: the splice's receiver inside a FINAL-inline body, else the
                 object the member body runs on.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self._self_ref()

    def _e_IrFieldRead(self, e):
        """Does:    emits a field read `obj.field` as C++.
        When:    node_lowering's IrFieldRead entry, through emit_expr.
        Expects: e: an IrFieldRead whose object and field types are resolved.
        Returns: the C++ text. A namespace's leading-dot read outside a splice is
                 `Namespace::member` (`()` for a String constant), the same text a bare
                 constant reference gives. `.length` / `.capacity` on an array is the cell
                 count of a CONSTANT table, the store's field of a native array, or the
                 array's accessor call; `.rank` / `.count` on a runtime `T[,]` is its accessor
                 call. Any other field is `recv` + separator + the field's collision rename
                 or name, wrapped in `_ev_lazy(...)` when the field is an always-present
                 String or ByteBuffer.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the receiver propagates.
        """
        # A NAMESPACE has no instance/`this` — a leading-dot self-access (`.BASE`,
        # `.SIZES`) reaches its own CONSTANT member (a namespace's only data is
        # CONSTANT, per E1107). Emit the qualified `Namespace::member` form —
        # identical to how a BARE constant reference in the same namespace lowers
        # (the Binding.CONSTANT path → `{owner}::{name}`), so `.BASE` and `BASE`
        # are byte-identical. Without this a namespace `.member` lowered to
        # `this->member` — a clang error (no `this`).
        # (Only outside a FINAL-inline splice: inside one, IrSelf refers to the
        # spliced method's receiver, not the namespace — let _recv_form handle it.)
        if (
            isinstance(e.obj, ir.IrSelf)
            and self._inline_recv is None
            and isinstance(self._cur_owner, ir.IrNamespace)
        ):
            fld = self._active_field_renames().get(e.field) or e.field
            call = "()" if _is_string_constant(e) else ""
            return f"{self._cur_owner.id.name}::{fld}{call}"
        # `.length` / `.capacity` on an array storage shape, and `.length` on a
        # text class (String/DynamicString), are METHODS not data fields — emit
        # `({recv}{sep}length())`. (Classes with a real
        # `length` field — Stack/Queue/… — fall through to the field access.)
        ot = getattr(e.obj, "type", None)
        # peel a REFERENCE wrapper — `.length` on a `REFERENCE byte[]` / reference
        # field still targets the underlying array/text accessor.
        rt = ot.inner if (ot is not None and ot.kind is TypeKind.REFERENCE) else ot
        # `.length`/`.capacity` on a BUILTIN array lower to the array's accessor.
        # Text CLASSES have no `.length`/`.size` field (I.C.c.i) — those field
        # reads are rejected in the analyzer (field-existence), so the former
        # String/DynamicString `is_text` phantom-dispatch here is gone.
        if e.field in ("length", "capacity") and rt is not None:
            is_arr = rt.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY)
            if is_arr and is_c_cells(
                e.obj, getattr(self, "_cur_const_tables", ()), getattr(self, "_cur_owner", None)
            ):
                # A CONSTANT table's length and capacity are its cell count.
                recv_str = self.emit_expr(e.obj)
                return f"((int64_t)std::extent_v<std::remove_reference_t<decltype({recv_str})>>)"
            if is_arr:
                recv_str, sep = self._field_recv_form(e.obj)
                if self._native_elem(rt) is not None:
                    # A native array's count is its store's.
                    return f"({recv_str}{sep}store.{e.field})"
                return f"({recv_str}{sep}{e.field}())"
        # `.rank` / `.count`: a fixed `T[M,N]`'s are constants of its type; a
        # runtime `T[,]`'s are NativeNdArray[T]'s own `rank()` / `count()`, read off
        # its store.
        if e.field in ("rank", "count") and rt is not None and rt.kind is TypeKind.NDARRAY:
            recv_str, sep = self._field_recv_form(e.obj)
            return f"({recv_str}{sep}{e.field}())"
        recv_str, sep = self._field_recv_form(e.obj)
        # field/method-collision rename, keyed by the RECEIVER's class (self → the
        # current class; `other.data` → other's class). So `other.data` on another
        # ByteBuffer reaches the renamed `_data`, not the colliding `data()` method.
        if isinstance(e.obj, ir.IrSelf):
            fld = self._active_field_renames().get(e.field)
        else:
            ot = e.obj.type
            oh = ot.head if ot is not None else None
            ocls = oh.decl.name if (oh is not None and oh.decl is not None) else None
            fld = self._all_field_renames.get(ocls, {}).get(e.field) if ocls else None
        raw = f"{recv_str}{sep}{fld or e.field}"
        # Reading an ALWAYS-PRESENT built-in field (`String` /
        # `ByteBuffer`, never EMPTY per I.D.vii.b). The storage starts NULL (no
        # per-field malloc at construction); `_ev_lazy` materialises `""` here, on
        # first access, so the read yields the value the language promises instead
        # of dereferencing null. One predictable null test, no allocation unless
        # the field is actually read without ever having been assigned.
        if is_lazy_always_present(getattr(e, "type", None)):
            return f"_ev_lazy({raw})"
        return raw

    def _is_growable_cell_subscript(self, e) -> bool:
        """Does:    asks whether `e` is `arr[i]` on a RAW GROWABLE array (ARRAY or SSO_ARRAY, not
                 FIXED_ARRAY, not the `Array`-wrapper class) whose element is stored INLINE
                 BY VALUE (a STRUCT or VALUE_CLASS).
        When:    _field_recv_form, choosing the receiver of a field read.
        Expects: e: any IR expression; a REFERENCE-wrapped array type is peeled.
        Returns: True for such a subscript; False for anything else, including a subscript
                 that sq.is_array_subscript claims.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Its mutable operator[] returns the high-water-mark `_Ref` write-proxy, which has no
        member-access path, so element FIELD access `arr[i].field` (read or write) must
        route through `.at(i)` — the bounds-checked existing-cell `T&`. Restricted to
        value-stored elements on purpose: a HEAP-CLASS element is an `_ev_unique<T>` handle
        reached with `->` (and the `_Ref::operator->` proxy already serves it), a
        FIXED_ARRAY already hands back a direct `T&`, and method calls (`arr[i]->m()`) stay
        on the proxy by design.
        """
        if not isinstance(e, ir.IrIndex) or sq.is_array_subscript(e):
            return False
        at = getattr(e.obj, "type", None)  # the ARRAY type
        if at is not None and at.kind is TypeKind.REFERENCE:
            at = at.inner
        if at is None or at.kind not in (TypeKind.ARRAY, TypeKind.SSO_ARRAY):
            return False
        elem = at.inner  # element type
        return elem is not None and elem.kind in (TypeKind.STRUCT, TypeKind.VALUE_CLASS)

    def _e_growable_cell_at(self, e) -> str:
        """Does:    emits a growable raw-array subscript used as a member-access base as the
                 bounds-checked existing-cell `T&`, which supports field access where
                 operator[] returns the member-less `_Ref` proxy.
        When:    _field_recv_form, when _is_growable_cell_subscript holds.
        Expects: e: an IrIndex that _is_growable_cell_subscript accepted.
        Returns: `recv.at(idx)`, with a REFERENCE receiver dereferenced as `(*recv)`; for a
                 native array, _native_cell's checked cell access instead.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the receiver or index propagates.
        """
        recv = self.emit_expr(e.obj)
        ot = getattr(e.obj, "type", None)
        if ot is not None and ot.kind is TypeKind.REFERENCE:
            recv = f"(*{recv})"
        elem = self._native_elem(ot)
        if elem is not None:
            return self._native_cell(recv, self.emit_expr(ir.unguarded(e.index)), elem, "checked")
        return f"{recv}.at({self.emit_expr(ir.unguarded(e.index))})"

    def _field_recv_form(self, obj):
        """Does:    renders a field read's receiver and separator, like _recv_form, except that a
                 growable raw-array subscript base (`arr[i]`), whose operator[] yields the
                 member-less `_Ref` proxy, is emitted as `arr.at(i)`.
        When:    _e_IrFieldRead only; method-call receivers keep _recv_form (the proxy's
                 operator-> already works).
        Expects: obj: the field read's receiver expression.
        Returns: a (receiver text, separator) pair; the separator is "." for the `.at(i)`
                 form, otherwise whatever _recv_form chose.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the receiver propagates.
        """
        if self._is_growable_cell_subscript(obj):
            return self._e_growable_cell_at(obj), "."
        return self._recv_form(obj)

    def _active_field_renames(self) -> dict:
        """Does:    picks the field/method-collision renames for the class whose SELF is being
                 emitted: inside a FINAL-inline splice the INLINED method's class
                 (_inline_self_class), else the class being emitted (_cur_field_renames).
        When:    _e_IrVarRef (a bare SELF field), _e_IrFieldRead (a SELF receiver or a
                 namespace member), and stmt_assign._s_IrAssign (a bare field target).
        Expects: nothing.
        Returns: the rename dict, field name to C++ name; empty when the class renames
                 nothing.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        So a spliced `recv->data` (ByteBuffer.data() inlined into ByteOrderCodec) renames
        against ByteBuffer, not the enclosing class.
        """
        if self._inline_recv is not None and self._inline_self_class is not None:
            return self._all_field_renames.get(self._inline_self_class.id.name, {})
        return self._cur_field_renames

    def _self_field_is_owned_string(self, name: str) -> bool:
        """Does:    asks whether `name` is a plain String field of the class whose SELF is being
                 emitted: owning (not REFERENCE / SHARED), not CONSTANT.
        When:    stmt_assign._s_IrAssign, for a bare field target.
        Expects: name: a field name. Inside a FINAL-inline splice SELF is the inlined
                 method's class, else the current owner.
        Returns: True for such a field; False when the owner is not a class, has no field
                 by that name, or the field is anything else.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Such a field is an `_ev_unique<String>` read through `_ev_lazy`, so an empty handle
        reads as "".
        """
        owner = (
            self._inline_self_class
            if self._inline_recv is not None and self._inline_self_class is not None
            else self._cur_owner
        )
        if not isinstance(owner, ir.IrClass):
            return False
        for f in owner.fields:
            if f.name == name:
                t = f.type
                return (
                    getattr(f, "ref_shape", None) is RefShape.NONE
                    and not f.is_constant
                    and t is not None
                    and t.kind is TypeKind.CLASS
                    and self._type_name(t) == "String"
                )
        return False

    def _self_field_is_shared(self, name: str) -> bool:
        """Does:    asks whether `name` is a `SHARED MUTABLE REFERENCE` field of the class being
                 emitted (lowered to a strong `_ev_shared<T>` handle).
        When:    stmt_assign._s_IrAssign, to choose the retaining `=@` bind (copy the handle,
                 not `.get()`).
        Expects: name: a field name.
        Returns: True when the current owner is a class whose field by that name has the
                 SHARED ref shape; False otherwise, including for no owner or a NAMESPACE.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        owner = self._cur_owner
        if not isinstance(owner, ir.IrClass):  # None, or a NAMESPACE (no fields)
            return False
        for f in owner.fields:
            if f.name == name:
                return getattr(f, "ref_shape", None) is RefShape.SHARED
        return False
