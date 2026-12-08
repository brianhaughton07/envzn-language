# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/call_format.py — CallFormatMixin — format-string / to-string argument coercion.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common.resolved_type import TypeKind
# DEAD-CANDIDATE 2026-10-29 — used only by the commented-out format path below.
# from compiler.evir import nodes as ir
# from compiler.evir import shape_queries as sq
# from compiler.cxx_emit import names as nm


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class CallFormatMixin(_MixinBase):
    # DEAD-CANDIDATE 2026-10-29 — the old format-call path (Formatter/opaque plan
    # Phase 4): a String/DynamicString `format`/`formatWith` call is rewritten to
    # `Formatter->format(recv, FormatArgument...)` by analyze/format_calls before
    # run 2, so no `format` call on a String reaches the emitter; its call site in
    # call_core._e_IrCall is commented out with it. Remove after a clean
    # full-suite run.
    # def _needs_formatter(self, e) -> bool:
    #     """Route `.format(...)` through Formatter() when the literal template
    #     carries a `$N:` format-spec OR any arg's static type is non-String
    #     (emit/emitter.py:3208)."""
    #     if isinstance(e.recv, ir.IrStringLit):
    #         v = e.recv.value or ""
    #         for i in range(len(v) - 2):
    #             if v[i] == '$' and '1' <= v[i + 1] <= '9' and v[i + 2] == ':':
    #                 return True
    #     for a in e.args:
    #         # Any non-String arg routes through Formatter (which per-arg-converts
    #         # — e.g. `char[]`/value-class → String). bin keys on the NOMINAL name
    #         # (`arg.type.name != "String"`), so a `char[]` (head name `char`, the
    #         # Error.message case) flags True while a `String[]` (head `String`)
    #         # does not. emit/emitter.py:3208.
    #         if self._type_name(getattr(a, "type", None)) != "String":
    #             return True
    #     return False
    # def _classes_with_to_string(self) -> set:
    #     # Root-module classes that declare `toString()` — bin's _class_has_toString
    #     # restricted to _implementing_classes (module decls). emit/emitter.py:1092.
    #     if self._to_string_classes is None:
    #         self._to_string_classes = {
    #             c.id.name for c in self.ir.root.classes
    #             if any(m.name == "toString" for m in c.methods)}
    #     return self._to_string_classes
    # def _format_conv_arg(self, a) -> str:
    #     """Per-arg compile-time conversion for the Formatter path (stdio-spec §8
    #     Phase 2, emit/emitter.py:3243+). A value-class arg opaque[] can't wrap is
    #     snapshotted to its heap form; a module class with toString() renders via an
    #     IS-VALID-guarded call ("EMPTY" for a null handle), one without renders
    #     "[??]" (bin also warns W10090 — evir omits the warning, emit-only). Plain
    #     emit_expr for the raw arg (bin uses no move/clone shaping here)."""
    #     # (Bug #299 mirror-accessor deref is applied once, in _decay_index_proxy,
    #     # which is on BOTH format paths — the formatter and the direct call.)
    #     t = a.type
    #     raw = self.emit_expr(a)
    #     nm_ = (t.decl.name if (t is not None and not t.is_wrapper
    #                            and t.decl is not None) else None)
    #     # `->`, not `.`: the dynamic pair stopped being VALUE CLASSes on 2026-08-24,
    #     # so `raw` is now a handle (`_ev_unique<T>` for a local) or a borrow pointer
    #     # (`T*` for a param) — both reached with `->`. As value classes both were
    #     # plain objects and `.` was right; nothing else about this snapshot changed.
    #     if nm_ == "DynamicString":
    #         return f"_ev_unique<String>(({raw})->toString())"
    #     if nm_ == "DynamicByteBuffer":
    #         return f"_ev_unique<ByteBuffer>(({raw})->toByteBuffer())"
    #     if (nm_ is not None and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
    #             and nm_ in self._module_class_names()
    #             and nm_ not in ("String", "DynamicString",
    #                             "DynamicByteBuffer", "ByteBuffer")):
    #         if nm_ in self._classes_with_to_string():
    #             return (f"_ev_unique<String>(({raw}) ? ({raw})->toString() : "
    #                     f'ENVZN::_string_from_utf8("EMPTY").release())')
    #         return 'ENVZN::_string_from_utf8("[??]")'
    #     return raw
    # def _decay_index_proxy(self, a, src: str) -> str:
    #     """Decay a value-array subscript from its `_Ref` PROXY to the element VALUE.
    #
    #     A `_ValueArray` subscript returns a `_Ref` proxy so that `arr[i] = x` can be an
    #     lvalue — and the proxy's copy constructor is DELETED. `_opq_pack` is a template,
    #     so passing `arr[i]` straight in deduces `T = _Ref` and tries to COPY it, and clang
    #     rejects the emitted C++ ("call to deleted constructor of ..._Ref"). So
    #     `printline(("$1")->format(arr[i]))` — an entirely ordinary line — did not build,
    #     while `int64 v = arr[i]` did (assigning to the element type fires _Ref's implicit
    #     conversion operator).
    #
    #     As an rvalue ARGUMENT the proxy is never what we want, so cast to the element
    #     type, which fires the same conversion operator and is otherwise a no-op. Only
    #     PRIMITIVE elements are touched — a class element is already a handle, not a proxy.
    #     """
    #     # Phase 4d.1: `a` may be an `IrCoerce`-wrapped scalar crossing — peel
    #     # to test the SOURCE shape (the proxy is a property of the subscript
    #     # underneath, not of whatever it is coerced into).
    #     _peeled = self._peel_coerce(a)
    #     if not isinstance(_peeled, ir.IrIndex):
    #         return src
    #     # Bug #299: a user mirror-accessor subscript (MUTABLE REFERENCE T → raw `T*`)
    #     # derefs to its value before the opaque pack.
    #     if sq.is_mirror_ref_index(_peeled, self.u):
    #         return f"(*{src})"
    #     t = getattr(_peeled, "type", None)
    #     if t is None or getattr(t, "kind", None) is not TypeKind.PRIMITIVE:
    #         return src
    #     out = f"static_cast<{self._ty(t)}>({src})"
    #     if isinstance(a, ir.IrCoerce):
    #         out = self._coerce_cast_text(a, out)
    #     return out
    #
    # def _emit_format_call(self, e) -> str:
    #     """`str.format(args)` → bare `_ev_unique<String>(...)` with the variadic
    #     args _opq_pack'd; Formatter()-routed when _needs_formatter (which converts
    #     value-class/class args per-arg, _format_conv_arg), else a direct
    #     `template->format(...)`. emit/emitter.py:3194/3305."""
    #     recv = self.emit_expr(e.recv)
    #     name = nm.cpp_method_name(e.callee.name)
    #     if self._needs_formatter(e):
    #         # Borrow-ABI: `Formatter().format(String* template, opaque args)` takes
    #         # the template String as a `T*` borrow since the flip — the receiver
    #         # (the format string) is an ARGUMENT here, so route it through the borrow
    #         # adapter (a handle / literal -> `.get()`), unlike the direct-method form
    #         # below where it is the receiver.
    #         tmpl = self._emit_borrow_arg(e.recv)
    #         # `Formatter.format(REFERENCE String tmpl, REFERENCE opaque[] args)`:
    #         # the pack is a read-only borrow, `const EvArray<_Opaque>*`, and the
    #         # pack is a temporary. `_ev_ref_of(const T&)` lends its address, which
    #         # lives to the end of this full-expression — the whole format call.
    #         pack = "_ev_ref_of(_opq_pack(" + ", ".join(
    #             self._decay_index_proxy(a, self._format_conv_arg(a)) for a in e.args) + "))"
    #         return f"_ev_unique<String>(Formatter().format({tmpl}, {pack}))"
    #     pack = "_opq_pack(" + ", ".join(
    #         self._decay_index_proxy(a, self._emit_call_arg(a)) for a in e.args) + ")"
    #     return f"_ev_unique<String>({recv}->{name}({pack}))"
    def _is_string(self, e) -> bool:
        t = getattr(e, "type", None)
        return self._is_string_type(t)

    def _is_string_type(self, t) -> bool:
        """A bare (non-array, non-wrapper) `String` type — the by-value
        `_ev_unique<String>` param/value shape, distinct from `String[]`."""
        return (
            t is not None
            and not t.is_wrapper
            and t.kind is TypeKind.CLASS
            and t.decl is not None
            and t.decl.name == "String"
        )
