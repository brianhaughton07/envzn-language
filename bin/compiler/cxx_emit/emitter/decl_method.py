# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/decl_method.py — DeclMethodMixin — method emit, return type, parameters.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common.resolved_type import ResolvedType, TypeKind, RefShape
from compiler.evir import nodes as ir
from compiler.evir import shape_queries as sq
from compiler.cxx_emit import type_lowering as tl
from compiler.cxx_emit import names as nm
from compiler.cxx_emit.emitter import dispatch


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class DeclMethodMixin(_MixinBase):
    def _outofline_qual(self, owner: "ir.IrClass | ir.IrNamespace") -> str:
        """Does:    gives the class-name qualifier for an out-of-line member definition or a free
                 function's `self` type.
        When:    emit_method, _nested_type_names, decl_init (emit_init_chain,
                 emit_cleanup_chain, emit_init) and decl_class.emit_class.
        Expects: owner: an IrClass or IrNamespace.
        Returns: `_Name` for a SINGLETON class, which is emitted as `_Name` while a global `Name`
                 instance aliases it; the bare name otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        n = owner.id.name
        return f"_{n}" if getattr(owner, "is_singleton", False) else n

    def _frame_guard(self, where: str, span) -> str:
        """Does:    gives the II.M.a STACKTRACE line that pushes a shadow-stack frame for the body
                 it opens and pops it on every exit (RAII: early RETURN and unwind alike).
        When:    emit_method; decl_init's emit_init, _emit_init_link and emit_cleanup_chain;
                 decl_class.emit_class for a destructor. Methods, INITs, CLEANUPs and conversion
                 operators open with it; lambdas do not, since their body
                 runs inside a frame already pushed.
        Expects: where: the frame's name (`Class.method`, `Class.INIT`, `Class.CLEANUP`,
                 `Host.INTO T`). span: the declaration's span, or for a CLEANUP, which has no
                 declaration node, its first statement's.
        Returns: a newline and the `ENVZN::_ev_frame_guard` declaration, carrying the name, the file
                 relative to the module's source directory and the line; "" without `-debug`,
                 so default builds stay byte-identical.
        Mutates: nothing of its own; _frame_file caches the source base on first use.
        Fails:   "" without `-debug`.
        Errors:  never.
        """
        if not self._debug_stmts_active():
            return ""
        src = self._frame_file(span.file or self.ir.target.source_file or "")
        return f'\n        ENVZN::_ev_frame_guard __ev_frame{{"{where}", "{src}", {span.line}}};'

    def _frame_file(self, path: str) -> str:
        """Does:    makes a frame's file relative to the module's source directory, so a binary's
                 STACKTRACE never prints the build machine's absolute path.
        When:    _frame_guard.
        Expects: path: the span's file, the target's source file, or "".
        Returns: "<source>" for ""; a relative path unchanged; an absolute one relative to the
                 base (the common ancestor of every root declaration's directory, the base the
                 SNAPSHOT header and the `.evir`'s spans use); its basename when there is no base
                 or no relative path exists.
        Mutates: self: caches the base in `_frame_src_base` on the first absolute path.
        Fails:   falls back to the basename, as above.
        Errors:  never; a ValueError from os.path is caught.
        """
        import os

        if not path:
            return "<source>"
        if not os.path.isabs(path):
            return path
        base = getattr(self, "_frame_src_base", None)
        if base is None:
            decls: tuple = (
                *self.ir.root.classes,
                *self.ir.root.namespaces,
                *self.ir.root.conversions,
            )
            files = {
                sp.file for d in decls if (sp := getattr(d, "span", None)) is not None and sp.file
            }
            try:
                base = os.path.commonpath([os.path.dirname(f) for f in files]) if files else ""
            except ValueError:
                base = ""
            self._frame_src_base = base
        if base:
            try:
                return os.path.relpath(path, base)
            except ValueError:
                pass
        return os.path.basename(path)

    def emit_method(
        self,
        m: ir.IrMethod,
        owner: "ir.IrClass | ir.IrNamespace",
        *,
        free_fn: bool = False,
        decl_only: bool = False,
        out_of_line: bool = False,
        form: str | None = None,
        as_class: "ir.IrClass | None" = None,
        fn_name: "str | None" = None,
        frame_name: "str | None" = None,
    ) -> str:
        """Does:    emits one method in the form the caller asks for: an in-class declaration, a
                 free-function prototype, an in-class body, an out-of-line definition, or a
                 NAMESPACE or CONVERSIONS free function.
        When:    decl_class (_method_decls, _method_defs and the in-class path), with
                 `form="const"` and `form="mut"` for a mirror accessor; decl_namespace for a
                 namespace's declarations and definitions; decl_conversions.emit_conversions
                 for a host's helpers and operators.
        Expects: m: the IrMethod. owner: its IrClass or IrNamespace. free_fn: a NAMESPACE method,
                 emitted as a free `inline` function with no const, class scope or override.
                 decl_only: the signature and `;` only. out_of_line: the namespace-scope
                 definition. form: for a mirror (borrow-propagating) accessor, "const" emits
                 `const T* f() const` and "mut" emits `T* f()` over the same body. as_class:
                 emit `m`, declared by `owner`, as the function of the concrete class that holds
                 it: `_self` is an `as_class*`, the function is
                 named for it and self-calls bind through it, while the body, its return type
                 and its `-debug` frame name stay `owner`'s (X28). fn_name: overrides the
                 function's name (a SUPER helper). frame_name: the STACKTRACE frame's name when
                 it is not `Class.method` (a conversion operator's `Host.INTO T`).
        Returns: the C++ text, preceded by the dispatch entry when the method is dispatched. ""
                 for an abstract method of a class whose methods are free functions, and for a
                 declaration of such a class's method, whose prototype goes to
                 `_pending_fn_protos` instead. A multi- or pipe-return method returns an
                 `_EvTuple` of its slots, pre-declared in the prologue; a single named return
                 pre-declares its slot local; a method-level generic is a C++ template.
        Mutates: self: sets the per-method state (`_cur_owner`, `_cur_slots`, the return-shape
                 flags, `_cur_move_params`, the parameter and local registries,
                 `_cur_in_mirror_body`); appends prototypes to `_pending_fn_protos` and owed
                 dispatcher declarations to `_pending_dispatch_decls`; while an out-of-line free
                 function's body emits, sets `_free_self`, `_cur_class` and `_cur_body_owner`,
                 restored afterwards, also on an exception.
        Fails:   never.
        Errors:  NotImplementedError for an AUTO method other than `clone` and for a pipe return
                 with no extra returns; NotImplementedError from _narrowed_return_type for a
                 parametric covariant return. AssertionError when a dispatched method has a
                 variadic parameter or a non-class owner: a compiler bug, never a user error. An
                 exception from a body's lowering propagates.

        No method is `virtual`, so none is `override` or `final`
        either; a call the object's class decides goes through a dispatcher (dispatch.py). A
        dispatched method's name becomes its ENTRY and its body is `_ev_<name>`: in a FINAL class
        the entry calls the body, otherwise the class method's dispatcher, which the executable
        defines over the class's subclasses. A class whose methods are free functions
        keeps no method member; its out-of-line definition is a free function whose
        first parameter is `self`, `const Self*` for a METHOD and `Self*` for a MODIFY
        METHOD or a mirror's mutable form, the two mirror forms overloaded on `self`'s constness.
        A C++ template and a SINGLETON keep their members until their own items (C16, S1). A
        C++-keyword method name is mangled at the declaration too (`delete` -> `delete_`), as the
        call sites are. Under `-debug` the body opens with the II.M.a frame guard; V1's
        frame line is the method declaration's.
        """
        # frame_name: the STACKTRACE frame's name when it is not `Class.method` — a
        # conversion operator's `Host.INTO T` (decl_conversions.emit_conversions).
        # as_class: emit `m` — declared by `owner` — as the function
        # of concrete class `as_class` that holds it (re-emission): `_self` is
        # an `as_class*`, the function is named for `as_class`, and self-calls bind
        # through it; the body, its return type and its `-debug` frame name stay
        # `owner`'s (X28). fn_name overrides the function's name (a SUPER helper).
        # free_fn: a NAMESPACE method emits as a free `inline` function (no
        # const/override/final, no class scope). decl_only: just the signature +
        # `;` (the leading forward-declaration block inside the namespace).
        # form: for a mirror (borrow-propagating) accessor, "const" emits
        # `const T* f() const` and "mut" emits `T* f()` — same body, the C++
        # const-ness of `this` drives _ev_ref_of's const/non-const overload.
        self._cur_owner = owner  # implicit-self inline resolves against this
        if m.is_auto and m.name != "clone":
            raise NotImplementedError("non-clone AUTO method: later")
        self._cur_slots = None
        # Mirror two-form: re-lower the success slot at the requested shape.
        # For a pipe-XOR `RETURNS (MUTABLE REFERENCE V value | STATUS s)` the const
        # form's slot 0 is `const V*`, the mut form's is `V*` — the rest of the
        # tuple (the STATUS) is unchanged. Body-side `=@` ref-locals deduce via
        # `auto*` (see stmt_assign), so the body text stays identical across forms.
        _slot0_type = m.return_type
        if form is not None and _slot0_type is not None and _slot0_type.kind is TypeKind.REFERENCE:
            import dataclasses as _dc

            _slot0_type = _dc.replace(
                _slot0_type, ref_shape=(RefShape.IMMUT if form == "const" else RefShape.MUTABLE)
            )
        if m.extra_returns:
            # multi/pipe-return → `_EvTuple<value-slot(s)…, status>`. Slots =
            # [return_name:return_type] + extra_returns; each gets a default-init
            # local in the prologue; RETURN assembles them into make_tuple. (The
            # pipe `|` vs multi `,` distinction is caller-side; the producer emit
            # is identical.)
            slots = [(m.return_name, _slot0_type, _slot0_type.kind is TypeKind.REFERENCE)]
            for p in m.extra_returns:
                slots.append((p.name, p.type, p.ref_shape is not RefShape.NONE))
            # A REFERENCE slot lowers to a raw pointer (`const Payload*`) via _ty;
            # the prologue default-inits it and make_tuple returns it directly (no
            # std::move — REFERENCE isn't a move-only kind).
            self._cur_slots = slots
            ret = "_EvTuple<" + ", ".join(self._ty(t) for _, t, _ in slots) + ">"
            self._cur_ret_class_shaped = False
            self._cur_ret_reference = False
            self._cur_ret_narrowed_type = None
        else:
            if m.is_pipe_return:
                raise NotImplementedError("pipe-return without extra_returns: later")
            ret = self._return_type(m, owner)
            if (
                form is not None
                and m.return_type is not None
                and m.return_type.kind is TypeKind.REFERENCE
            ):
                # Mirror form: re-lower the (MUTABLE-ceiling) reference return at
                # the requested shape — IMMUT → `const T*`, MUTABLE → `T*`.
                import dataclasses as _dc

                _shape = RefShape.IMMUT if form == "const" else RefShape.MUTABLE
                ret = self._ty(_dc.replace(m.return_type, ref_shape=_shape))
            self._cur_ret_class_shaped = sq.is_class_shaped(m.return_type)
            # The covariant-narrowed concrete return type, so a
            # class-shaped RETURN wraps its value to match the (possibly narrowed)
            # signature rather than the value's own declared interface type.
            self._cur_ret_narrowed_type = (
                self._narrowed_return_type(m, owner) if self._cur_ret_class_shaped else None
            )
            # RETURNS REFERENCE T (single-position) — build_ir's reference-source
            # pass wraps the RETURN's referent in the transition node (`IrRefOf` etc.
            # for a parametric-T self-field). The reference shape rides the return_type's
            # REFERENCE kind
            # (lowered to a raw pointer by _ty); ref_return_positions is the signal.
            self._cur_ret_reference = (
                m.return_type is not None and m.return_type.kind is TypeKind.REFERENCE
            ) or bool(m.ref_return_positions and m.ref_return_positions[0])
        self._cur_move_params = self._move_param_names(m.params)
        self._cur_ref_var_names = set()
        self._cur_const_tables: set[str] = set()  # CONSTANT T[] locals: C arrays of their cells
        self._cur_ref_locals: set[str] = (
            set()
        )  # `=@`-bound reference LOCALS (raw T*) — deref `(*m)` on a value write
        self._cur_const_ref_params: set[str] = set()
        self._cur_borrowed_class_params = set()
        # Inside a mirror form's body, `=@` ref-locals emit as `auto*` so they
        # deduce const-ness per form (`const T*` in the const form, `T*` in the
        # mut form) — keeping the body text identical across the two emitted forms.
        self._cur_in_mirror_body = form is not None
        params = ", ".join(self._param(p) for p in m.params)
        # suffix order — `{const}{override}{final}`.
        # A free function (NAMESPACE method) takes none of those, and an `inline`
        # prefix instead.
        if form == "const":
            const_kw = " const"  # mirror const form: `const T* f() const`
        elif form == "mut":
            const_kw = ""  # mirror mutable form: `T* f()`
        else:
            const_kw = "" if (m.is_modify or free_fn) else " const"
        # No method is `virtual`, so none is
        # `override` or `final` either (both are virtual-only in C++). A call the
        # object's class decides goes through a dispatcher (dispatch.py).
        override_kw = ""
        final_kw = ""
        inline_kw = "inline " if free_fn else ""
        virtual_kw = ""
        dispatched = not free_fn and dispatch.is_dispatched(m, owner)
        # A class whose methods are free functions keeps no method member —
        # no entry, no forwarder, no `_ev_<m>` body (worklist C12). A C++ template
        # and a SINGLETON keep theirs until their own items (C16, S1).
        freed = isinstance(owner, ir.IrClass) and not free_fn and not owner.type_params
        # Mangle a C++-keyword method name (`delete` → `delete_`) at the DECL too,
        # matching the call sites (which already route through cpp_method_name) — an
        # unmangled `delete()` decl is a clang keyword error AND mismatches the
        # mangled call. See names.cpp_method_name.
        name = nm.cpp_method_name(m.name)
        entry = ""
        if dispatched:
            # `name` becomes the ENTRY and the body is `_ev_<name>`. In a FINAL class
            # the entry calls the body; otherwise it calls the class method's
            # dispatcher, which the executable defines over the class's subclasses.
            assert not any(getattr(p, "variadic", False) for p in m.params), m.name
            form_tag = {"const": "c", "mut": "m"}.get(form or "")
            dname = None
            assert isinstance(owner, ir.IrClass)  # is_dispatched holds only for a class
            if not owner.is_final:
                dname = dispatch.dispatcher_name(
                    dispatch.owner_symbol(owner), m.name, dispatch.method_sym(m, owner), form_tag
                )
            args = [p.name for p in m.params]
            if freed:
                if decl_only and dname is not None and (as_class is None or as_class is owner):
                    self._owe_dispatch_decl(
                        dname, ret, const_kw, [self._param_type(p) for p in m.params]
                    )
            elif out_of_line:
                entry = self._dispatch_entry_def(
                    qual=self._outofline_qual(owner),
                    ret=ret,
                    name_cpp=name,
                    params=params,
                    const_kw=const_kw,
                    args=args,
                    dname=dname,
                )
            else:
                if dname is not None:
                    self._owe_dispatch_decl(
                        dname, ret, const_kw, [self._param_type(p) for p in m.params]
                    )
                entry = (
                    f"    {ret} {name}({params}){const_kw};"
                    if decl_only
                    else self._dispatch_entry(
                        ret=ret,
                        name_cpp=name,
                        params=params,
                        const_kw=const_kw,
                        args=args,
                        dname=dname,
                    )
                )
            if not freed:
                name = dispatch.body_name(name)
        # 3C.0: a method-level generic emits a C++ member/free template.
        # Monomorphization is clang's job — the call site already carries the
        # bound type args (IrCall.type_args), so each instantiation is direct.
        # One template head, read by the in-class signature, the free-function
        # prototype and the out-of-line definition alike; "" for a non-generic method.
        tmpl_head = ""
        if m.type_params:
            _tp = ", ".join(f"class {t}" for t in m.type_params)
            tmpl_head = f"template <{_tp}>\n"
        tmpl_kw = f"    {tmpl_head}" if tmpl_head else ""
        sig = f"{tmpl_kw}    {inline_kw}{virtual_kw}{ret} {name}({params}){const_kw}{override_kw}{final_kw}"
        if m.is_abstract:
            # ABSTRACT METHOD → the entry alone: no body, and no out-of-line
            # definition (each concrete subclass provides one, reached through the
            # dispatcher).
            return "" if freed else entry
        if decl_only:
            if isinstance(owner, ir.IrClass) and not owner.type_params:
                # The free function's prototype, placed after the class
                # (decl_class), so any body can call it before its definition.
                _host = as_class or owner
                _q = self._outofline_qual(_host)
                _fn = fn_name or dispatch.function_name(dispatch.owner_symbol(_host), m)
                _self_t = f"{_q}*" if const_kw == "" else f"const {_q}*"
                _tmpl = tmpl_head
                _nested = self._nested_type_names(_host)
                self._pending_fn_protos.append(
                    f"{_tmpl}{self._qualify_nested(ret, _nested)} {_fn}({_self_t} _self"
                    + (f", {self._qualify_nested(params, _nested)}" if params else "")
                    + ");"
                )
                return ""
            return (entry + "\n" if entry else "") + sig + ";"
        forwarder = ""
        _saved_cls = self._cur_class
        if out_of_line:
            # Out-of-line DEFINITION at namespace scope (the out-of-line-bodies
            # cutover). `inline {ret} {Class}::{name}(params){const} { body }`:
            # qualify the name, drop `override`/`final` (illegal out-of-line),
            # keep `const` and any method-level template prefix, force `inline`
            # (header ODR). The body machinery below is reused verbatim.
            ool_tmpl = tmpl_head
            head = (
                f"{ool_tmpl}{self._definition_kw()}{ret} {self._outofline_qual(owner)}::"
                f"{name}({params}){const_kw} {{"
            )
            if isinstance(owner, ir.IrClass) and not owner.type_params:
                # A class method is a free function whose first
                # parameter is `self`: `const Self*` for
                # a METHOD, `Self*` for a MODIFY METHOD and a mirror's mutable form.
                # The member keeps its name and forwards to it, until every call
                # site calls the function itself.
                host = as_class or owner
                qual = self._outofline_qual(host)
                # A mirror accessor's two forms are one name, overloaded on `self`'s
                # constness, so a call takes the form its receiver allows (C++
                # resolved the member pair the same way; LLVM needs one).
                fn = fn_name or dispatch.function_name(dispatch.owner_symbol(host), m)
                self_t = f"{qual}*" if const_kw == "" else f"const {qual}*"
                targs = ("<" + ", ".join(m.type_params) + ">") if m.type_params else ""
                fwd_args = ", ".join(
                    f"static_cast<decltype({p.name})&&>({p.name})" for p in m.params
                )
                del targs, fwd_args
                _nested = self._nested_type_names(host)
                _kw = self._library_kw(m.body, template=self._is_template_method(m))
                head = (
                    f"{ool_tmpl}{_kw}"
                    f"{self._qualify_nested(ret, _nested)} {fn}({self_t} _self"
                    + (f", {self._qualify_nested(params, _nested)}" if params else "")
                    + ") {"
                )
                if _nested:
                    head += "".join(f"\n        using {n} = {q}::{n};" for n, q in _nested)
                self._free_self = True
                self._cur_class = host
                self._cur_body_owner = owner
        else:
            head = sig + " {"
        prologue = ""
        if self._cur_slots is not None:
            prologue = "\n" + "\n".join(
                f"        {self._ty(t)} {nm}{{}};" for nm, t, _ in self._cur_slots
            )
        elif m.return_name and not m.extra_returns and not m.is_pipe_return:
            # Single NAMED return (`RETURNS (int32 r)`) pre-declares the slot
            # local before the body. REFERENCE / value →
            # `{ret} r{};`; a class-typed slot → `_ev_unique<Class> r;` (no init,
            # covariant interface→self rewrite mirrors the signature).
            if self._cur_ret_class_shaped and not self._cur_ret_reference:
                rt = m.return_type
                name_t = rt
                if (
                    rt.kind is TypeKind.INTERFACE
                    and not getattr(owner, "is_hidden", False)
                    and self._owner_implements(owner, rt.nominal.name)
                    and not getattr(owner, "type_params", ())
                ):
                    name_t = ResolvedType(TypeKind.CLASS, owner.id)
                prologue = (
                    f"\n        _ev_unique<{tl.lower_class_name(name_t, self.u)}> {m.return_name};"
                )
            else:
                prologue = f"\n        {ret} {m.return_name}{{}};"
        # II.M.a STACKTRACE: under `-debug`, push a shadow-stack frame for the
        # duration of this method body. RAII (`_ev_frame_guard`) pops on every
        # exit (early RETURN or exception unwind), so no RETURN-site changes are
        # needed. Absent without `-debug`, so default / `-prod` stay byte-
        # identical. V1: the frame line is the method-declaration line (the
        # call-site refinement is reserved).
        guard = self._frame_guard(frame_name or f"{owner.id.name}.{m.name}", m.span)
        try:
            body = self._emit_body(m.body, 8)
        finally:
            if self._free_self:
                self._cur_class = _saved_cls
                self._cur_body_owner = None
            self._free_self = False
        return (
            (entry + "\n" if entry else "")
            + head
            + prologue
            + guard
            + ("\n" + body if body else "")
            + "\n    }"
            + forwarder
        )

    def _nested_type_names(self, owner) -> list:
        """Does:    lists the nested ENUM and STRUCT names of `owner` and its ancestors, nearest
                 first: a member body reached them through class scope, and a free function must
                 name them through the class.
        When:    emit_method, for a free function's prototype and its out-of-line definition.
        Expects: owner: an IrClass.
        Returns: (name, qualifier) pairs, the first class to declare a name winning; empty when
                 there are none.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        out: list = []
        seen: set = set()
        c = owner
        while c is not None and self._qual(c) not in seen:
            seen.add(self._qual(c))
            for nt in getattr(c, "nested_types", ()) or ():
                if nt.id.name not in {n for n, _ in out}:
                    out.append((nt.id.name, self._outofline_qual(c)))
            c = self._parent_node(c)
        return out

    def _qualify_nested(self, text: str, nested: list) -> str:
        """Does:    qualifies each bare nested type name in `text` with its class.
        When:    emit_method, on a free function's return type and parameter list.
        Expects: text: C++ text. nested: the (name, qualifier) pairs from _nested_type_names.
        Returns: the text with each whole-word name not already preceded by `:` or a word
                 character rewritten to `qualifier::name`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        import re as _re

        for n, q in nested:
            text = _re.sub(rf"(?<![:\w]){_re.escape(n)}\b", f"{q}::{n}", text)
        return text

    def _narrowed_return_type(
        self, m: "ir.IrMethod | ir.IrMethodSig", owner: "ir.IrClass | ir.IrNamespace"
    ):
        """Does:    gives a method's covariant-narrowed return type: a class-shaped INTERFACE
                 return that the (non-hidden) owner implements narrows to the owner's OWN class,
                 so an override emits `Self*` over `Iface*`.
        When:    emit_method, which records it for _s_IrReturn as `_cur_ret_narrowed_type`, and
                 _return_type, for the signature.
        Expects: m: an IrMethod or IrMethodSig. owner: its IrClass or IrNamespace.
        Returns: a ResolvedType for the owner's class when it narrows; the declared return type
                 (possibly None) otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  NotImplementedError for a parametric owner that would narrow (not built yet).

        The single source of truth for the signature and the RETURN value: the
        return-value wrap must follow the narrowed signature, else
        `_ev_unique<Iface>(...).release()` gives an `Iface*` that clashes with the `Self*` return
        type. Only a direct IMPLEMENTS counts (_owner_implements).
        """
        rt = m.return_type
        if (
            rt is not None
            and sq.is_class_shaped(rt)
            and rt.kind is TypeKind.INTERFACE
            and not getattr(owner, "is_hidden", False)
            and self._owner_implements(owner, rt.nominal.name)
        ):
            # covariance: emit the owner's OWN class so `Self*` overrides `Iface*`.
            if getattr(owner, "type_params", ()):
                raise NotImplementedError("parametric covariant return: later")
            return ResolvedType(TypeKind.CLASS, owner.id)
        return rt

    def _return_type(
        self, m: "ir.IrMethod | ir.IrMethodSig", owner: "ir.IrClass | ir.IrNamespace"
    ) -> str:
        """Does:    lowers a method's return type for its signature.
        When:    emit_method; decl_class._clone_hook; decl_interface_enum._interface_forms.
        Expects: m: an IrMethod or IrMethodSig. owner: its IrClass or IrNamespace.
        Returns: "void" for no return type or VOID; `<class>*` for a class-shaped type, using the
                 covariant-narrowed type; the lowered storage type otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; NotImplementedError from _narrowed_return_type propagates.
        """
        rt = m.return_type
        if rt is None or rt.kind is TypeKind.VOID:
            return "void"
        if sq.is_class_shaped(rt):
            # covariant narrowing (interface→own class) is in _narrowed_return_type,
            # the single source of truth shared with _s_IrReturn.
            name_t = self._narrowed_return_type(m, owner)
            return f"{tl.lower_class_name(name_t, self.u)}*"
        return self._ty(rt)

    def _param(self, p: ir.IrParam) -> str:
        """Does:    lowers one METHOD parameter and registers how the body must treat it.
        When:    emit_method; decl_init._init_param, for a parameter with no INIT-specific
                 form; dispatch._param_type; decl_interface_enum.emit_interface.
        Expects: p: the IrParam.
        Returns: the parameter's C++ declaration.
        Mutates: self: adds the name to `_cur_borrowed_class_params` for a bare type-parameter
                 parameter (`_ev_borrow_t<K>`, so a `DUPLICATE key` clones through the
                 borrow, the single intended copy inside every `*Copy` method) and for a plain,
                 non-owning heap-class parameter (`const _ev_unique<T>&`: forwarding it into a
                 by-value collection slot clones rather than moves); to `_cur_ref_var_names`
                 for a `const T&` parameter, whose members are reached with `.`, not `->`.
        Fails:   never.
        Errors:  none of its own; an exception from type lowering propagates.
        """
        decl, is_ref_var = tl.lower_param(p, self.u)
        # A bare type-param param now lowers to `_ev_borrow_t<K>`, i.e. a
        # BORROW. Register it so the body treats it as borrowed rather than owned:
        # a `DUPLICATE key` on it must clone THROUGH the borrow
        # (`_ev_duplicate_borrow<K>`), which is the single intended copy inside
        # every `*Copy` method.
        if decl.startswith("_ev_borrow_t<"):
            self._cur_borrowed_class_params.add(p.name)
            return decl
        # A `const T&` heap-class param is a value reference: its members are
        # reached with `.` not `->`. Track the name so _recv_form picks `.`.
        if is_ref_var:
            self._cur_ref_var_names.add(p.name)
        elif (
            p.type is not None
            and p.type.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
            and not p.type.is_wrapper
            and p.ref_shape is RefShape.NONE
            and not getattr(p, "owns", False)
            and not p.is_load
            and not p.variadic
        ):
            # A heap-class const-ref borrow (`const _ev_unique<T>& p`): the caller
            # only borrows it, so forwarding it into a by-value collection slot
            # clones rather than moves.
            self._cur_borrowed_class_params.add(p.name)
        return decl

    def _owner_implements(self, owner: "ir.IrClass | ir.IrNamespace", iface_name: str) -> bool:
        """Does:    tests whether `owner` directly IMPLEMENTS the named interface.
        When:    emit_method, for a named class-shaped return slot, and _narrowed_return_type.
        Expects: owner: an IrClass or IrNamespace. iface_name: the interface's name.
        Returns: True for a direct IMPLEMENTS; False otherwise, always for an IrNamespace (free
                 functions implement nothing, so there is no covariance).
        Mutates: nothing.
        Fails:   False for an interface reached only through the EXTENDS chain; that walk is
                 deferred as rare.
        Errors:  never.
        """
        # direct IMPLEMENTS (the EXTENDS-chain walk is deferred — rare). An
        # IrNamespace owner (free functions) implements nothing → no covariance.
        return any(i.name == iface_name for i in getattr(owner, "implements", ()))
