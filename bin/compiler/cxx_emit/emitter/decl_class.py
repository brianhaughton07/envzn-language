# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/decl_class.py — DeclClassMixin — class declaration emit (fields, header, parent base).
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.cxx_emit import names as nm
from compiler.common import primitives
from compiler.cxx_emit.type_lowering import is_lazy_always_present
from compiler.common.resolved_type import Adjective, TypeKind, RefShape
from compiler.evir import nodes as ir
from compiler.evir.flatten import has_free_functions
from compiler.evir.lens import is_tagged_class
from compiler.cxx_emit import type_lowering as tl
from compiler.cxx_emit.emitter.decl_init import cleanup_name
from compiler.cxx_emit.emitter import dispatch


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


def _c_str(text: str) -> str:
    """Does:    escapes text for a C string literal: each backslash and double quote gets a
             backslash.
    When:    DeclClassMixin.ev_type_descriptor (the symbol and display names), and
             shell's IrEmitter._s_IrReportUncaught.
    Expects: text: any string.
    Returns: the escaped text, without surrounding quotes.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return text.replace("\\", "\\\\").replace('"', '\\"')


class DeclClassMixin(_MixinBase):
    _MUTABLE_CXX = frozenset({"_cxxmutex", "_cxxcondvar", "_cxxatomic"})

    # ── declaration emitters ─────────────────────────────────────────────────
    def emit_class(self, c: ir.IrClass) -> str:
        """Does:    emits a class's C++ declaration: the dispatcher declarations it owes, its
                 head, its EvType descriptor and tag, its constants and fields (one flat,
                 base-first struct for a non-generic class), its member declarations, its
                 operator bridges and synthesized copy members, and its `ev_clone` /
                 `ev_size` hooks; and collects its out-of-line definitions for the caller.
        When:    shell's IrEmitter._emit_decls for a module's classes, kernel_emit's
                 _render_kernel_header for a kernel header, and instances.py for each template
                 instance.
        Expects: c: an IrClass, never a NAMESPACE (its own node, DeclNamespaceMixin).
        Returns: the declaration text, preceded by any forward declaration, prototypes and
                 hook declarations that must come ahead of the class.
        Mutates: sets the current-class context (_cur_class_tparams, _cur_class,
                 _cur_flat_fields, _cur_field_renames); resets _pending_dispatch_decls,
                 _pending_fn_protos and _pending_class_template_defs and consumes the first
                 two; leaves the non-empty out-of-line definitions in _pending_class_defs,
                 which the caller reads after the class.
        Fails:   never.
        Errors:  none of its own; an error emitting a member, field or definition
                 propagates.

        A SINGLETON emits its bare `class Name` body here; the `_Name` rename and the
        `inline _Name Name;` instance are applied by the caller. A class with no type
        parameters has no constructor: CREATE allocates it and runs its INIT
        chain (decl_init.emit_init_chain), and its one member is a destructor that runs
        the CLEANUP chain, when it has one. A VALUE CLASS keeps one-line constructors
        that call its INIT (X27). Every method body is a free function defined out of
        line; only a template class keeps its members inline (template members
        instantiate lazily).

        Field visibility is the field's own property, and every
        section lowers to `public:`: PRIVATE and INTERNAL are enforced by the ANALYZER
        (E6009, E6088, E6034), not by the C++ decoration. `protected:` does not fit
        INTERNAL: INTERNAL is module-scoped, `protected:` subclass-scoped. `private:` for
        PRIVATE fields would turn missed analyzer checks into clang errors.
        """
        # NAMESPACE is its own node (IrNamespace) emitted via DeclNamespaceMixin —
        # it never reaches emit_class.
        # SINGLETON emits its bare `class Name` body here; the `_Name` rename +
        # `inline _Name Name;` instance are applied by the orchestration that
        # calls emit_class (_emit_decls for modules, emit_kernel_artifact for the
        # kernel). An ABSTRACT CLASS emits like any class: its ABSTRACT methods
        # have an entry and no body (emit_method); the analyzer refuses a CREATE of
        # it.
        self._cur_class_tparams = tuple(c.type_params)
        self._cur_class = c
        # An object class states each field's default (no constructor).
        self._cur_flat_fields = not c.type_params
        # Field/method same-name collision: C++ rejects a class with both a data
        # member `X` and a member function `X()` ("redefinition of 'X' as a
        # different kind of symbol"), so the colliding field's C++ name is renamed
        # to `_X` while the Envzn field name + the `X()` method stay as written
        # (ByteBuffer.data, ByteBufferView/StringView.length). Self-field access
        # only — fields are PRIVATE so cross-class renamed access does not occur.
        self._cur_field_renames = self._all_field_renames.get(c.id.name, {})
        # Field visibility buckets: only PRIVATE fields go to
        # a trailing `private:` section; public + INTERNAL fields stay up top. A
        # FINAL class routes everything to `public:` (for inlining).
        non_const = [f for f in c.fields if not f.is_constant]
        # A class is ONE struct — the tag at word 0, then the
        # whole EXTENDS chain's fields, base-first and in one section, so every
        # descendant puts a parent's field at the parent's offset. No C++ base.
        flat = not c.type_params
        if flat:
            from compiler.evir.flatten import flat_plan

            non_const = [
                f for _o, f in flat_plan(c, self._flat_world()).fields if not f.is_constant
            ]
        constants = [f for f in c.fields if f.is_constant]
        # FIELD VISIBILITY IS THE FIELD'S OWN PROPERTY.
        # Each IrField already carries its modifiers (`is_private`, `is_internal`,
        # `is_constant`, `is_strong_smr`); the emitter READS them and lowers, and
        # makes no visibility policy of its own. Before this, `is_internal` was
        # never consulted at all — an INTERNAL field fell through to `public:`
        # because it merely wasn't private — and the private group's specifier was
        # decided by `c.is_final` rather than by the fields (see the trailing
        # section below). Both are decisions the analyzer had already made.
        public_f = [
            f for f in non_const if not f.is_private and not getattr(f, "is_internal", False)
        ]
        internal_f = [f for f in non_const if getattr(f, "is_internal", False) and not f.is_private]
        private_f = [f for f in non_const if f.is_private]
        # Dispatcher declarations this class's entries owe (dispatch.py), placed
        # before the class by the return below.
        self._pending_dispatch_decls = []
        self._pending_fn_protos: list = []
        lines = [self._class_header(c)]
        # Borrow ABI: a borrow is `const T*` by DEFAULT. A VALUE CLASS is
        # the exception — it borrows as `const T&` — so it carries a marker that
        # `_ev_borrow_t<T>` (EV_handles.hpp) keys on. The marker flags the
        # exception, never the rule, so a heap class added later gets the correct
        # pointer shape without anyone remembering to annotate it.
        if getattr(c, "is_value_class", False):
            lines.append("public:")
            lines.append("    using _ev_borrows_by_ref = void;")
        # PRIVATE nested ENUM/STRUCT decls render in a leading section (FINAL →
        # public: so inlined bodies reach them; else private:), indented +4, BEFORE
        # the regular public: section.
        if c.nested_types:
            # Every section is `public:`. A free function (a method's
            # lowered body) reaches what it reaches as C does; access is the
            # analyzer's alone (E6009 / E6088 / E6034).
            lines.append("public:")
            for nt in c.nested_types:
                emit = (
                    self.emit_enum(nt)
                    if isinstance(nt, ir.IrEnum)
                    else self.emit_struct(nt, is_class_nested=True)
                )
                for nl in emit.splitlines():
                    lines.append("    " + nl if nl else "")
        lines.append("public:")
        # The class's own Identity record, for its descriptor: declared
        # here, defined with the out-of-line definitions, where Identity is complete.
        if c.identity is not None:
            lines.append("    static const void* _ev_identity_of();")
        # The EvType descriptor, from the stamped facts.
        lines.extend(
            self.ev_type_descriptor(c, self.base_init_name(c) if c.extends_resolved else None)
        )
        # A ROOT tagged class's first data member: the concrete class's descriptor,
        # stamped by make_ev_unique / make_ev_shared (EV_handles.hpp). A subclass
        # inherits it. A value class carries it too.
        if (
            (flat or not c.extends_resolved)
            and c.type_hash is not None
            and (not c.is_value_class or is_tagged_class(c))
        ):
            # A SINGLETON is never built by make_ev_unique (`inline _X X;`), and a
            # value class is a leaf (E1132) built in place, so each carries its own
            # class from construction, and a copy carries it along.
            own = c.is_singleton or c.is_value_class
            init = f"&{self._outofline_qual(c)}::_ev_type" if own else "nullptr"
            lines.append(f"    const ::EvType* _classname = {init};")
        # A SHARED object is dropped in place and freed at obj − 8 (`_ev_drop_exact`).
        if not c.type_params and not c.is_value_class:
            lines.append(
                "    using _ev_flat_init = void;   // built by `_ev_init` (EV_handles.hpp make_ev_unique)"
            )
        if getattr(c, "is_shared", False):
            lines.append(
                f"    using _ev_shared_self = {self._outofline_qual(c)};   "
                f"// a SHARED class (EV_handles.hpp `_ev_drop_exact`)"
            )
        for f in constants:
            lines.append(self._emit_constant_field(f))
        if flat:
            # base-first, every field (visibility is the analyzer's)
            public_f, internal_f, private_f = non_const, [], []
            if is_tagged_class(c) or c.is_value_class:
                lines.append(self._lens_set_line(c))
        for f in public_f:
            lines.append(self._field_line(f))
        members = []
        # Out-of-line-bodies cutover: when active (and this is NOT a template
        # class — template member bodies instantiate lazily, so they stay inline),
        # each risky-bodied member emits a DECLARATION into the class body and its
        # DEFINITION into `defs`, which the orchestrator (shell._emit_decls) emits
        # after every class is complete. `defs` stays empty in the inline path, so
        # that path is byte-identical to before the cutover.
        # A class method's body is a free function on `self`, defined where
        # out-of-line bodies go, whatever `emit_bodies` says: a member body is a C++
        # shape the C lowering has no place for.
        # A SINGLETON is an ordinary class with one global instance.
        ool = not c.type_params  # template members instantiate lazily
        flat_init = ool and not c.is_value_class
        defs: list = []
        self._pending_class_template_defs = []  # per class (`_collect_def`)
        if c.identity is not None:
            defs.append(
                f"{self._definition_kw()}const void* {self._outofline_qual(c)}::_ev_identity_of() {{\n"
                f"        return &{self.emit_expr(c.identity)};\n    }}"
            )
        all_inits = ([c.init] if c.init is not None else []) + list(c.extra_inits)
        # Synthetic default ctor — needed for named-return locals of this class
        # type. Emitted when there is a user INIT + NON-CONSTANT fields and NO
        # user INIT is already zero-arg (would duplicate). Keys on non_const
        # (CONSTANT fields are static, never in the init list).
        # Its body is trivial (`: field{} {}`, no external-type use), so it stays
        # inline even in the out-of-line path.
        has_synthetic = (
            all_inits and bool(non_const) and not any(len(ii.params) == 0 for ii in all_inits)
        )
        # An object class has no constructor. CREATE allocates it
        # (every field at its default, the tag stamped) and runs its INIT chain
        # (decl_init.emit_init_chain). A VALUE CLASS keeps its until V2.
        if flat_init:
            has_synthetic = False
            all_inits = []
            self.emit_init_chain(c, defs)
        elif ool and c.is_value_class and not c.type_params:
            # V2 (X27): a VALUE CLASS's INIT is a function too (`_ev_init`). Its C++
            # constructors remain only as the checkpoint's spelling of "build in
            # place, then INIT", for the by-value conversions and slot fills C++
            # performs through them: each is one line that calls its INIT.
            self.emit_init_chain(c, defs)
            for ii in all_inits:
                self._init_context(ii, c)
                params = ", ".join(self._init_param(p) for p in ii.params)
                fwd = ", ".join(f"static_cast<decltype({p.name})&&>({p.name})" for p in ii.params)
                kw = self._init_explicit_kw(ii, c)
                members.append(f"    {kw}{c.id.name}({params});")
                defs.append(
                    f"{self._definition_kw()}{self._outofline_qual(c)}::{c.id.name}({params}) {{\n"
                    f"        {self._forward_to('_ev_init', fwd)};\n    }}"
                )
            all_inits = []
        if has_synthetic:
            members.append(self._synthetic_default_ctor(c))
        for ii in all_inits:
            if ool:
                members.append(self.emit_init(ii, c, decl_only=True))
                defs.append(self.emit_init(ii, c, out_of_line=True))
            else:
                members.append(self.emit_init(ii, c))
        # CLEANUP → destructor in declaration order: after the inits, before the
        # methods. Same body idiom as emit_method.
        # No destructor is virtual: an object held through a parent class
        # or an interface is dropped through its tag (`_ev_drop`, EV_handles.hpp).
        _dtor_virtual = ""
        if flat_init:
            # The destructor, the class's one member, runs the CLEANUP
            # chain's functions. A null tag is an object whose INIT never finished
            # (EV_handles.hpp make_ev_unique): it has nothing to clean up. While the
            # C++ bases remain, each level's destructor runs only its own level.
            self.emit_cleanup_chain(c, defs)
            levels = self.cleanup_levels(c)
            if levels:
                # 5d: the whole chain, most-derived first (no C++ base runs its own).
                calls = " ".join(f"{cleanup_name(c, k)}({self._this()});" for k in levels)
                members.append(f"    ~{c.id.name}();")
                defs.append(
                    f"{self._definition_kw()}{self._outofline_qual(c)}::~{c.id.name}() {{\n"
                    f"        if ({self._this_member('_classname')} == nullptr) return;\n"
                    f"        {calls}\n    }}"
                )
        elif c.cleanup:
            dtor_body = self._emit_body(c.cleanup, 8)
            _guard = self._frame_guard(
                f"{c.id.name}.CLEANUP", getattr(c.cleanup[0], "span", c.span)
            )
            if _guard:
                dtor_body = _guard.lstrip("\n") + ("\n" + dtor_body if dtor_body else "")
            # The drop guard is the destructor body's first statement, as in every CLEANUP
            # function (decl_init.emit_cleanup_chain): no wait inside a drop raises ProgramStop.
            dtor_body = "        ENVZN::_ev_drop_guard __ev_dg;" + (
                "\n" + dtor_body if dtor_body else ""
            )
            if ool:
                members.append(f"    {_dtor_virtual}~{c.id.name}();")
                defs.append(
                    f"{self._definition_kw()}{self._outofline_qual(c)}::~{c.id.name}() {{"
                    + ("\n" + dtor_body if dtor_body else "")
                    + "\n    }"
                )
            else:
                members.append(
                    f"    {_dtor_virtual}~{c.id.name}() {{"
                    + ("\n" + dtor_body if dtor_body else "")
                    + "\n    }"
                )
        # I.N.f Visibility: PRIVATE methods route into the trailing `private:`
        # section (the C++ decoration IS the enforcement); only PUBLIC/INTERNAL
        # methods emit in the main member run. So a public interface-override
        # (`start()`) precedes a `PRIVATE` helper (`burn()`) even when the source
        # declares the helper first.
        public_m = [m for m in c.methods if not m.is_private]
        private_m = [m for m in c.methods if m.is_private]
        if ool:
            # The class holds every slot of its EXTENDS chain at
            # its most-derived body, and each parent body a SUPER call reaches; each
            # is emitted as THIS class's function (`as_class`), the body its owner's.
            from compiler.evir.flatten import flat_plan

            _world = self._flat_world()
            _plan = flat_plan(c, _world)
            for _fm in _plan.methods:
                if _fm.method.is_abstract:
                    self._method_decls(_fm.method, _world[_fm.owner], as_class=c)
                    continue
                self._method_decls(_fm.method, _world[_fm.owner], as_class=c)
                self._collect_def(defs, _fm.method, _world[_fm.owner], as_class=c)
            for _fm in _plan.super_helpers:
                _fn = dispatch.super_helper_name(
                    dispatch.owner_symbol(c), dispatch.owner_symbol(_world[_fm.owner]), _fm.method
                )
                self._method_decls(_fm.method, _world[_fm.owner], as_class=c, fn_name=_fn)
                self._collect_def(defs, _fm.method, _world[_fm.owner], as_class=c, fn_name=_fn)
            public_m, private_m = [], []
        for m in public_m:
            if ool:
                _d = self._method_decls(m, c)  # "" once the method is a free function
                if _d.strip():
                    members.append(_d)
                self._collect_def(defs, m, c)
            else:
                members.append(self._emit_method_or_forms(m, c))
        # Value-class-backed primitives (`number`/`complex`) ARE primitives, so in
        # generic code they take the primitive `==` path (e.g. Array.contains'
        # `data[i] == value`) — which needs a real C++ `operator==`. Synthesize it
        # (+ `!=`) as a thin bridge to the Envzn-defined `equals()`, so the
        # behaviour stays in pure Envzn and only the operator symbol is codegen.
        eq_ops = self._bridge_calls(c, self._synthesized_value_eq_ops(c))
        if eq_ops is not None:
            members.append(eq_ops)
        # User-declared ordering operators. A class that declares
        # `OPERATOR <` gets the C++ ordering operators as a thin bridge, so
        # `a < b` works on it. Same discipline as the eq bridge above: the ordering
        # LOGIC stays in the Envzn method; only the operator symbol is codegen.
        ord_ops = self._bridge_calls(c, self._synthesized_user_ordering_ops(c))
        if ord_ops is not None:
            members.append(ord_ops)
        # Managed VALUE CLASS — synthesize the deep-clone copy ctor (object classes
        # never get one; they copy via explicit `->clone()`).
        copy_ctor = self._synthesized_value_copy_ctor(c)
        if copy_ctor is not None:
            members.append(copy_ctor)
        # The blank before member[0] follows a per-kind rule (it differs by
        # what member[0] IS): a synthetic ctor blanks iff there are PUBLIC
        # non-const fields; a user INIT blanks iff ANY non-const
        # field exists (`public_fields or all_fields`); a dtor/method
        # blanks iff public fields or any init. Every later
        # member (idx>0) always gets a leading blank.
        if has_synthetic:
            first_blank = bool(public_f)
        elif all_inits:
            first_blank = bool(non_const)
        else:
            first_blank = bool(public_f or all_inits)
        for idx, mem in enumerate(members):
            if idx > 0 or first_blank:
                lines.append("")
            lines.append(mem)
        if internal_f:
            # INTERNAL lowers to `public:`, and that is a REVERTED EXPERIMENT,
            # not an oversight. `protected:` was tried and
            # fails, because INTERNAL is MODULE-scoped while `protected:` is
            # SUBCLASS-scoped and those are different sets: a module-mate that is
            # not a subclass legitimately reads the field. Measured on the kernel
            # — 19 violations in 3 classes: String.data (11), FloatParseResult
            # .valid (4), Lock.native (4). C++ cannot express "same module", so
            # INTERNAL is enforced by the ANALYZER (E6034) and the bucket is kept
            # separate here so the lowering is a one-line change if that ever
            # becomes expressible.
            lines.append("")
            lines.append("public:")
            for f in internal_f:
                lines.append(self._field_line(f))
        if private_f:
            # `PRIVATE` LOWERS TO C++ `public:` — visibility is ANALYZER-ENFORCED.
            # The C++ decoration is not the enforcement and would not be a complete
            # one: a `private:` section enforces nothing a consumer of the LANGUAGE
            # can see, it only turns a missed analyzer check into a clang error
            # naming a C++ member and a generated-source line (the FINAL-class
            # inliner, for one, splices a private field WRITE to the call site,
            # where `private:` is inaccessible).
            #
            # The defence lives in the analyzer: E6009 on a PRIVATE field (read AND
            # write side), E6088 on a PRIVATE method, E6034 across a module seam.
            # The C++ section would buy no enforcement, so every section is
            # `public:` — no FINAL/non-FINAL split, no field/method split, one rule
            # for the whole class.
            lines.append("")
            lines.append("public:")
            for f in private_f:
                lines.append(self._field_line(f))
        _private_decls = [self._method_decls(m, c) for m in private_m] if ool else []
        if private_m and (not ool or any(d.strip() for d in _private_decls)):
            lines.append("")
            # Every section is `public:`. A free function (a method's
            # lowered body) reaches what it reaches as C does; access is the
            # analyzer's alone (E6009 / E6088 / E6034).
            lines.append("public:")
            for i, m in enumerate(private_m):
                if ool and not _private_decls[i].strip():
                    continue
                if i > 0:
                    lines.append("")
                if ool:
                    lines.append(_private_decls[i])
                else:
                    lines.append(self._emit_method_or_forms(m, c))
        if ool:
            for m in private_m:
                self._collect_def(defs, m, c)
        lines.append("};")
        # Hand the out-of-line definitions to the orchestrator (empty in the
        # inline path). Read + cleared by shell._emit_decls after this class.
        self._pending_class_defs = [
            d for d in defs if d
        ]  # drop empty defs (abstract methods have none)
        # The prototypes of the class's free functions. Ahead of the class
        # (it is forward-declared there), so its own operator bridges can call
        # them; after it, a prototype naming one of its nested types, which needs
        # the class complete.
        _q = self._outofline_qual(c)
        protos_ahead = [p for p in self._pending_fn_protos if f"{_q}::" not in p]
        protos_after = [p for p in self._pending_fn_protos if f"{_q}::" in p]
        if protos_after:
            lines.append("")
            lines.extend(protos_after)
        self._pending_fn_protos = []
        hook = self._clone_hook(c)
        lines.extend(hook)
        # The hook is declared ahead of the class too: a value class's own copy
        # constructor, defined in its body, calls it.
        ahead = [f"class {self._outofline_qual(c)};"] if (hook or protos_ahead) else []
        ahead += protos_ahead
        ahead.extend(h.split(" {", 1)[0] + ";" for h in hook)
        return "\n".join(
            ahead + self._dispatch_decl_block(f"class {self._outofline_qual(c)};") + lines
        )

    def _clone_hook(self, c) -> list:
        """Does:    builds the `ev_clone(self)` and `ev_size(self)` free functions for a class
                 whose slots include a zero-parameter, non-MODIFY, single-return `clone()` or
                 `size()`: the one spelling of a clone that the emitter's own copies and
                 hand-written C++ (`_ev_duplicate`) use, found by argument-dependent lookup on
                 the object's pointer. `ev_size` serves SNAPSHOT's generic
                 collection summary.
        When:    emit_class, after the class body.
        Expects: c: the IrClass. The slot is the class's own copy, inherited or not.
        Returns: one `inline` definition per hook found; an empty list when the class has no
                 free functions or neither slot.
        Mutates: nothing.
        Fails:   never; a slot with no callee (_slot_callee returns None) gets no hook.
        Errors:  never.
        """
        if not has_free_functions(c):
            return []
        out = []
        q = self._outofline_qual(c)
        # `ev_size` likewise, for SNAPSHOT's generic collection summary. The slot is
        # the class's own copy, inherited or not.
        from compiler.evir.flatten import flat_plan

        _world = self._flat_world()
        _slots = flat_plan(c, _world).methods
        for mname, hook in (("clone", "ev_clone"), ("size", "ev_size")):
            fm = next(
                (
                    f
                    for f in _slots
                    if f.method.name == mname
                    and not f.method.params
                    and not f.method.is_modify
                    and not f.method.extra_returns
                ),
                None,
            )
            if fm is None:
                continue
            m = fm.method
            fn = self._slot_callee(_world[fm.owner], m, c)
            if fn is None:
                continue
            ret = self._return_type(m, _world[fm.owner])
            out.append(f"inline {ret} {hook}(const {q}* _self) {{ return {fn}(_self); }}")
        return out

    # A method that lowers to a C++ TEMPLATE — a lambda parameter is an abbreviated
    # `auto` parameter, a method type parameter is `template<…>` — is instantiated
    # where it is CALLED, so its definition must be visible there. A template
    # instance's other definitions go to its weak `.cpp`; these stay in its header
    # (`instances.py`), or the caller's `Array[String].reduce(<lambda>)` never links
    # (cloneCensusSmoke, flag-on). Elsewhere every definition is header-resident
    # already, so the split changes nothing.
    _pending_class_template_defs: list = []

    def _collect_def(self, defs: list, m, c, **kw) -> None:
        """Does:    files a method's out-of-line definition: in the class's template-definition
                 list when the build emits weak template-instance definitions and the method
                 lowers to a C++ template, else in `defs`.
        When:    emit_class, for each slot, SUPER helper and public or private method.
        Expects: defs: the class's definition list. m: the IrMethod. c: its owner. kw: passed
                 to _method_defs (`as_class`, `fn_name`).
        Returns: nothing.
        Mutates: appends to `defs`, or to self._pending_class_template_defs (an empty
                 definition is not filed there).
        Fails:   never.
        Errors:  none of its own; an error emitting the definition propagates.

        A method that lowers to a C++ TEMPLATE — a lambda parameter is an abbreviated
        `auto` parameter, a method type parameter is `template<…>` — is instantiated where
        it is CALLED, so its definition must stay in the instance's header, or the caller's
        `Array[String].reduce(<lambda>)` never links (cloneCensusSmoke, flag-on).
        """
        d = self._method_defs(m, c, **kw)
        if self._weak_definitions and self._is_template_method(m):
            if d:
                self._pending_class_template_defs.append(d)
            return
        defs.append(d)

    @staticmethod
    def _is_template_method(m) -> bool:
        """Does:    asks whether a method lowers to a C++ template.
        When:    _collect_def, and decl_method's emit_method.
        Expects: m: an IrMethod.
        Returns: shape_queries.lowers_to_template's answer: the one predicate, shared with
                 the reach pass that must never prune these bodies (evir/instance_reach).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        # The one predicate, shared with the reach pass that must never prune
        # these bodies (evir/instance_reach).
        from compiler.evir.shape_queries import lowers_to_template

        return lowers_to_template(m)

    def _emit_method_or_forms(self, m: ir.IrMethod, owner: ir.IrClass) -> str:
        """Does:    emits a method inline in its class: a mirror (borrow-propagating) accessor
                 as TWO C++ forms, the const form (`const T* f() const`) and the mutable form
                 (`T* f()`), so C++ overload resolution selects per receiver const-ness; every
                 other method once.
        When:    emit_class, for a template class's public and private methods.
        Expects: m: the IrMethod. owner: its IrClass.
        Returns: the method's C++ text, the two forms separated by a blank line.
        Mutates: nothing of its own; see emit_method.
        Fails:   never.
        Errors:  none of its own; an error from emit_method propagates.
        """
        if getattr(m, "is_mirror_accessor", False):
            return (
                self.emit_method(m, owner, form="const")
                + "\n\n"
                + self.emit_method(m, owner, form="mut")
            )
        return self.emit_method(m, owner)

    # ── template instances ──────────────────────────────────────────────────────
    # An instance's out-of-line definitions are WEAK with default visibility, so
    # every image's copy coalesces into one (L1). `inline` is right for a module's
    # own header-defined classes and stays the default: every other emit is
    # byte-identical. Set by `cxx_emit/instances.py` on the emitter it renders
    # instances with.
    _weak_definitions: bool = False

    # Virtual members of an instance go out of line too. The trap — an
    # out-of-line virtual is the C++ key function, so the vtable and typeinfo are
    # emitted STRONG beside it — breaks a link only when two copies of one
    # instance's `.cpp` land in ONE image, which a build never does (each module
    # emits one copy, into its own image); per-image vtables are what R11 allows.
    # Kept in the class body instead, a virtual touched other instances before
    # their headers were included (B2, `monoCrossModuleSmoke`).
    def _definition_kw(self) -> str:
        """Does:    gives the keyword that prefixes an out-of-line definition.
        When:    emit_class, decl_init (emit_init_chain, emit_init), decl_interface_enum's
                 emit_interface, decl_method's emit_method, dispatch's _dispatch_entry_def,
                 and _library_kw.
        Expects: nothing.
        Returns: `__attribute__((weak)) ` when this emitter renders template instances
                 (_weak_definitions), else `inline `.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Virtual members of an instance go out of line too. The trap — an out-of-line
        virtual is the C++ key function, so the vtable and typeinfo are emitted STRONG
        beside it — breaks a link only when two copies of one instance's `.cpp` land in
        ONE image, which a build never does.
        """
        return "__attribute__((weak)) " if self._weak_definitions else "inline "

    # C18: "most free functions need to be in the cpp and in the
    # library; small ones that the optimizer will find and inline automatically
    # should be in the hpp". A definition marked LIB_MARK is an ordinary external
    # definition the library's own translation unit holds: a header leaves it out
    # (its prototype is already there), the `.cpp` keeps it (shell, kernel_emit).
    LIB_MARK = "// @lib\n"

    def _is_small_body(self, body) -> bool:
        """Does:    asks whether a body is one an optimizer inlines on its own: at most one
                 statement, and no loop, TRY, MATCH, CONCURRENT or PARALLEL anywhere in it.
        When:    _library_kw.
        Expects: body: a list of IR statements, or None.
        Returns: True for such a body (an empty one included); False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        from compiler.evir.ir_walker import iter_nodes

        stmts = tuple(body or ())
        if len(stmts) > 1:
            return False
        loops = (
            ir.IrLoop,
            ir.IrPipeWhile,
            ir.IrTry,
            ir.IrMatch,
            ir.IrConcurrent,
            ir.IrParallel,
        )
        return not any(isinstance(n, loops) for st in stmts for n in iter_nodes(st))

    def _library_kw(self, body, *, template: bool = False) -> str:
        """Does:    chooses where a free function's definition lives (C18): `inline ` in the
                 header when its body is small or it must be instantiated where it is called,
                 else LIB_MARK and no keyword (the library's translation unit).
        When:    decl_init (emit_cleanup_chain, _emit_init_link) and decl_method's
                 emit_method.
        Expects: body: the function's IR statements. template: True when it lowers to a C++
                 template.
        Returns: _definition_kw's prefix for a template-instance build, a template or a
                 small body; LIB_MARK otherwise. Template instances keep their weak
                 definitions (L1).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if self._weak_definitions or template or self._is_small_body(body):
            return self._definition_kw()
        return self.LIB_MARK

    def _class_visibility(self) -> str:
        """Does:    gives the visibility attribute a class head carries.
        When:    _class_header.
        Expects: nothing.
        Returns: `__attribute__((visibility("default"))) ` when this emitter renders template
                 instances (_weak_definitions), so every image's copy coalesces; else "".
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return '__attribute__((visibility("default"))) ' if self._weak_definitions else ""

    def _bodies_outofline(self) -> bool:
        """Does:    asks whether this build places method bodies out of line —
                 `BuildTarget.emit_bodies`, which the driver resolves from `--emit-bodies` /
                 `EV_EMIT_BODIES` (default `outofline`).
        When:    shell's IrEmitter._topo_sort, choosing the class order.
        Expects: nothing.
        Returns: False when `_force_inline_bodies` is set on the emitter; otherwise True when
                 the target's emit_bodies is `outofline`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if getattr(self, "_force_inline_bodies", False):
            return False
        return self.ir.target.emit_bodies == "outofline"

    def _method_decls(self, m: ir.IrMethod, owner: ir.IrClass, **kw) -> str:
        """Does:    emits a method's in-class DECLARATION(s) — two for a mirror accessor (its
                 const and mutable forms).
        When:    emit_class, for each slot, SUPER helper and public or private method of a
                 non-template class.
        Expects: m: the IrMethod. owner: the class that declares it. kw: passed to
                 emit_method (`as_class`, `fn_name`).
        Returns: the declaration text; "" once the method is a free function with no
                 in-class declaration.
        Mutates: what emit_method mutates with decl_only (an owed dispatcher declaration, a
                 free-function prototype).
        Fails:   never.
        Errors:  none of its own; an error from emit_method propagates.
        """
        if getattr(m, "is_mirror_accessor", False):
            return (
                self.emit_method(m, owner, decl_only=True, form="const", **kw)
                + "\n"
                + self.emit_method(m, owner, decl_only=True, form="mut", **kw)
            )
        return self.emit_method(m, owner, decl_only=True, **kw)

    def _method_defs(self, m: ir.IrMethod, owner: ir.IrClass, **kw) -> str:
        """Does:    emits a method's out-of-line DEFINITION(s) — two for a mirror accessor.
        When:    _collect_def.
        Expects: m: the IrMethod. owner: the class that declares it. kw: passed to
                 emit_method (`as_class`, `fn_name`).
        Returns: the definition text; "" for an instance method no reachable code calls
                 (`body_pruned`): its declaration stays, its weak body is left
                 to an image that calls it.
        Mutates: nothing of its own; see emit_method.
        Fails:   never.
        Errors:  none of its own; an error from emit_method propagates.
        """
        if getattr(m, "body_pruned", False):
            return ""
        if getattr(m, "is_mirror_accessor", False):
            return (
                self.emit_method(m, owner, out_of_line=True, form="const", **kw)
                + "\n\n"
                + self.emit_method(m, owner, out_of_line=True, form="mut", **kw)
            )
        return self.emit_method(m, owner, out_of_line=True, **kw)

    def _synthesized_user_ordering_ops(self, c) -> "str | None":
        """Does:    emits C++ ordering operators for a VALUE CLASS that declares `operator <` and
                 its kin: each declared operator calls its method, and a missing one is
                 derived from `<`.
        When:    emit_class, through _bridge_calls; tests/test_self_call_door.py lists it as
                 a C++ special member.
        Expects: c: an IrClass.
        Returns: the operator lines, each `bool operator<sym>(const T& other) const`; None
                 for a class that is not a value class (a handle class's `a < b`
                 lowers to the operator method in build_ir) or declares none of the four.
        Mutates: nothing.
        Fails:   returns None as above; without `<`, an undeclared operator is left out.
        Errors:  never.

        WHY THIS EXISTS. `Money` needs two doors onto the same comparison, because its
        order is PARTIAL — USD vs EUR has no answer without a rate:

            a < b               boolean, PANICs on a mismatch   (the bare door)
            a->isLessThan(b)    (boolean | STATUS)              (recoverable)

        Deriving `<` from the `Comparable` interface cannot express the first: the
        interface method returns pipe-XOR, and a pipe-XOR cannot be the result of an
        operator sitting in an `IF`. So the operator is declared directly, and this bridges
        it into C++ — exactly as `_synthesized_value_eq_ops` does for `equals()`, and for
        the same reason (no behaviour smuggled into C++).

        DERIVATION. Declaring `operator <` alone is the recommended form; the three missing
        operators are derived from it here, so ONE method carries the ordering logic and a
        partial-order check cannot drift between four copies. An explicitly declared
        operator always wins over the derived form.

        Distinct from `_synthesized_value_eq_ops`, which is gated to the value-class-backed
        PRIMITIVES (Number/Complex/Decimal128). This one is for ordinary user classes and
        is keyed on the declaration alone.
        """
        # VALUE CLASS only. A handle class's `a < b` lowers to the
        # operator method in build_ir, and this bridge cannot compile against its
        # parameter ABI (`const T*` / `_ev_unique<T>`, not `T&`).
        if not getattr(c, "is_value_class", False):
            return None
        declared = {m.name for m in (getattr(c, "methods", None) or [])}
        if not (declared & {"__op_lt__", "__op_gt__", "__op_lte__", "__op_gte__"}):
            return None
        n = c.id.name
        has_lt = "__op_lt__" in declared
        lines = []
        # Each entry: (C++ operator, the declared method, the derivation from `<`).
        # A derivation is used only when the class did not declare that operator.
        # THE const_cast, and why it is not a smell. An Envzn class parameter emits
        # as a NON-const reference (`bool __op_lt__(Amt& other) const`), while a C++
        # comparison operator must take `const T&` to be usable on const operands
        # and inside the standard algorithms. The cast bridges only that ABI
        # mismatch: every method it calls is itself `const`, so nothing is mutated
        # through the cast. Widening the operator-method parameter ABI to const-ref
        # would remove the need, but that would also move `operator +` and is a
        # separate change.
        cast = f"const_cast<{n}&>"
        spec = [
            ("<", "__op_lt__", f"return this->__op_lt__({cast}(other));"),
            (">", "__op_gt__", f"return other.__op_lt__({cast}(*this));"),
            ("<=", "__op_lte__", f"return !other.__op_lt__({cast}(*this));"),
            (">=", "__op_gte__", f"return !this->__op_lt__({cast}(other));"),
        ]
        for sym, meth, derived in spec:
            if meth in declared:
                body = f"return this->{meth}({cast}(other));"
            elif has_lt:
                body = derived
            else:
                continue  # cannot derive without `<` — leave it unsupported
            lines.append(f"    bool operator{sym}(const {n}& other) const {{ {body} }}")
        return "\n".join(lines) if lines else None

    def _bridge_calls(self, c, text: "str | None") -> "str | None":
        """Does:    rewrites an operator bridge's `this->m(` / `other.m(` calls into calls of
                 `m`'s free function on that object (the bridge itself is a C++
                 special member the value class keeps).
        When:    emit_class, on the output of _synthesized_value_eq_ops and
                 _synthesized_user_ordering_ops.
        Expects: c: the IrClass. text: the bridge text, or None.
        Returns: the rewritten text; `text` unchanged when it is None or the class has no
                 free functions.
        Mutates: nothing.
        Fails:   never; a call whose method has no free function stays as written.
        Errors:  never.
        """
        if text is None or not has_free_functions(c):
            return text
        import re as _re

        def sub(mt):
            """Does:    rewrites one matched `this->m(` / `other.m(` into `fn(this, ` /
                     `fn(&other, `.
            When:    _bridge_calls, once per match.
            Expects: mt: the regex match; group 1 is the receiver prefix, group 2 the method.
            Returns: the replacement text, or the match unchanged when the class declares no
                     such method or _slot_callee names no function for it.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            obj, meth = mt.group(1), mt.group(2)
            m = next((m for m in c.methods if m.name == meth), None)
            fn = self._slot_callee(c, m) if m is not None else None
            if fn is None:
                return mt.group(0)
            return f"{fn}({'this' if obj == 'this->' else '&other'}, "

        return _re.sub(r"(this->|other\.)(\w+)\(", sub, text)

    def _synthesized_value_eq_ops(self, c) -> "str | None":
        """Does:    emits C++ `operator==` / `operator!=` delegating to the Envzn `equals()` for
                 a value-class-backed primitive (`Number`/`Complex`), plus the four ordering
                 operators delegating to `isLessThan` when it defines one (e.g. decimal128,
                 so it can be a SortedList element).
        When:    emit_class, through _bridge_calls; tests/test_self_call_door.py lists it as
                 a C++ special member.
        Expects: c: an IrClass.
        Returns: the operator lines; None when the class is not a value-class backing of a
                 primitive or defines no `equals()`.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.

        These primitives take the primitive `==` path in generic code (e.g. Array.contains'
        `data[i] == value`), which needs a real C++ `operator==`; the equality and ordering
        logic stays in the Envzn methods (no behaviour smuggled into C++).
        """
        from compiler.common import primitives

        if c.id.name not in primitives.value_class_backing_names():
            return None
        if not any(m.name == "equals" for m in c.methods):
            return None
        n = c.id.name
        lines = [
            f"    bool operator==(const {n}& other) const {{ return this->equals(other); }}",
            f"    bool operator!=(const {n}& other) const {{ return !this->equals(other); }}",
        ]
        # If the value-class-backed primitive is also Comparable (defines
        # `isLessThan`, e.g. decimal128), synthesize the four ordering operators
        # from it so `a < b` etc. work and it can be a SortedList element. The
        # ordering logic itself stays in the Envzn `isLessThan` (no C++ behaviour).
        if any(m.name == "isLessThan" for m in c.methods):
            lines.append(
                f"    bool operator<(const {n}& other) const {{ return this->isLessThan(other); }}"
            )
            lines.append(
                f"    bool operator>(const {n}& other) const {{ return other.isLessThan(*this); }}"
            )
            lines.append(
                f"    bool operator<=(const {n}& other) const {{ return !other.isLessThan(*this); }}"
            )
            lines.append(
                f"    bool operator>=(const {n}& other) const {{ return !this->isLessThan(other); }}"
            )
        return "\n".join(lines)

    def _synthesized_value_copy_ctor(self, c) -> "str | None":
        """Does:    synthesizes the C++ copy and move members a VALUE CLASS needs when its
                 implicit ones are deleted or wrong.
        When:    emit_class; tests/test_self_call_door.py lists it as a C++ special member.
        Expects: c: an IrClass.
        Returns: the member lines, or None. Three shapes: a class over a UNION with an
                 owning arm, with a CLEANUP and a `clone()`, copies through `ev_clone` and
                 moves memberwise, assigning by destroy-then-construct; a
                 PRIMITIVE's backing class with a CLEANUP copies through
                 `ev_clone` (deleted without a `clone()`) and moves by relocating the bytes
                 and zeroing the source; a
                 MANAGED value class (an owning heap-class field, or a bare type-parameter
                 field) gets a copy constructor that deep-clones each owning field
                 (null-guarded, EMPTY stays EMPTY), duplicates each type-parameter field with
                 `_ev_duplicate`, and copies the rest, beside a defaulted move ctor/assign.
                 None for an object class or a strict value class (its implicit copy works).
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.

        An OBJECT class is owned via a move-only `_ev_unique<T>` handle and is copied only
        through explicit `->clone()`, so it gets NO C++ copy ctor. The
        managed shape mirrors the AUTO `clone()` body (now built as EvIR in
        evir/build_ir/auto_clone.py); the defaulted move members keep the declared copy
        ctor from suppressing moves.
        """
        if not getattr(c, "is_value_class", False):
            return None
        fields = [f for f in c.fields if not f.is_constant]

        def _is_owning(f):
            """Does:    asks whether a field is an owning heap-class field (`_ev_unique<T>`).
            When:    _synthesized_value_copy_ctor, deciding whether the class is MANAGED and how
                     each field is copied.
            Expects: f: an IrField with a resolved type.
            Returns: True for a plain (no ref shape), unwrapped CLASS or INTERFACE field; False
                     otherwise.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return (
                f.ref_shape is RefShape.NONE
                and not f.type.is_wrapper
                and f.type.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
            )

        def _is_generic(f):
            """Does:    asks whether a field is a bare type-parameter field (`K key`) whose copy
                     must go through `_ev_duplicate`.
            When:    _synthesized_value_copy_ctor, deciding whether the class is MANAGED and how
                     each field is copied.
            Expects: f: an IrField with a resolved type.
            Returns: True for a plain TYPE_PARAM field; False otherwise, and always False when
                     the class's type parameters are all `IS BLITTABLE`.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.

            A bare type-parameter field's copy-ability is unknown at template-definition time:
            at a MANAGED instantiation (K = an owning `_ev_unique<…>`) the implicit copy ctor
            is deleted, so the value class would not be array-storable (e.g.
            CollisionNode[String,int] inside a HashBucket's bucket array). Under `IS BLITTABLE`
            the field can only instantiate to a bit-copyable type, so skipping it keeps the
            class TRIVIALLY COPYABLE; synthesizing the ctor would silently DELETE the copy
            assignment and break `_ValueArray::operator=`. The skip is load-bearing, not an
            optimization.
            """
            # A bare type-parameter field (`K key`): its copy-ability is unknown at
            # template-definition time — at a MANAGED instantiation (K = an owning
            # `_ev_unique<…>`) the *implicit* copy ctor is deleted, so a generic value
            # class would not be array-storable (e.g. CollisionNode[String,int] inside a
            # HashBucket's bucket array). Synthesize one that duplicates the field
            # generically via `_ev_duplicate` (clone-if-handle, copy-if-value), correct
            # for both strict and managed K,V. Parametric value-class / array fields
            # cascade through their own copy semantics, so only the bare param is special
            # here.
            #
            # EXCEPTION — the `IS BLITTABLE` qualifier (all_type_params_blittable):
            # when the TEMPLATE forces every type param blittable, a bare type-param
            # field can ONLY ever instantiate to a blittable, bit-copyable type —
            # NEVER an owning `_ev_unique`. So the implicit copy ctor is never deleted,
            # the field needs no `_ev_duplicate` synthesis, and skipping it leaves the
            # value class TRIVIALLY COPYABLE (implicit copy/move/assign). That is the
            # whole point of a blittable value class: its `T[]` lowers to a flat,
            # memcpy-able `_ValueArray` even at an all-primitive instantiation (e.g.
            # ShallowSlot[int32,int64] in ShallowDictionary). Synthesizing the ctor
            # here would silently DELETE the copy-assignment (a user move ctor does),
            # breaking `_ValueArray::operator=` — so this skip is load-bearing, not an
            # optimization. (Resolves the formerly-deferred "S8" routing.)
            if getattr(c, "all_type_params_blittable", False):
                return False
            return f.ref_shape is RefShape.NONE and f.type.kind is TypeKind.TYPE_PARAM

        # A value class over a UNION with an owning arm (`Opaque`): the union's copy
        # is deleted (an owning arm is never duplicated by bits) and the CLEANUP's
        # user-declared dtor suppresses the implicit move, so C++ supplies neither.
        # Copy = the class's own `clone()` (deep, by its kind); move = memberwise (the
        # union's move zeroes its source, so the moved-from CLEANUP releases nothing);
        # assignment = destroy then construct, so the old payload's CLEANUP runs
        # exactly once. The language keeps the
        # copy unreached: the class is move-only, and `clone()` is its only copy.
        if (
            getattr(c, "cleanup", ())
            and any(m.name == "clone" for m in c.methods)
            and any(self._union_has_owning_arm(f.type) for f in fields)
        ):
            n = c.id.name
            mv = ", ".join(
                f"{nm.cxx_spelling(f)}(std::move(o.{nm.cxx_spelling(f)}))" for f in fields
            )
            # A primitive's backing (`Opaque`) returns its `clone()` BY VALUE: the copy
            # is that prvalue, moved in. A heap-returning clone() is unwrapped.
            copy = (
                f"    {n}(const {n}& o) : {n}(ev_clone(&o)) {{}}\n"
                if getattr(c, "backs", None)
                else f"    {n}(const {n}& o) : {n}() {{ _ev_unique<{n}> _c(ev_clone(&o)); "
                f"this->~{n}(); ::new ((void*)this) {n}(std::move(*_c)); }}\n"
            )
            return (
                copy + f"    {n}({n}&& o) noexcept : {mv} {{}}\n"
                f"    {n}& operator=({n}&& o) noexcept {{ if (this != &o) {{ this->~{n}(); "
                f"::new ((void*)this) {n}(std::move(o)); }} return *this; }}\n"
                f"    {n}& operator=(const {n}& o) {{ if (this != &o) {{ {n} _t(o); "
                f"*this = std::move(_t); }} return *this; }}"
            )
        # A PRIMITIVE's backing class with a CLEANUP (`PRIMITIVE NativeArray[T]`) owns
        # what its fields point at, so the bits are never the value: the copy is the
        # class's own `clone()` (deleted when it declares none), and a move RELOCATES
        # the bytes and zeroes the source, so the moved-from CLEANUP sees an empty
        # store and releases nothing.
        if getattr(c, "is_primitive", False) and getattr(c, "cleanup", ()):
            n = c.id.name
            copy = (
                f"    {n}(const {n}& o) : {n}(ev_clone(&o)) {{}}\n"
                f"    {n}& operator=(const {n}& o) {{ if (this != &o) {{ {n} _t(o); "
                f"*this = std::move(_t); }} return *this; }}\n"
                if any(
                    m.name == "clone" and not getattr(m, "body_pruned", False) for m in c.methods
                )
                else f"    {n}(const {n}&) = delete;\n    {n}& operator=(const {n}&) = delete;\n"
            )
            return (
                copy
                + f"    {n}({n}&& o) noexcept {{ __builtin_memcpy((void*)this, (const void*)&o, sizeof *this);"
                f" __builtin_memset((void*)&o, 0, sizeof o); }}\n"
                f"    {n}& operator=({n}&& o) noexcept {{ if (this != &o) {{ this->~{n}();"
                f" __builtin_memcpy((void*)this, (const void*)&o, sizeof *this);"
                f" __builtin_memset((void*)&o, 0, sizeof o); }} return *this; }}"
            )
        if not any(_is_owning(f) or _is_generic(f) for f in fields):
            return None  # strict value class — implicit copy works
        n = c.id.name
        inits = []
        for f in fields:
            cpp_n = nm.cxx_spelling(f)
            if _is_owning(f):
                field_cpp = tl.lower_class_name(f.type, self.u)
                inits.append(
                    f"{cpp_n}(o.{cpp_n} ? _ev_unique<{field_cpp}>(ev_clone(_ev_self(o.{cpp_n}))) : nullptr)"
                )
            elif _is_generic(f):
                inits.append(f"{cpp_n}(ENVZN::_ev_duplicate(o.{cpp_n}))")
            else:
                inits.append(f"{cpp_n}(o.{cpp_n})")
        init_list = ",\n        ".join(inits)
        return (
            f"    {n}(const {n}& o)\n        : {init_list} {{}}\n"
            f"    {n}({n}&&) noexcept = default;\n"
            f"    {n}& operator=({n}&&) noexcept = default;"
        )

    def _field_line(self, f) -> str:
        """Does:    emits one class field's declaration.
        When:    emit_class, for each non-constant field.
        Expects: f: an IrField with a resolved type; the current class's renames are set.
        Returns: the declaration line. A `_cxx*` synchronization-primitive field, or an
                 always-present String/ByteBuffer, is `mutable`. A strong SHARED
                 MUTABLE REFERENCE (ARC) field is an owning `_ev_shared<T>` slot `{}`; any
                 other REFERENCE field, and an UNSAFE handle lowering to a bare C pointer,
                 is `= nullptr`; a `T[N+]` field is copy-initialized with its
                 capacity `T(N)` (not `{N}`, which would pick the initializer-list ctor); a
                 FIXED_ARRAY field, or any field of a flat (non-generic) class, is `{}`; the
                 rest are bare. The name is the collision rename when there is one.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering the type propagates.

        An always-present built-in is left NULL at construction (no per-field malloc) and
        materialised to `""` by `_ev_lazy` on first READ; `mutable` makes that sound from a
        const method, since only the storage, not the observable value, changes.
        """
        #
        # FIELD ORDER IS LOAD-BEARING, not cosmetic: the inline region goes FIRST so
        # it starts at offset 0. Measured — with a scalar declared ahead of it the
        # fixed-form access loop ran 1.15x SLOWER than the old template, and moving
        # the array to offset 0 flipped that to 0.74x. A ~35% swing from ordering
        # alone (scratchpad/fiction_probe). Do not reorder this group.
        prefix = ""
        if (
            f.type.kind is TypeKind.CXX_RESERVED
            and f.type.decl is not None
            and f.type.decl.name in self._MUTABLE_CXX
        ):
            prefix = "mutable "
        # An ALWAYS-PRESENT built-in (`String` / `ByteBuffer`, never
        # EMPTY per I.D.vii.b) is left NULL at construction (no per-field malloc)
        # and materialised to `""` by `_ev_lazy` on first READ. `mutable` is what
        # makes that sound from a const method: the value was already `""`, only
        # its storage had not been built, so no OBSERVABLE state changes.
        elif is_lazy_always_present(f.type):
            prefix = "mutable "
        name = self._cur_field_renames.get(f.name) or nm.cxx_spelling(f)
        ty = self._ty(f.type)
        if f.is_strong_smr:
            return f"    {prefix}{ty} {name}{{}};"
        if f.ref_shape is not RefShape.NONE:
            return f"    {prefix}{ty} {name} = nullptr;"
        # An UNSAFE handle that lowers to a bare C pointer (`UNSAFE.HANDLE` →
        # `void*`) has no constructor to null it, so the field states its null as a
        # REFERENCE field does: a class with no INIT gets the implicit C++
        # constructor, and a by-value default-init (`new T[n]`) would leave it
        # indeterminate.
        if (
            f.type.kind is TypeKind.PRIMITIVE
            and f.type.decl is not None
            and Adjective.UNSAFE in f.type.adjectives
            and primitives.unsafe_lowers_to_raw_pointer(f.type.decl.name)
        ):
            return f"    {prefix}{ty} {name} = nullptr;"
        # `T[N+]` — growable with a STARTING SIZE of N. The storage is String's
        # (a plain `EvArray<elem>`); N arrives through the capacity constructor,
        # which carries `reserveExact` semantics (capacity N+1, trigger at the
        # whole capacity). The N is a construction argument, not part of the TYPE,
        # so the type is identical to
        # a plain `T[]` and the two are the same type at the ABI.
        if f.type.kind is TypeKind.SSO_ARRAY and f.type.dims:
            # NOT `{N}` — `_ValueArray` has an `initializer_list<T>` ctor, and a
            # braced-init-list prefers it, so `{512}` builds a ONE-element array
            # holding 512 (and fails to compile for a narrow element type). The
            # explicit copy-init names the capacity ctor unambiguously.
            n = tl._dim_cpp(f.type.dims[0], self.u)
            return f"    {prefix}{ty} {name} = {ty}({n});"
        if f.type.kind is TypeKind.FIXED_ARRAY:
            # `T[N]` is C's array of its cells: no constructor, so
            # the member initializer `{}` zeroes them, as the old template's did.
            return f"    {prefix}{ty} {name}{{}};"
        if getattr(self, "_cur_flat_fields", False):
            # No constructor names the field, so it states its own default
            # (what the init list's `field{}` did).
            return f"    {prefix}{ty} {name}{{}};"
        return f"    {prefix}{ty} {name};"

    def _emit_constant_field(self, f) -> str:
        """Does:    emits a CONSTANT field as a C++ static line.
        When:    emit_class, decl_namespace's _ns_decl_lines and decl_conversions'
                 emit_conversions, for each constant.
        Expects: f: a CONSTANT IrField with its constant value lowered.
        Returns: one of four shapes: a FOREIGN BIND CONSTANT is `const T _ev_fbc_name =
                 NAME`, the C macro read once under a member name the preprocessor leaves
                 alone (I.K.ii.d); an array is C's own array of its cells, `static constexpr
                 T name[N] = { … }` (its length is the extent); a String is a lazy
                 accessor, `static const String& name() { static const String v = … }`,
                 built by `_ev_build_value<String>` from a native char32 array literal; any
                 other value is `static constexpr T name = v`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting a value propagates.

        A LAZY ACCESSOR, NOT A STATIC MEMBER OBJECT. This was `inline static
        const String name{…}`: a dynamic initializer in the header, so EVERY C++ file that
        includes it ran a String constructor at startup and emitted String's vtable — and
        everything it reaches — whether or not it read the constant. The kernel's first one
        (`Fields.CONSTANT_MODIFIER`) broke the header-only native oracle's link that way.
        It was also an init-order hazard. A function-local static is built on first use,
        thread-safely, and is not emitted at all where unread. Every read appends `()`
        (expr_ref.py, `_is_string_constant`). The String's length argument is its
        codepoint count (the literal ctor's own arity).
        """
        t = f.type
        name = nm.cxx_spelling(f)
        if f.is_foreign_bind:
            return f"    const {self._ty(t)} {name} = {f.name};"
        if t.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY):
            elem = t.inner
            elem_cpp = self._ty(elem)
            n = len(f.constant_value.elements)
            elems = ", ".join(self._emit_constant_value(e, elem) for e in f.constant_value.elements)
            # The table's cells, as C's own array: no template, no length word.
            # Its length is the array's extent; the index checks it.
            return f"    static constexpr {elem_cpp} {name}[{n}] = {{ {elems} }};"
        if not t.is_wrapper and t.decl is not None and t.decl.name == "String":
            rhs = self._emit_constant_value(f.constant_value, t)
            # THE TWO-ARGUMENT (literal) String ctor, like every other literal.
            # The one-argument form binds
            # `String(const EvArray<char32_t>*)` since `REFERENCE T[]` joined the
            # pointer ABI, so `String slashLit{_ValueArray<char32_t>{0x2F}}`
            # passed a VALUE where a pointer is wanted — "no matching constructor
            # for initialization of 'const String'", once per CONSTANT String
            # field in epm's Fetcher.
            #
            # `length` is the codepoint count and is unused by the ctor body (it
            # exists to give the literal ctor its own arity — String.ev says so);
            # counting the emitted codepoints is exact, since each is a bare hex
            # literal with no nested commas.
            _n = len([x for x in rhs.split(",") if x.strip()])
            # A LAZY ACCESSOR, NOT A STATIC MEMBER OBJECT. This was
            # `inline static const String name{…}`: a dynamic initializer in the
            # header, so EVERY C++ file that includes it ran a String constructor
            # at startup and emitted String's vtable — and with it everything the
            # vtable reaches (`String::find` -> `StringView::find` -> the native
            # `ev_str_find32`) — whether or not it read the constant. The kernel's
            # first one (`Fields.CONSTANT_MODIFIER`) broke the header-only native
            # oracle's link that way. It was also an init-order hazard: another
            # file's startup code could read the constant before its constructor
            # ran. A function-local static (the IDENTITY statics' form) is built
            # on first use, thread-safely, and is not emitted at all where unread.
            # Every read appends `()` (expr_ref.py, `_is_string_constant`).
            from .expr_literal import native_array_literal
            from compiler.cxx_emit.names import instance_identifier

            cells = [x.strip() for x in rhs.split(",") if x.strip()]
            lit = native_array_literal(
                "ENVZN::" + instance_identifier("ENVZN:NativeArray[char32]"),
                "char32_t",
                cells,
                table="{" + rhs + "}",
            )
            # String has no constructor; the value is built by its INIT. It is held in
            # `_ev_forever` (EV_forever.hpp): never destroyed, so no destructor is registered
            # at exit, where a thread still running could read it (gh #752).
            # DEAD-CANDIDATE 2026-12-30 a plain static registers its destructor at exit:
            #     return (
            #         f"    static const String& {name}() {{ static const String v = "
            #         f"ENVZN::_ev_build_value<String>({lit}, {_n}); return v; }}"
            #     )
            return (
                f"    static const String& {name}() {{ static const ENVZN::_ev_forever<String> v{{"
                f"ENVZN::_ev_build_value<String>({lit}, {_n})}}; return v.v; }}"
            )
        rhs = self._emit_constant_value(f.constant_value, t)
        return f"    static constexpr {self._ty(t)} {name} = {rhs};"

    def _emit_constant_value(self, node, lhs_t) -> str:
        """Does:    renders a CONSTANT literal's right-hand side for a given left-hand (element)
                 type.
        When:    _emit_constant_field, itself for a STRUCT-CREATE's arguments, and
                 stmt_assign's _s_IrLet.
        Expects: node: the literal, possibly IrCoerce-wrapped. lhs_t: the target type, or
                 None.
        Returns: a STRUCT CREATE as an aggregate brace-init `{…}`; for float32 a float
                 literal `f`-suffixed and an integer `.0f`; for float64 an integer `.0`;
                 for String the bare code-point list (`0x41, 0x42`, "" when empty);
                 otherwise emit_expr of the original node.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error from emit_expr propagates.

        A CONSTANT array element (`uint32[] X = [0x00, …]`) is a gated
        `IrArrayLit` position, so `node` may arrive `IrCoerce`-wrapped — the coercion is
        peeled to test which literal-rendering branch applies (the special forms are about
        the LITERAL underneath), but the ORIGINAL `node` goes to the final `emit_expr`
        fallback, so a real crossing still gets its cast rather than being silently dropped.
        """
        peeled = self._peel_coerce(node)
        if isinstance(peeled, ir.IrCreate):
            inner = ", ".join(self._emit_constant_value(a, None) for a in peeled.args)
            return f"{{{inner}}}"
        nm = (
            lhs_t.decl.name
            if (lhs_t is not None and not lhs_t.is_wrapper and lhs_t.decl is not None)
            else None
        )
        if nm == "float32":
            if isinstance(peeled, ir.IrFloatLit):
                return f"{self.emit_expr(peeled)}f"
            if isinstance(peeled, ir.IR_INTEGER_LITERALS):
                return f"{peeled.value}.0f"
        if nm == "float64" and isinstance(peeled, ir.IR_INTEGER_LITERALS):
            return f"{peeled.value}.0"
        if nm == "String" and isinstance(peeled, ir.IrStringLit):
            v = peeled.value
            return "" if v == "" else ", ".join(f"0x{ord(c):X}" for c in v)
        return self.emit_expr(node)

    def ev_type_descriptor(self, node, parent: "str | None") -> list[str]:
        """Does:    emits a class's or interface's EvType descriptor, `_ev_type`, preceded by its
                 `_ev_lenses` table when the stamped `lens_closure` is non-empty.
        When:    emit_class, and decl_interface_enum's emit_interface.
        Expects: node: an IrClass or IrInterface. parent: the C++ spelling of the EXTENDS
                 parent; None at a root and on an interface.
        Returns: the member lines: the type hash, symbol, parent, lenses, display names and
                 identity accessor; an empty list when build_ir stamped no `type_hash` or
                 no `symbol`.
        Mutates: nothing.
        Fails:   returns an empty list as above.
        Errors:  never.
        """
        if node.type_hash is None or node.symbol is None:
            return []
        lenses = node.lens_closure or ()
        out = []
        if lenses:
            refs = ", ".join(f"&{tl.lower_base(rt, self.u)}::_ev_type" for rt in lenses)
            out.append(f"    static constexpr const ::EvType* _ev_lenses[] = {{ {refs} }};")
        name = _c_str(node.symbol)
        out.append(
            "    static constexpr ::EvType _ev_type = { "
            f'0x{node.type_hash:016x}ULL, "{name}", '
            f"{'&' + parent + '::_ev_type' if parent else 'nullptr'}, "
            f"{'_ev_lenses' if lenses else 'nullptr'}, {len(lenses)}, "
            f'"{_c_str(node.display_name or "")}", "{_c_str(node.display_fullname or "")}", '
            f"{'&_ev_identity_of' if getattr(node, 'identity', None) is not None else 'nullptr'} }};"
        )
        return out

    def _lens_set_line(self, c) -> str:
        """Does:    emits `_ev_has_lens<I>`: every lens the class has — itself, each class of
                 its EXTENDS chain and each interface of its lens closure — for a static
                 `WHEN T IMPLEMENTS I` (`ENVZN::_ev_implements_v`, X24) and for widening a
                 handle into a lens (EV_handles.hpp).
        When:    emit_class, for a flat tagged class or value class.
        Expects: c: the IrClass.
        Returns: the one-line constexpr member, each lens named once.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        from compiler.evir.flatten import flat_plan

        chain = flat_plan(c, self._flat_world()).chain
        names = [dispatch.cxx_qualified(dispatch.owner_symbol(k), k.is_singleton) for k in chain]
        names += [tl.lower_base(e, self.u) for e in (c.lens_closure or ()) if e.decl is not None]
        names = list(dict.fromkeys(names))
        return (
            "    template <class _EvI> static constexpr bool _ev_has_lens = "
            + " || ".join(f"std::is_same_v<_EvI, {n}>" for n in names)
            + ";"
        )

    def _class_header(self, c: ir.IrClass) -> str:
        """Does:    emits a class's declaration head: `class [visibility] Name [final] {`, with a
                 `template<typename …>` line ahead for a parametric class.
        When:    emit_class.
        Expects: c: the IrClass.
        Returns: the head text. Only a parametric class lists C++ bases (`: public B, …`,
                 taken from _class_bases); every other class has none, since a parent class
                 and an interface are lenses on the object, never sub-objects of it.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; _class_bases's assertion propagates.

        No class gets a `std::exception` base: PANIC/RECOVER catch concrete `Error`-subclass
        refs and the CONCURRENT path rethrows `exception_ptr` (base-agnostic), so nothing needs
        the base; the top-level wrapper catches `const Error&` directly. The IR drops
        `is_deprecated`, so no `[[deprecated]]` is emitted.
        """
        # No class has a C++ base: a parent class and an interface are
        # lenses on the object, never sub-objects of it.
        bases = self._class_bases(c) if c.type_params else []
        final_kw = " final" if c.is_final else ""
        if bases:
            base_str = ", ".join(f"public {b}" for b in bases)
            header = f"class {self._class_visibility()}{c.id.name}{final_kw} : {base_str} {{"
        else:
            header = f"class {self._class_visibility()}{c.id.name}{final_kw} {{"
        # DEMAGIC C1: a parametric class emits a `template<typename ...>` prefix so
        # each type-param name is in scope inside the body. The class name itself
        # stays bare in the head (`template<typename T> class Foo { … }`).
        if c.type_params:
            param_str = ", ".join(f"typename {p}" for p in c.type_params)
            return f"template<{param_str}>\n{header}"
        return header

    def _class_bases(self, c: ir.IrClass) -> list[str]:
        """Does:    lists a class's C++ bases, EXTENDS then IMPLEMENTS, each lowered from its
                 RESOLVED edge by `tl.lower_base`, so a nested argument is lowered
                 at every depth and in the same form a parameter of that type takes.
        When:    _class_header, for a parametric class only.
        Expects: c: the IrClass.
        Returns: the lowered base names. With the edges computed: the parent, then every
                 interface of the lens closure the parent does not already carry, so each
                 appears ONCE in the hierarchy at offset 0 (FLAT LENSES). A class whose edges
                 are NOT COMPUTED (an IrClass built outside build_ir) falls back to re-splitting
                 the fused names through _lower_parent_base.
        Mutates: nothing.
        Fails:   never.
        Errors:  AssertionError when the parent is not in this build's world or has no lens
                 closure: a compiler bug, never a user error.

        Interfaces no longer inherit each other, so `IMPLEMENTS Speaker, Mover` (both
        EXTENDS PolyNamed) lists PolyNamed once instead of holding two PolyNamed
        sub-objects, which cannot share an address.
        """
        ext, imp = c.extends_resolved, c.implements_resolved
        n_ext = 1 if c.extends else 0
        if (
            ext is not None
            and imp is not None
            and c.lens_closure is not None
            and len(ext) == n_ext
            and len(imp) == len(c.implements)
        ):
            # FLAT LENSES: every
            # interface the class has, transitively, is a direct empty base, unless
            # its parent class already carries it, so each appears ONCE in the whole
            # hierarchy and sits at offset 0. Interfaces no longer inherit each
            # other, so `IMPLEMENTS Speaker, Mover` (both EXTENDS PolyNamed) lists
            # PolyNamed once instead of holding two PolyNamed sub-objects, which
            # cannot share an address.
            inherited: set = set()
            if ext:
                parent = self._parent_node(c)
                assert parent is not None and parent.lens_closure is not None, (
                    f"{c.id.name}: parent {ext[0]} is not in this build's world"
                )
                inherited = {e.decl for e in parent.lens_closure if e.decl is not None}
            own = [e for e in c.lens_closure if e.decl is not None and e.decl not in inherited]
            return [tl.lower_base(e, self.u) for e in (*ext, *own)]
        raw = ([c.extends.name] if c.extends else []) + [i.name for i in c.implements]
        return [self._lower_parent_base(b) for b in raw]

    def base_init_name(self, c: ir.IrClass) -> str:
        """Does:    spells the parent as a ctor-initializer names it (`Array<T>(...)`) — the same
                 lowering as the base list, so the two can never spell the parent apart.
        When:    emit_class (the descriptor's parent), and decl_init's emit_init and
                 _synthetic_default_ctor.
        Expects: c: an IrClass with an EXTENDS parent.
        Returns: `tl.lower_base` of the one resolved parent edge; the fused name through
                 _lower_parent_base when the edge is not computed.
        Mutates: nothing.
        Fails:   never.
        Errors:  AssertionError when the class has no parent: a compiler bug, never a user
                 error.
        """
        assert c.extends is not None
        ext = c.extends_resolved
        if ext is not None and len(ext) == 1:
            return tl.lower_base(ext[0], self.u)
        return self._lower_parent_base(c.extends.name)

    def _lower_parent_base(self, b: str) -> str:
        """Does:    lowers the generic type arguments of an EXTENDS/IMPLEMENTS base string to C++
                 form: the IR stores bases in Envzn form (`Foo<binary>`), the `: public`
                 clause needs `Foo<uint8_t>`.
        When:    _class_bases and base_init_name, when the class's resolved edges are not
                 computed.
        Expects: b: the base as written, e.g. `Foo<binary>`.
        Returns: the base with each primitive argument lowered; a type-parameter argument
                 (`Shuffleable<T>`) and a base with no arguments pass through.
        Mutates: nothing.
        Fails:   never; a nested argument comes out wrong (see below).
        Errors:  never.

        FALLBACK ONLY — for an IrClass whose resolved edges are not computed.
        It lowers the top level alone and splits on every comma, so a nested argument comes
        out wrong; `tl.lower_base` is the live path.
        """
        lt = b.find("<")
        if lt < 0 or not b.endswith(">"):
            return b
        base = b[:lt]
        args = [a.strip() for a in b[lt + 1 : -1].split(",")]
        lowered = [primitives.lower(a) or a for a in args]
        return f"{base}<{', '.join(lowered)}>"
