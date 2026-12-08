# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/when.py — WhenMixin — WHEN-IMPLEMENTS runtime type-narrowing emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import os as _os
from typing import TYPE_CHECKING

from compiler.common import primitives
from compiler.common.resolved_type import TypeId, TypeKind, ValueShape


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


# The value-class-backed operator-interface implementers — shared with the
# monomorphizer's WHEN arm selection, so it lives in `primitives` (see there).
_VALUE_CLASS_IFACE_IMPLEMENTERS = primitives.VALUE_CLASS_IFACE_IMPLEMENTERS


def _bound_id(test_type) -> "TypeId | None":
    """Does:    names the type a WHEN arm narrows to, by identity.
    When:    _s_IrWhenImplements and _emit_when_runtime, recording the narrowed bound.
    Expects: test_type: an IrWhenImplements.test_type, a TypeId or a ResolvedType.
    Returns: the TypeId itself, or the ResolvedType's `decl`; None when it has none.
    Mutates: nothing.
    Fails:   None for a type with no declaration.
    Errors:  never.
    """
    return test_type if isinstance(test_type, TypeId) else getattr(test_type, "decl", None)


class WhenMixin(_MixinBase):
    def _s_IrWhenImplements(self, s, indent):
        """Does:    emits `WHEN <subj> IMPLEMENTS|IS <Type> {...} ELSE {...}`: a value subject
                 tested at run time goes to _emit_when_runtime; everything else becomes C++17
                 `if constexpr (PRED) {...} else {...}`, one arm discarded per instantiation.
        When:    statement emit, through node_lowering's IrWhenImplements entry.
        Expects: s: an IrWhenImplements. indent: the statement's column.
        Returns: the statement's C++ text, with empty lines dropped.
        Mutates: while the truthy arm of a narrowing match emits, binds the subject in
                 `_when_bounds` and `_when_bound_ids` to the tested type, so callee-shape emit
                 (parametric clone-wrap) resolves T's methods against it; the prior binding is
                 restored afterwards, also on an exception. With EV_WHEN_VERDICT_ASSERT set,
                 writes an EV_WHEN_VERDICT_MISMATCH line to stderr when build_ir's recorded
                 `resolution` disagrees with this emitter's runtime-or-static decision.
        Fails:   never; the verdict cross-check only measures and never changes the emit.
        Errors:  none of its own; an exception from a nested lowering propagates.

        A value subject's dynamic type is known only at run time, so a compile-time
        `is_base_of_v` test over its static (interface) type discards the true arm, yet C++ still
        type-checks that arm against the interface and rejects every class-specific member.
        """
        pad = " " * indent
        # A value-subject `WHEN <value> IS <Class>` is RUNTIME
        # narrowing — its dynamic type is only known at runtime. A compile-time
        # `if constexpr (is_base_of_v<Class, decltype(value)>)` is wrong here:
        # when `value`'s static type is genuinely the interface, the predicate
        # is statically false, the true arm is discarded — yet C++ still
        # type-checks it against the interface static type and rejects every
        # Class-specific member. Emit a `dynamic_cast` instead.
        rt_cls = self._when_runtime_narrow(s)
        # L1-C cross-check (EV_WHEN_VERDICT_ASSERT): prove build_ir's recorded
        # `resolution` matches this emitter's live runtime-vs-static decision.
        # Measurement-only — reads, never alters emit (golden byte-identical).
        if _os.environ.get("EV_WHEN_VERDICT_ASSERT"):
            recorded = getattr(s, "resolution", None)
            if recorded is not None:
                emit_runtime = rt_cls is not None
                rec_runtime = recorded == "runtime"
                if emit_runtime != rec_runtime:
                    import sys as _sys

                    print(
                        f"EV_WHEN_VERDICT_MISMATCH type_param={s.type_param} "
                        f"test={s.test_type.name} predicate={s.predicate} "
                        f"recorded={recorded} emit_runtime={emit_runtime}",
                        file=_sys.stderr,
                    )
        if rt_cls is not None:
            return self._emit_when_runtime(s, indent, rt_cls)
        cond, narrow = self._when_cond(s)
        out = [f"{pad}if constexpr ({cond}) {{"]
        prior = self._when_bounds.get(s.type_param)
        prior_id = self._when_bound_ids.get(s.type_param)
        if narrow:
            self._when_bounds[s.type_param] = s.test_type.name
            # The bound by identity, for every lookup (qualified lookups).
            self._when_bound_ids[s.type_param] = _bound_id(s.test_type)
        try:
            out.append(self._emit_body(s.then_body, indent + 4))
        finally:
            if narrow:
                if prior is None:
                    self._when_bounds.pop(s.type_param, None)
                else:
                    self._when_bounds[s.type_param] = prior
                if prior_id is None:
                    self._when_bound_ids.pop(s.type_param, None)
                else:
                    self._when_bound_ids[s.type_param] = prior_id
        out.append(f"{pad}}} else {{")
        out.append(self._emit_body(s.else_body, indent + 4))
        out.append(f"{pad}}}")
        return "\n".join(x for x in out if x != "")

    def _when_runtime_narrow(self, s):
        """Does:    decides whether a WHEN needs a run-time narrowing test rather than
                 a compile-time one.
        When:    _s_IrWhenImplements, before choosing the form.
        Expects: s: an IrWhenImplements.
        Returns: the tested type's name when the subject is a VALUE (not a type parameter of the
                 enclosing class) and the test type is not `PRIMITIVE`, a primitive or a GROUP,
                 under either `IS` or `IMPLEMENTS` (both lower to the same run-time test,
                 I.K.iii(b)); None otherwise: those stay compile-time tests.
        Mutates: nothing.
        Fails:   None, as above.
        Errors:  never.
        """
        # A VALUE subject is tested at run time under either keyword: `IS` names a
        # class, `IMPLEMENTS` an interface, and both lower to the same
        # `dynamic_cast` (I.K.iii(b)). A type-parameter subject is compile time.
        tp = s.type_param
        if tp in self._cur_class_tparams:
            return None
        iface = s.test_type.name
        if iface == "PRIMITIVE":
            return None
        if primitives.is_primitive(iface):
            return None
        if self._group_member_names(iface) is not None:
            return None
        return iface

    def _emit_when_runtime(self, s, indent, cls):
        """Does:    emits the run-time downcast of a value subject:
                 `if (Class* _ev_narrow_<subj> = <cast>) {...} else {...}`, where the cast asks
                 the object's tag (`::ev_is`) and yields the narrowed pointer or nullptr.
        When:    _s_IrWhenImplements, when _when_runtime_narrow named a class.
        Expects: s: an IrWhenImplements. indent: the statement's column. cls: the tested type's
                 bare Envzn name.
        Returns: the statement's C++ text. A negated WHEN tests `(<cast>) == nullptr` and binds
                 nothing.
        Mutates: while the true arm emits, renames the subject to the narrowed pointer in
                 `_inline_renames` (honoured by `_e_IrVarRef`'s LOCAL/PARAM path, like the
                 FINAL-inline splice rename) and records the bound in `_when_bounds`,
                 `_when_bound_ids` and `_lens_narrowed`; each is restored afterwards, also on an
                 exception.
        Fails:   never.
        Errors:  none of its own; an exception from a nested lowering propagates.

        A class from a dependency is spelled with its namespace (`mda::TextColumn`), as CREATE
        spells it. An OWNING subject is unwrapped with `_ev_ref_of`; a BORROW
        subject is already a raw `T*` and is used as it is; a const borrow casts to
        `const Concrete*`. A CLASS-to-CLASS narrowing (`class_lens`)
        reads the root's `_classname`; otherwise the tag is read with `::ev_tag_of`, never a
        `dynamic_cast`.
        """
        pad = " " * indent
        subj = self._inline_renames.get(s.type_param, s.type_param)
        # A class from a dependency is spelled with its namespace (`mda::TextColumn`),
        # as CREATE spells it (`_e_IrCreate`); `cls` itself stays bare, because the
        # narrowing bound below is keyed on the Envzn name.
        _tid = _bound_id(s.test_type)
        _ns = getattr(_tid, "namespace", None) or self._wrap_namespace(
            cls, include_kernel=False, module=getattr(_tid, "module", None)
        )
        cls_q = f"{_ns}::{cls}" if _ns else cls
        if s.type_args:
            tp = s.type_param
            cls_named = (
                f"{cls_q}<" + ", ".join(self._when_named_arg(t, tp) for t in s.type_args) + ">"
            )
        else:
            cls_named = cls_q
        # Read the subject's representation shape decided by
        # build_ir. An OWNING handle is unwrapped to its raw pointer via
        # `_ev_ref_of`; a BORROW subject (a borrowed interface param, an `=@`
        # ref-local) is ALREADY a raw `T*`, so `_ev_ref_of` — which wants an owning
        # handle — must be skipped or clang rejects `'IThing *' is not a class type`.
        is_borrow = getattr(s, "subject_shape", ValueShape.OWNING) is ValueShape.BORROW
        subj_expr = subj if is_borrow else f"_ev_ref_of({subj})"
        # A const borrow subject (`const T*`) needs a `const Concrete*`
        # cast target + narrowed binding — else `dynamic_cast<Concrete*>(const T*)`
        # casts away qualifiers and clang rejects it.
        cq = "const " if (is_borrow and getattr(s, "subject_const", False)) else ""
        # A CLASS subject narrowed to a CLASS
        # (build_ir's `class_lens`) asks the root's `_classname` descriptor.
        class_lens = getattr(s, "class_lens", False)
        if class_lens:
            cast = (
                f"(::ev_is(({subj_expr})->_classname, &{cls_named}::_ev_type)"
                f" ? static_cast<{cq}{cls_named}*>(static_cast<{cq}void*>({subj_expr})) : nullptr)"
            )
        else:
            # An interface is an empty base at offset 0, so every lens is
            # the object's own address and its first word is the tag. The cast goes
            # through `void*` because an interface-to-interface narrowing is a cross
            # cast `static_cast` cannot state; the address is the same either way.
            cast = (
                f"(::ev_is(::ev_tag_of({subj_expr}), &{cls_named}::_ev_type)"
                f" ? static_cast<{cq}{cls_named}*>(static_cast<{cq}void*>({subj_expr}))"
                f" : nullptr)"
            )
        out = []
        if s.negated:
            # true arm = "subject is NOT a <Class>" — no narrowing binding.
            out.append(f"{pad}if (({cast}) == nullptr) {{")
            out.append(self._emit_body(s.then_body, indent + 4))
            out.append(f"{pad}}} else {{")
            out.append(self._emit_body(s.else_body, indent + 4))
            out.append(f"{pad}}}")
            return "\n".join(x for x in out if x != "")
        narrowed = f"_ev_narrow_{s.type_param}"
        out.append(f"{pad}if ({cq}{cls_named}* {narrowed} = {cast}) {{")
        prior_rename = self._inline_renames.get(s.type_param)
        prior_bound = self._when_bounds.get(s.type_param)
        prior_bound_id = self._when_bound_ids.get(s.type_param)
        prior_lens = self._lens_narrowed.get(s.type_param)
        self._inline_renames[s.type_param] = narrowed
        self._when_bounds[s.type_param] = cls
        self._when_bound_ids[s.type_param] = _bound_id(s.test_type)
        self._lens_narrowed[s.type_param] = class_lens
        try:
            out.append(self._emit_body(s.then_body, indent + 4))
        finally:
            if prior_lens is None:
                self._lens_narrowed.pop(s.type_param, None)
            else:
                self._lens_narrowed[s.type_param] = prior_lens
            if prior_rename is None:
                self._inline_renames.pop(s.type_param, None)
            else:
                self._inline_renames[s.type_param] = prior_rename
            if prior_bound is None:
                self._when_bounds.pop(s.type_param, None)
            else:
                self._when_bounds[s.type_param] = prior_bound
            if prior_bound_id is None:
                self._when_bound_ids.pop(s.type_param, None)
            else:
                self._when_bound_ids[s.type_param] = prior_bound_id
        out.append(f"{pad}}} else {{")
        out.append(self._emit_body(s.else_body, indent + 4))
        out.append(f"{pad}}}")
        return "\n".join(x for x in out if x != "")

    def _when_named_arg(self, t, tp: str) -> str:
        """Does:    emits one type argument inside `Iface<...>`, unwrapping the tested type
                 parameter itself to its underlying class (`_ev_underlying_t<T>`).
        When:    _emit_when_runtime and _when_cond, for a tested type with type arguments.
        Expects: t: the type argument. tp: the WHEN's subject name.
        Returns: `_ev_underlying_t<...>` around the lowered type when `t` is the bare type
                 parameter `tp`; the lowered type otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an exception from type lowering propagates.
        """
        emitted = self._ty(t)
        head = t.head
        if (
            head.kind is TypeKind.TYPE_PARAM
            and head.decl is not None
            and head.decl.name == tp
            and not head.args
            and not t.is_wrapper
        ):
            return f"_ev_underlying_t<{emitted}>"
        return emitted

    def _group_member_names(self, name: str) -> list | None:
        """Does:    lists a GROUP's member names: a baked group's first, else a group the
                 program declares.
        When:    _when_runtime_narrow and _when_cond.
        Expects: name: a type name.
        Returns: the member names; None when `name` is not a group.
        Mutates: nothing.
        Fails:   None for a non-group.
        Errors:  never.
        """
        if name in primitives.BAKED_GROUP_MEMBERS:
            return list(primitives.BAKED_GROUP_MEMBERS[name])
        gi = self.u.group_of(name)
        return [m.name for m in gi.members] if gi is not None else None

    def _when_member_cpp(self, m: str) -> str:
        """Does:    lowers a GROUP member name to its C++ type.
        When:    _when_cond, building a GROUP membership test.
        Expects: m: a member name.
        Returns: the primitive's C++ type for a primitive (`int32` -> `int32_t`), falling back to
                 `m` when it has none; any other name unchanged.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if primitives.is_primitive(m):
            return primitives.lower(m) or m
        return m

    def _when_cond(self, s) -> tuple[str, bool]:
        """Does:    builds the `if constexpr` predicate for a compile-time WHEN and says whether
                 its true arm narrows the subject.
        When:    _s_IrWhenImplements, for every WHEN _when_runtime_narrow left compile-time.
        Expects: s: an IrWhenImplements.
        Returns: (cond, narrow). The subject's static type is `_ev_underlying_t<T>` for a class
                 type parameter, else its `decltype`, cv/ref-stripped and unwrapped. `IS
                 PRIMITIVE` ORs `is_same_v` over the primitive candidates; `IS` a GROUP ORs
                 `is_same_v` over its members; `IS` a primitive is one `is_same_v`; `IS` any
                 other type, and `IMPLEMENTS`, use `ENVZN::_ev_implements_v`, the IMPLEMENTS form
                 also ORing in the value-class-backed primitives that implement the interface.
                 An empty OR is `false`; a negated `IS` wraps the predicate in `!(...)`. `narrow`
                 is True for IMPLEMENTS and for an un-negated `IS` of a class or interface.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an exception from type lowering propagates.
        """
        tp = s.type_param
        is_type_param = tp in self._cur_class_tparams
        if is_type_param:
            static_t = f"_ev_underlying_t<{tp}>"
        else:
            # Value subject (a local/param named `tp`): its static type is
            # resolved at instantiation via `decltype`, then cv/ref-stripped and
            # underlying-unwrapped.
            # The subject's C++ name honours an active FINAL-inline splice rename,
            # matching `_e_IrVarRef`'s LOCAL/PARAM path. (W10093, the polymorphic
            # value-subject advisory, is NOT emitted here: the emitter is
            # diagnostic-free by design.)
            subj = self._inline_renames.get(tp, tp)
            static_t = f"_ev_underlying_t<std::remove_cvref_t<decltype({subj})>>"
        iface = s.test_type.name
        if s.type_args:
            named = f"{iface}<{', '.join(self._when_named_arg(t, tp) for t in s.type_args)}>"
        else:
            named = iface
        predicate = getattr(s, "predicate", "IMPLEMENTS")
        narrow = False
        if predicate == "IS":
            if iface == "PRIMITIVE":
                # The candidate list (and why opaque / C-ABI types are not on it)
                # is shared with the monomorphizer: `primitives.when_primitive_candidates`.
                terms = " || ".join(
                    f"std::is_same_v<{static_t}, {c}>"
                    for c in primitives.when_primitive_candidates()
                )
                cond = f"({terms})" if terms else "false"
            elif (gmembers := self._group_member_names(iface)) is not None:
                # GROUP membership — exact-match the subject against each declared
                # member, both sides via `_ev_underlying_t`. Members are lowered
                # (`int32`→`int32_t`, `float32`→`float`).
                terms = " || ".join(
                    f"std::is_same_v<{static_t}, _ev_underlying_t<{self._when_member_cpp(m)}>>"
                    for m in gmembers
                )
                cond = f"({terms})" if terms else "false"
            elif primitives.is_primitive(iface):
                low = primitives.lower(iface) or iface
                cond = f"std::is_same_v<{static_t}, _ev_underlying_t<{low}>>"
            else:
                # Flat lenses: an interface inherits nothing in C++, so a
                # subject that is itself an interface answers from its lens set
                # (EV_handles.hpp `_ev_implements_v`), never a silent `false`.
                cond = f"ENVZN::_ev_implements_v<{named}, {static_t}>"
                narrow = not s.negated
            if s.negated:
                cond = f"!({cond})"
        else:
            cond = f"ENVZN::_ev_implements_v<{named}, {static_t}>"
            # A value-class-backed primitive satisfies certain operator-interfaces
            # through its own (synthesized) methods, NOT C++ inheritance — so
            # `is_base_of` misses it. OR those cases in, so a generic
            # `WHEN K IMPLEMENTS <I>` dispatch (e.g. DefaultHasher's Hashable arm)
            # routes the primitive to `key->hash()` etc. decimal128 is exact +
            # cohort-normalized → Hashable / Comparable / Equatable.
            extra = _VALUE_CLASS_IFACE_IMPLEMENTERS.get(iface)
            if extra:
                ors = " || ".join(f"std::is_same_v<{static_t}, {c}>" for c in extra)
                cond = f"({cond} || {ors})"
            narrow = True
        return cond, narrow
