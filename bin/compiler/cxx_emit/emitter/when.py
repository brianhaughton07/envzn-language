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
    """The TypeId a WHEN arm narrows to (`IrWhenImplements.test_type` is a TypeId
    or a ResolvedType)."""
    return test_type if isinstance(test_type, TypeId) else getattr(test_type, "decl", None)


class WhenMixin(_MixinBase):
    def _s_IrWhenImplements(self, s, indent):
        """`WHEN <subj> IMPLEMENTS|IS <Type> {…} ELSE {…}` → C++17
        `if constexpr (PRED) {…} else {…}`. Faithful port of
        emit/emitter.py:_emit_stmt_WhenImplementsStmt (5931-6093). One arm is
        dead per instantiation (constexpr-discarded). While emitting the truthy
        IMPLEMENTS/IS-class arm, push the (subj → named) bound so callee-shape
        emit (parametric clone-wrap) resolves T's methods against the interface."""
        pad = " " * indent
        # Bug #181: a value-subject `WHEN <value> IS <Class>` is RUNTIME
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
            # The bound by identity, for every lookup (qualified lookups, 2026-11-11).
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
        """The class name when `WHEN <value> IS <Class>` needs a RUNTIME
        `dynamic_cast` (Bug #181), else None. Runtime iff: predicate is `IS`,
        the subject is a VALUE (not an enclosing class type-param), and the test
        type is a class — NOT a primitive / GROUP / `PRIMITIVE` / `Inoperative`
        (those stay compile-time `is_same_v` / `is_base_of_v`), and not the
        `IMPLEMENTS` form. A type-param subject is always compile-time."""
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
        """Bug #181 runtime value-subject downcast. `WHEN <subj> IS <Class>`
        over a value of interface static type →
        `if (Class* _ev_narrow_subj = dynamic_cast<Class*>(_ev_ref_of(subj)))
        {…} else {…}`. In the true arm the subject is rebound to the narrowed
        raw pointer so a `subj->classMethod()` resolves against <Class> (the
        rename is honoured by `_e_IrVarRef`'s LOCAL/PARAM path, like the
        FINAL-inline splice rename). `_ev_ref_of` yields the raw `T*` for any
        owning handle (`_ev_unique` / `_ev_shared`)."""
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
        # #48 #1a / Bug #305: read the subject's representation shape decided by
        # build_ir. An OWNING handle is unwrapped to its raw pointer via
        # `_ev_ref_of`; a BORROW subject (a borrowed interface param, an `=@`
        # ref-local) is ALREADY a raw `T*`, so `_ev_ref_of` — which wants an owning
        # handle — must be skipped or clang rejects `'IThing *' is not a class type`.
        is_borrow = getattr(s, "subject_shape", ValueShape.OWNING) is ValueShape.BORROW
        subj_expr = subj if is_borrow else f"_ev_ref_of({subj})"
        # Bug #314: a const borrow subject (`const T*`) needs a `const Concrete*`
        # cast target + narrowed binding — else `dynamic_cast<Concrete*>(const T*)`
        # casts away qualifiers and clang rejects it.
        cq = "const " if (is_borrow and getattr(s, "subject_const", False)) else ""
        # LENS_LOWERING_DESIGN §13 Phase 1: a CLASS subject narrowed to a CLASS
        # (build_ir's `class_lens`) asks the root's `_classname` descriptor; an
        # interface on either side stays `dynamic_cast` until Phase 2.
        class_lens = getattr(s, "class_lens", False)
        if class_lens:
            cast = (
                f"(::ev_is(({subj_expr})->_classname, &{cls_named}::_ev_type)"
                f" ? static_cast<{cq}{cls_named}*>(static_cast<{cq}void*>({subj_expr})) : nullptr)"
            )
        else:
            # Phase 2: an interface is an empty base at offset 0, so every lens is
            # the object's own address and its first word is the tag. The cast goes
            # through `void*` because an interface-to-interface narrowing is a cross
            # cast `static_cast` cannot state; the address is the same either way.
            cast = (
                f"(::ev_is(::ev_tag_of({subj_expr}), &{cls_named}::_ev_type)"
                f" ? static_cast<{cq}{cls_named}*>(static_cast<{cq}void*>({subj_expr}))"
                f" : nullptr)"
            )
            # DEAD-CANDIDATE 2026-11-09 — the RTTI cast, replaced by the tag (Phase 2).
            # Remove after a clean full-suite run:
            #     cast = f"dynamic_cast<{cq}{cls_named}*>({subj_expr})"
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
        """A type-arg inside `Iface<...>`: the tested type-param itself is
        unwrapped to its underlying class (`_ev_underlying_t<T>`) — Bug #71 —
        else emitted as-is. Mirrors `_named_arg` in the first-gen."""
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
        """Member-name list for a GROUP, mirroring bin's `_group_members`
        (BAKED_GROUP_MEMBERS ∪ top-level program groups). None if not a group."""
        if name in primitives.BAKED_GROUP_MEMBERS:
            return list(primitives.BAKED_GROUP_MEMBERS[name])
        gi = self.u.group_of(name)
        return [m.name for m in gi.members] if gi is not None else None

    def _when_member_cpp(self, m: str) -> str:
        """Lower a GROUP member name to its C++ type (bin's emit_type(TypeRef(m))).
        Primitive members lower (`int32`→`int32_t`); others pass through."""
        if primitives.is_primitive(m):
            return primitives.lower(m) or m
        return m

    def _when_cond(self, s) -> tuple[str, bool]:
        """Returns (cond, narrow) for the `if constexpr`. `narrow` = push the
        subject→named bound for the true arm (only an IMPLEMENTS / IS-class match)."""
        tp = s.type_param
        is_type_param = tp in self._cur_class_tparams
        if is_type_param:
            static_t = f"_ev_underlying_t<{tp}>"
        else:
            # Value subject (a local/param named `tp`): its static type is
            # resolved at instantiation via `decltype`, then cv/ref-stripped and
            # underlying-unwrapped — faithful port of emit/emitter.py:5992-5993.
            # The subject's C++ name honours an active FINAL-inline splice rename,
            # matching `_e_IrVarRef`'s LOCAL/PARAM path. (W10093 — the polymorphic
            # value-subject advisory first-gen raises here — is NOT emitted: the
            # evir emitter is diagnostic-free by design; relocate it to an
            # analyzer pass if it is wanted for both backends.)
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
                # (`int32`→`int32_t`, `float32`→`float`) like bin's emit_type.
                # emit/emitter.py:6037 (when-implements-cond-group).
                terms = " || ".join(
                    f"std::is_same_v<{static_t}, _ev_underlying_t<{self._when_member_cpp(m)}>>"
                    for m in gmembers
                )
                cond = f"({terms})" if terms else "false"
            elif primitives.is_primitive(iface):
                low = primitives.lower(iface) or iface
                cond = f"std::is_same_v<{static_t}, _ev_underlying_t<{low}>>"
            else:
                # Flat lenses (Phase 2): an interface inherits nothing in C++, so a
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
