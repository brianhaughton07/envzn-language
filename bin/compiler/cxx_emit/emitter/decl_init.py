# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/decl_init.py — DeclInitMixin — constructor (INIT) emit + ctor field inits.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from compiler.cxx_emit import names as nm
from compiler.evir import nodes as ir
from compiler.common.method_symbol import type_symbol
from compiler.evir.shape_queries import chosen_init
from compiler.cxx_emit import type_lowering as tl
from compiler.common.resolved_type import TypeKind


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


def cleanup_name(cls, owner) -> str:
    """`_EV_X<class>_<owner>_CLEANUP` — `owner`'s CLEANUP, one level of `cls`'s
    teardown chain, run on a `cls` object (Phase 3, §2.4)."""
    from compiler.cxx_emit.names import instance_identifier
    from compiler.cxx_emit.emitter import dispatch

    def ident(node):
        return instance_identifier(dispatch.owner_symbol(node))[len("_EV_I") :]

    return f"_EV_X{ident(cls)}_{ident(owner)}_CLEANUP"


def init_helper_name(cls, owner, init) -> str:
    """`_EV_N<class>_<owner>_INIT_<hash>` — one link of `cls`'s INIT chain: the INIT
    `owner` declares (or the no-INIT link of an owner that declares none), run on a
    `cls` object (Phase 3, LENS_LOWERING_DESIGN §2.4). The hash is of the INIT's
    parameter types, which separates the overloads."""
    import re as _re
    from compiler.common.method_symbol import type_symbol
    from compiler.cxx_emit.names import instance_identifier
    from compiler.cxx_emit.emitter import dispatch

    def ident(node):
        return instance_identifier(dispatch.owner_symbol(node))[len("_EV_I") :]

    sig = ",".join(type_symbol(p.type) for p in (init.params if init is not None else ()))
    sig = dispatch.unrename(_re.sub(r"\b\w+:(?=_EV_I)", "", sig))
    h = dispatch._fnv64(("" if init is None else "INIT") + "(" + sig + ")")
    return f"_EV_N{ident(cls)}_{ident(owner)}_INIT_{h:016x}"


class _FlatWorld(Mapping):
    """The world `flat_plan` walks, by class symbol: this module's classes as they
    are, a dependency's with its INIT, method and CLEANUP bodies read from its
    sidecar (`EvIR.dep_body`, X22) — the `.headers` lowering of a dependency
    carries signatures only, and a re-emitted parent body needs the body."""

    def __init__(self, by_symbol: dict, root_ids: set, evir) -> None:
        self._by_symbol = by_symbol
        self._root_ids = root_ids  # the root module's classes, by TypeId
        self._evir = evir
        self._done: dict = {}  # hydrated dependency classes, by TypeId

    def __getitem__(self, sym):
        c = self._by_symbol[sym]
        if c.id in self._root_ids:
            return c
        if c.id not in self._done:
            self._done[c.id] = self._hydrate(c)
        return self._done[c.id]

    def __iter__(self):
        return iter(self._by_symbol)

    def __len__(self) -> int:
        return len(self._by_symbol)

    def _hydrate(self, c):
        import dataclasses as _dc
        from compiler.evir.facts import MethodId

        def init_of(i):
            if i is None or i.body:
                return i
            got = self._evir.dep_body(
                MethodId(
                    owner=c.id,
                    name="INIT",
                    params_declared=True,
                    params=tuple(p.type for p in i.params),
                )
            )
            return got if got is not None else i

        def method_of(m):
            if m.body or m.is_abstract:
                return m
            returns = tuple([m.return_type, *(p.type for p in (m.extra_returns or ()))])
            got = self._evir.dep_body(
                MethodId(
                    owner=c.id,
                    name=m.name,
                    params_declared=True,
                    params=tuple(p.type for p in m.params),
                    returns=returns,
                )
            )
            return got if got is not None else m

        cleanup = c.cleanup
        if not cleanup:
            got = self._evir.dep_body(MethodId(owner=c.id, name="~CLEANUP", params_declared=True))
            cleanup = got if got else cleanup
        return _dc.replace(
            c,
            init=init_of(c.init),
            extra_inits=tuple(init_of(i) for i in c.extra_inits),
            methods=tuple(method_of(m) for m in c.methods),
            cleanup=cleanup,
        )


class DeclInitMixin(_MixinBase):
    def _flat_world(self) -> "_FlatWorld":
        w = getattr(self, "_flat_world_cache", None)
        if w is None:
            w = _FlatWorld(self._class_by_symbol, {c.id for c in self.ir.root.classes}, self.ir)
            self._flat_world_cache = w
        return w

    def _init_context(self, init: "ir.IrInit | None", owner: ir.IrClass) -> None:
        self._cur_owner = owner  # so _self_field_is_shared / implicit-self resolve
        self._cur_move_params = self._move_param_names(init.params if init is not None else ())
        self._cur_ret_reference = False
        self._cur_ref_var_names = set()
        self._cur_const_tables: set[str] = set()  # CONSTANT T[] locals: C arrays of their cells
        self._cur_ref_locals = (
            set()
        )  # `=@`-bound reference LOCALS (raw T*) — deref `(*m)` on a value write
        self._cur_const_ref_params = set()
        self._cur_borrowed_class_params = set()

    def _chain_index(self, c: ir.IrClass, k: ir.IrClass) -> int:
        from compiler.evir.flatten import flat_plan

        chain = flat_plan(c, self._flat_world()).chain
        return next(i for i, x in enumerate(chain) if x.id == k.id)

    def emit_init_chain(self, c: ir.IrClass, defs: list) -> None:
        """Phase 3, step 5c: CREATE is allocation and then the INIT chain, root
        first (§2.4, `evir/flatten.flat_plan(...).init_chain`). For each INIT of a
        concrete class `c`, every link of its chain is a helper on a `c` object —
        it calls its parent's link first (the SUPER arguments, or the implicit
        `SUPER()`), then runs its own body — and `_ev_init(c*, params)` starts the
        chain: what `make_ev_unique` calls (EV_handles.hpp). Prototypes go with the
        class's (`_pending_fn_protos`); definitions with its bodies (`defs`)."""
        from compiler.evir.flatten import flat_plan

        if c.is_abstract:
            return
        world = self._flat_world()
        plan = flat_plan(c, world)
        q = self._outofline_qual(c)
        tops: list = [i for i in (c.init, *c.extra_inits) if i is not None] or [None]
        done: set = set()
        saved = (self._cur_class, self._cur_field_renames)
        try:
            for top in tops:
                chain = plan.init_chain(top)
                for k, link in enumerate(chain):
                    key = (
                        link.owner,
                        tuple(type_symbol(p.type) for p in link.init.params)
                        if link.init is not None
                        else None,
                    )
                    if key in done:
                        continue
                    done.add(key)
                    owner = world[link.owner]
                    parent = chain[k - 1] if k > 0 else None
                    self._emit_init_link(c, q, owner, link, parent, defs)
                self._init_context(top, c)
                self._cur_class = c
                params = ", ".join(self._init_param(p) for p in (top.params if top else ()))
                fwd = ", ".join(
                    f"static_cast<decltype({p.name})&&>({p.name})"
                    for p in (top.params if top else ())
                )
                head = f"void _ev_init({q}* _self" + (f", {params}" if params else "") + ")"
                self._pending_fn_protos.append(head + ";")
                defs.append(
                    f"{self._definition_kw()}{head} {{\n        "
                    f"{init_helper_name(c, c, top)}(_self{', ' + fwd if fwd else ''});\n    }}"
                )
        finally:
            self._cur_class, self._cur_field_renames = saved
            self._free_self = False

    def cleanup_levels(self, c: ir.IrClass) -> list:
        """The classes of `c`'s chain that declare a CLEANUP, most-derived first:
        the order its teardown runs them (§2.4)."""
        from compiler.evir.flatten import flat_plan

        world = self._flat_world()
        plan = flat_plan(c, world)
        return [k for k in reversed(plan.chain) if k.cleanup]

    def emit_cleanup_chain(self, c: ir.IrClass, defs: list) -> None:
        """Phase 3 (C7): each CLEANUP of `c`'s chain is a function on a `c` object;
        the destructor, `c`'s one member, runs them most-derived first. Prototypes
        with the class's (`_pending_fn_protos`), definitions with its bodies."""
        q = self._outofline_qual(c)
        saved = (self._cur_class, self._cur_field_renames)
        try:
            for owner in self.cleanup_levels(c):
                self._init_context(None, owner)
                self._cur_class = c  # SELF is a `c` object (5d)
                self._cur_field_renames = {}
                head = f"void {cleanup_name(c, owner)}({q}* _self)"
                self._pending_fn_protos.append(head + ";")
                self._free_self = True
                body = self._emit_body(owner.cleanup, 8)
                self._free_self = False
                guard = (
                    self._frame_guard(
                        f"{owner.id.name}.CLEANUP", getattr(owner.cleanup[0], "span", owner.span)
                    )
                    if owner.cleanup
                    else ""
                )
                defs.append(
                    f"{self._library_kw(owner.cleanup)}{head} {{"
                    + guard
                    + ("\n" + body if body else "")
                    + "\n    }"
                )
        finally:
            self._cur_class, self._cur_field_renames = saved
            self._free_self = False

    def _emit_init_link(self, c, q: str, owner: ir.IrClass, link, parent, defs: list) -> None:
        init = link.init
        self._init_context(init, owner)
        self._cur_class = c  # SELF is a `c` object (5d)
        self._cur_field_renames = {}
        params = ", ".join(self._init_param(p) for p in (init.params if init else ()))
        name = init_helper_name(c, owner, init)
        head = f"void {name}({q}* _self" + (f", {params}" if params else "") + ")"
        self._pending_fn_protos.append(head + ";")
        self._free_self = True
        lines = []
        guard = self._frame_guard(
            f"{owner.id.name}.INIT", init.span if init is not None else owner.span
        )
        if guard:
            lines.append(guard.lstrip("\n"))
        if parent is not None:
            sup = next(
                (
                    s
                    for s in (init.body if init else ())
                    if isinstance(s, ir.IrSuperInit) and not s.implicit
                ),
                None,
            )
            args = ", ".join(self.emit_expr(a) for a in sup.args) if sup is not None else ""
            pname = init_helper_name(c, self._flat_world()[parent.owner], parent.init)
            lines.append(f"        {pname}(_self{', ' + args if args else ''});")
        for f in owner.fields:
            ft = getattr(f, "type", None)
            if not f.is_constant and ft is not None and ft.kind is TypeKind.NDARRAY:
                # a `T[,]` field starts as the empty array of its rank, never rank 0
                lines.append(f"        _self->{nm.cxx_spelling(f)} = {self._nd_empty(ft)};")
        body = (
            self._emit_body(tuple(st for st in init.body if not isinstance(st, ir.IrSuperInit)), 8)
            if init is not None
            else ""
        )
        self._free_self = False
        # A PANIC in this level's own body: the levels below it are built, so their
        # CLEANUPs run, most-derived first; this level never finished, so its own
        # does not (what C++ did for a constructor that threw after its bases).
        below = [
            k
            for k in self.cleanup_levels(c)
            if k is not owner and self._chain_index(c, k) < self._chain_index(c, owner)
        ]
        if body and below:
            undo = " ".join(f"{cleanup_name(c, k)}(_self);" for k in below)
            lines.append("        try {")
            lines.append("\n".join("    " + ln for ln in body.split("\n")))
            lines.append(f"        }} catch (...) {{ {undo} throw; }}")
        elif body:
            lines.append(body)
        _kw = self._library_kw(init.body if init is not None else ())
        defs.append(f"{_kw}{head} {{" + ("\n" + "\n".join(lines) if lines else "") + "\n    }")

    def emit_init(
        self,
        init: ir.IrInit,
        owner: ir.IrClass,
        *,
        decl_only: bool = False,
        out_of_line: bool = False,
    ) -> str:
        self._init_context(init, owner)
        params = ", ".join(self._init_param(p) for p in init.params)
        explicit_kw = self._init_explicit_kw(init, owner)
        # DECLARATION (out-of-line cutover): `explicit` stays on the decl, the
        # member-init list moves to the definition. No body computed.
        if decl_only:
            return f"    {explicit_kw}{owner.id.name}({params});"
        # SUPER(args) → base init at the head of the init-list, lifted out of the
        # body; then field default-init. emit/emitter.py:8116.
        # An IMPLICIT SUPER (an INIT that wrote none) is C++'s own default base
        # construction, so it is lifted out of the body and not spelled.
        super_stmts = [s for s in init.body if isinstance(s, ir.IrSuperInit) and not s.implicit]
        body = tuple(s for s in init.body if not isinstance(s, ir.IrSuperInit))
        init_parts = []
        if super_stmts:
            assert owner.extends is not None  # a SUPER(...) call implies EXTENDS
            args = ", ".join(self.emit_expr(a) for a in super_stmts[0].args)
            init_parts.append(f"{self.base_init_name(owner)}({args})")
        init_parts.extend(self._ctor_field_inits(owner))
        init_list = (" : " + ", ".join(init_parts)) if init_parts else ""
        body_str = self._emit_body(body, 8)
        guard = self._frame_guard(f"{owner.id.name}.INIT", init.span)
        if guard:
            body_str = guard.lstrip("\n") + ("\n" + body_str if body_str else "")
        if out_of_line:
            # DEFINITION at namespace scope: `inline Class::Class(params) : init {…}`
            # — `inline` (header ODR), qualified name, init-list rides the def,
            # `explicit` dropped (illegal out-of-line).
            head = (
                f"{self._definition_kw()}{self._outofline_qual(owner)}::"
                f"{owner.id.name}({params}){init_list} {{"
            )
            return head + ("\n" + body_str if body_str else "") + "\n    }"
        head = f"    {explicit_kw}{owner.id.name}({params}){init_list} {{"
        return head + ("\n" + body_str if body_str else "") + "\n    }"

    def _ctor_field_inits(self, c: ir.IrClass) -> list:
        """Field default-init parts for a ctor init-list: `a{}, b{}` in field
        order. Mirrors emit/emitter.py:8123. The Bug #164 fixed-array `(N, true)`
        carve-out is deferred — a FIXED_ARRAY field raises rather than silently
        emit `{}` (which would build an N-element array)."""
        # The init-list must follow MEMBER-DECLARATION order, which is the bucketed
        # order (public/internal fields first, private last — same as emit_class),
        # NOT raw source order, or clang -Wreorder fires and the bytes differ.
        non_const = [f for f in c.fields if not f.is_constant]
        ordered = [f for f in non_const if not f.is_private] + [
            f for f in non_const if f.is_private
        ]
        out = []
        for f in ordered:
            name = self._cur_field_renames.get(f.name) or nm.cxx_spelling(f)
            ft = getattr(f, "type", None)
            if ft is not None and ft.kind is TypeKind.NDARRAY:
                # a `T[,]` field starts as the empty array of its rank, never rank 0
                out.append(f"{name}({self._nd_empty(ft)})")
                continue
            out.append(f"{name}{{}}")
        return out

    def _synthetic_default_ctor(self, c: ir.IrClass) -> str:
        parts = []
        if c.extends:
            parts.append(f"{self.base_init_name(c)}()")
        parts.extend(self._ctor_field_inits(c))
        return f"    {c.id.name}() : {', '.join(parts)} {{}}"

    def _init_explicit_kw(self, init: ir.IrInit, owner: ir.IrClass) -> str:
        """`explicit ` for a single-param ctor whose sole param is a DIFFERENT
        declared class (no implicit cross-class conversion). emit/emitter.py:8107."""
        if len(init.params) != 1:
            return ""
        pt = init.params[0].type
        # bin checks `not is_array and not is_optional` — only a bare nominal type
        # can be `explicit`. Wrapper kinds (ARRAY/OPTIONAL/REFERENCE/…) bail.
        if pt.is_wrapper or pt.decl is None:
            return ""
        nm = pt.decl.name
        # bin gates `explicit` on `_ptn in self._field_types` — a dict keyed by
        # MODULE class name (`{c.name: …}` over program.classes) — so a kernel/dep
        # class param (String, …) is NOT explicit (allows the legitimate String-
        # literal→class implicit conversion). emit/emitter.py:8495. Use the
        # root-module class set, NOT u.classes (which includes kernel String).
        if nm != owner.id.name and nm in self._module_class_names():
            return "explicit "
        return ""

    def _init_param(self, p: ir.IrParam) -> str:
        """INIT/ctor param lowering — differs from a METHOD param in ONE branch:
        a heap-class INIT param is ALWAYS const-ref (or `&` under MODIFY); it
        IGNORES ownership (no by-value owning handle). emit/emitter.py:_emit_init_param
        — "every heap-class INIT param (T or T?, including String/String?) lowers
        to `const _ev_unique<T>&`" (LOCKED 2026-05-12 §17). The ownership contract is
        still honoured, but at the body consume site: an owning param lowered
        const-ref is moved via a const_cast (see _s_IrAssign). All other kinds
        (value-class / array / `_cxx*` / scalar / brace / REFERENCE / variadic /
        force-const-ref) lower identically to a method param → delegate."""
        # The INIT-specific shape is decided by the lowering table; this site owns
        # only the caller-side bookkeeping the shape implies. None ⇒ no INIT-
        # specific form, so use the METHOD form (and its registrations) via _param.
        decl, _rv, reg = tl.lower_param_ctx(p, self.u, tl.PARAM_INIT)
        if decl is None:
            return self._param(p)
        if reg == "borrowed":
            # The INIT body must treat it as a pointer — `CREATE Socket(hostname)`
            # passes it through, not `hostname.get()` (`.get()` on a pointer is
            # invalid; the `.host := hostname->clone()` field-init already knows).
            self._cur_borrowed_class_params.add(p.name)
        elif reg == "const_ref":
            self._cur_const_ref_params.add(p.name)  # const-ref ⇒ body move uses const_cast
        return decl

    def _init_params(self, e):
        """The resolved INIT params for a CREATE, or None (struct / dep without an
        indexed INIT / no arity match). Among the same-arity inits, resolve by
        ARG TYPE — mirroring the arg-type-aware METHOD resolution. (Wart sweep:
        this was arity-only first-match, mirroring a frozen-`bin` wart for the
        byte-match metric — it picked the FIRST same-arity init for ANY arg, so a
        primitive arg to a multi-arity-1-overload class like `Logger::LogValue`
        — whose first init is `INIT(String value)` — got a cosmetic no-op
        `std::move`. With byte-matching retired, evir resolves correctly.)"""
        inits = self._class_inits.get(e.cls)  # #4b: keyed by TypeId (name, module)
        if not inits:
            return None
        # The overload decision, when one was made upstream (IrCreate.init_params):
        # read, never ranked again here.
        decided = chosen_init(e, inits)
        if decided is not None:
            return self._subst_octet_params(decided.params, getattr(e, "type", None))
        n = len(e.args)
        candidates = [ini for ini in inits if len(ini.params) == n]
        if not candidates:
            return None
        if len(candidates) > 1:
            # Phase 4d.1: `e.args` may carry IrCoerce-wrapped scalar crossings —
            # overload resolution is about the SOURCE arg's own type, not
            # whatever a slot it might already be pinned to, so peel first.
            arg_keys = [self._ovl_key(getattr(self._peel_coerce(a), "type", None)) for a in e.args]
            # Bug #85: drop inits that are NOT VIABLE for these args before any
            # exact-match or first-match fallback. Without this, `CREATE Thing(1)`
            # against `INIT(boolean)` + `INIT(number)` matched neither key exactly
            # and fell back to the FIRST init — declaration order deciding which
            # constructor a program calls.
            viable = [
                ini
                for ini in candidates
                if all(self._param_viable(p, ak) for p, ak in zip(ini.params, arg_keys))
            ]
            if viable:
                candidates = viable
            for ini in candidates:
                if all(self._param_key_matches(p, ak) for p, ak in zip(ini.params, arg_keys)):
                    return self._subst_octet_params(ini.params, getattr(e, "type", None))
        # single overload, or no exact arg-type match
        return self._subst_octet_params(candidates[0].params, getattr(e, "type", None))

    def _init_needs_pin(self, e) -> bool:
        """True when C++ overload resolution could pick a DIFFERENT init than Envzn did,
        and the args must therefore be pinned (Bug #85).

        Narrowed to the one conflict that actually diverges: a NUMERIC argument in a slot
        where some same-arity init declares a `boolean` param. C++ ranks int->bool (a
        standard conversion) above int->Number (user-defined), so it silently prefers the
        boolean constructor. Every other CREATE keeps its existing emit byte-for-byte.
        """
        inits = self._class_inits.get(e.cls)  # #4b: keyed by TypeId (name, module)
        if not inits:
            return False
        n = len(e.args)
        cands = [ini for ini in inits if len(ini.params) == n]
        if len(cands) < 2:
            return False
        # Phase 4d.1: `e.args` may carry IrCoerce-wrapped scalar crossings —
        # overload resolution is about the SOURCE arg's own type, not
        # whatever a slot it might already be pinned to, so peel first.
        arg_keys = [self._ovl_key(getattr(self._peel_coerce(a), "type", None)) for a in e.args]
        for ini in cands:
            for p, ak in zip(ini.params, arg_keys):
                pk = self._ovl_key(getattr(p, "type", None))
                if (
                    self._prim_kind(pk) == "boolean"
                    and self._prim_kind(ak) in self._NUMERIC_ARG_KINDS
                ):
                    return True
        return False
