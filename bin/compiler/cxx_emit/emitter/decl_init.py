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
    """Does:    names the function that runs `owner`'s CLEANUP on a `cls` object, one level of
             `cls`'s teardown chain: `_EV_X<class>_<owner>_CLEANUP`.
    When:    emit_cleanup_chain, defining each level; _emit_init_link, undoing the built
             levels when an INIT body panics; decl_class.emit_class, calling the levels from
             the destructor.
    Expects: cls: the concrete IrClass. owner: the IrClass of `cls`'s chain whose CLEANUP
             the level runs.
    Returns: the function name.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an exception from dispatch.owner_symbol propagates.
    """
    from compiler.cxx_emit.names import instance_identifier
    from compiler.cxx_emit.emitter import dispatch

    def ident(node):
        """Does:    gives a class's instance identifier without its `_EV_I` prefix.
        When:    cleanup_name, for `cls` and `owner`.
        Expects: node: an IrClass.
        Returns: the identifier's tail.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an exception from dispatch.owner_symbol propagates.
        """
        return instance_identifier(dispatch.owner_symbol(node))[len("_EV_I") :]

    return f"_EV_X{ident(cls)}_{ident(owner)}_CLEANUP"


def init_helper_name(cls, owner, init) -> str:
    """Does:    names one link of `cls`'s INIT chain, run on a `cls` object:
             `_EV_N<class>_<owner>_INIT_<hash>`.
    When:    emit_init_chain, for the call `_ev_init` makes; _emit_init_link, for the link
             it defines and for the parent link it calls.
    Expects: cls: the concrete IrClass. owner: the IrClass of the chain whose INIT the link
             runs. init: that INIT, or None for the link of an owner that declares none.
    Returns: the function name. The hash is a 64-bit FNV of the INIT's parameter type
             symbols, which separates the overloads; a None `init` hashes differently from
             a zero-parameter INIT.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an exception from dispatch.owner_symbol propagates.
    """
    import re as _re
    from compiler.common.method_symbol import type_symbol
    from compiler.cxx_emit.names import instance_identifier
    from compiler.cxx_emit.emitter import dispatch

    def ident(node):
        """Does:    gives a class's instance identifier without its `_EV_I` prefix.
        When:    init_helper_name, for `cls` and `owner`.
        Expects: node: an IrClass.
        Returns: the identifier's tail.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an exception from dispatch.owner_symbol propagates.
        """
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
        """Does:    builds the world `flat_plan` walks.
        When:    DeclInitMixin._flat_world, once per emitter.
        Expects: by_symbol: every class of the root and its dependencies, by symbol (the
                 emitter's `_class_by_symbol`). root_ids: the TypeIds of the root module's
                 classes. evir: the EvIR whose `dep_body` reads a dependency's sidecar.
        Returns: nothing.
        Mutates: self: stores the three and starts an empty cache of hydrated classes.
        Fails:   never.
        Errors:  never.
        """
        self._by_symbol = by_symbol
        self._root_ids = root_ids  # the root module's classes, by TypeId
        self._evir = evir
        self._done: dict = {}  # hydrated dependency classes, by TypeId

    def __getitem__(self, sym):
        """Does:    looks a class up by symbol: a root-module class as it is, a dependency's with
                 its bodies read from the sidecar.
        When:    flatten.flat_plan through the Mapping protocol; emit_init_chain and
                 _emit_init_link; call_core and decl_class, reading a link's owner.
        Expects: sym: a class's symbol.
        Returns: the IrClass; a dependency's is the hydrated copy, built on the first lookup.
        Mutates: self: caches a dependency class's hydrated copy, by TypeId.
        Fails:   never.
        Errors:  KeyError when `sym` names no class of the build.
        """
        c = self._by_symbol[sym]
        if c.id in self._root_ids:
            return c
        if c.id not in self._done:
            self._done[c.id] = self._hydrate(c)
        return self._done[c.id]

    def __iter__(self):
        """Does:    iterates the world's class symbols.
        When:    the Mapping protocol (`keys()`, `items()`, a for-loop over the world).
        Expects: nothing.
        Returns: an iterator over the symbols.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return iter(self._by_symbol)

    def __len__(self) -> int:
        """Does:    counts the world's class symbols.
        When:    the Mapping protocol (`len`).
        Expects: nothing.
        Returns: the number of symbols, aliases included.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return len(self._by_symbol)

    def _hydrate(self, c):
        """Does:    fills a dependency class's INIT, method and CLEANUP bodies from its sidecar
                 (`EvIR.dep_body`, X22): the `.headers` lowering carries signatures only, and a
                 re-emitted parent body needs the body.
        When:    __getitem__, on the first lookup of a dependency class.
        Expects: c: a dependency's IrClass.
        Returns: a copy of `c` with each body-less INIT, each body-less non-abstract method and
                 an empty CLEANUP replaced by the sidecar's.
        Mutates: nothing.
        Fails:   a member the sidecar does not hold keeps its signature-only form.
        Errors:  none of its own; an exception from the sidecar decode propagates.
        """
        import dataclasses as _dc
        from compiler.evir.facts import MethodId

        def init_of(i):
            """Does:    reads one INIT's body from the sidecar.
            When:    _hydrate, for the class's `init` and each of its `extra_inits`.
            Expects: i: an IrInit, or None.
            Returns: the sidecar's INIT, keyed by owner and parameter types; `i` itself when it is
                     None, already has a body, or the sidecar holds none.
            Mutates: nothing.
            Fails:   `i` unchanged when the sidecar has no body for it.
            Errors:  none of its own; an exception from the sidecar decode propagates.
            """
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
            """Does:    reads one method's body from the sidecar.
            When:    _hydrate, for each of the class's methods.
            Expects: m: an IrMethod.
            Returns: the sidecar's method, keyed by owner, name, parameter types and return types;
                     `m` itself when it already has a body, is abstract, or the sidecar holds none.
            Mutates: nothing.
            Fails:   `m` unchanged when the sidecar has no body for it.
            Errors:  none of its own; an exception from the sidecar decode propagates.
            """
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
        """Does:    gives the emitter's one _FlatWorld, building it on first use.
        When:    _chain_index, emit_init_chain, cleanup_levels and _emit_init_link; call_core
                 and decl_class, which call flat_plan or look up a link's owner.
        Expects: nothing.
        Returns: the _FlatWorld over `_class_by_symbol`, with this module's classes as roots.
        Mutates: self: caches the world in `_flat_world_cache` on the first call.
        Fails:   never.
        Errors:  never.
        """
        w = getattr(self, "_flat_world_cache", None)
        if w is None:
            w = _FlatWorld(self._class_by_symbol, {c.id for c in self.ir.root.classes}, self.ir)
            self._flat_world_cache = w
        return w

    def _init_context(self, init: "ir.IrInit | None", owner: ir.IrClass) -> None:
        """Does:    resets the per-body emit state for an INIT or CLEANUP body.
        When:    emit_init_chain, emit_cleanup_chain, _emit_init_link and emit_init, before a
                 body; decl_class.emit_class, before a value class's constructor forwarder.
        Expects: init: the IrInit whose parameters the body sees, or None (a CLEANUP, or an
                 owner with no INIT). owner: the IrClass whose body is emitted.
        Returns: nothing.
        Mutates: self: sets `_cur_owner` (so implicit-self and shared-field lookups resolve) and
                 `_cur_move_params` from the parameters; clears `_cur_ret_reference` and the
                 ref-var, constant-table, ref-local, const-ref and borrowed-parameter sets.
        Fails:   never.
        Errors:  never.
        """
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
        """Does:    finds a class's position in `c`'s flat chain, root first.
        When:    _emit_init_link, to find the levels built before the one whose body panics.
        Expects: c: the concrete IrClass. k: a class of its chain.
        Returns: the 0-based index; the root is 0.
        Mutates: nothing.
        Fails:   never.
        Errors:  StopIteration when `k` is not in the chain: a compiler bug, never a user
                 error.
        """
        from compiler.evir.flatten import flat_plan

        chain = flat_plan(c, self._flat_world()).chain
        return next(i for i, x in enumerate(chain) if x.id == k.id)

    def emit_init_chain(self, c: ir.IrClass, defs: list) -> None:
        """Does:    emits CREATE's INIT chain for a concrete class `c`: each
                 link a helper on a `c` object that calls its parent's link first (the SUPER
                 arguments, or the implicit `SUPER()`) and then runs its own body, plus one
                 `_ev_init(c*, params)` per INIT of `c` that starts the chain, which
                 `make_ev_unique` calls (EV_handles.hpp).
        When:    decl_class.emit_class, for an object class with no constructor and for a
                 non-generic VALUE CLASS emitted out of line.
        Expects: c: the IrClass. defs: the list that collects the class's out-of-line
                 definitions.
        Returns: nothing.
        Mutates: defs: appends each link's and each `_ev_init`'s definition, a link shared by
                 two INITs once. self: appends their prototypes to `_pending_fn_protos`; resets
                 the per-body state for each; restores `_cur_class` and `_cur_field_renames`
                 and clears `_free_self` at the end, also on an exception.
        Fails:   does nothing for an abstract class.
        Errors:  none of its own; an exception from flat_plan or a body's lowering propagates.

        CREATE is allocation and then the INIT chain, root first
        (`evir/flatten.flat_plan(...).init_chain`). A class with no INIT gets one `_ev_init` with
        no parameters.
        """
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
        """Does:    lists the classes of `c`'s chain that declare a CLEANUP, most-derived first:
                 the order its teardown runs them.
        When:    emit_cleanup_chain; _emit_init_link, for the levels to undo; decl_class.
                 emit_class, for the destructor's calls.
        Expects: c: the concrete IrClass.
        Returns: the IrClasses, empty when no level has a CLEANUP.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an exception from flat_plan propagates.
        """
        from compiler.evir.flatten import flat_plan

        world = self._flat_world()
        plan = flat_plan(c, world)
        return [k for k in reversed(plan.chain) if k.cleanup]

    def emit_cleanup_chain(self, c: ir.IrClass, defs: list) -> None:
        """Does:    emits each CLEANUP of `c`'s chain as a function on a `c` object;
                 the destructor, `c`'s one member, runs them most-derived first.
        When:    decl_class.emit_class, for an object class with no constructor.
        Expects: c: the concrete IrClass. defs: the list that collects the class's out-of-line
                 definitions.
        Returns: nothing.
        Mutates: defs: appends one definition per level, each opening with the drop guard
                 (`ENVZN::_ev_drop_guard`), then the `-debug` frame guard when it is active.
                 self: appends the prototypes to `_pending_fn_protos`; resets the per-body
                 state for each level; restores `_cur_class` and `_cur_field_renames` and
                 clears `_free_self` at the end, also on an exception.
        Fails:   never; a chain with no CLEANUP appends nothing.
        Errors:  none of its own; an exception from a body's lowering propagates.
        """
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
                # The drop guard is the body's first statement: a CLEANUP runs at drop depth
                # above 0 wherever it is called from (the destructor, or an INIT's undo
                # handler), so no wait inside it raises ProgramStop (graceful-exit design, P5).
                guard = "\n        ENVZN::_ev_drop_guard __ev_dg;" + guard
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
        """Does:    emits one link of `c`'s INIT chain: the helper that calls the parent's link,
                 defaults each non-constant `T[,]` field of the level to the empty array of its
                 rank, then runs the level's own INIT body.
        When:    emit_init_chain, once per distinct link.
        Expects: c: the concrete IrClass. q: its out-of-line qualifier. owner: the IrClass whose
                 INIT this link runs. link: the flat plan's InitLink. parent: the previous link,
                 or None for the root. defs: the list that collects the definitions.
        Returns: nothing.
        Mutates: defs: appends the definition. self: appends its prototype to
                 `_pending_fn_protos`; resets the per-body state; sets `_cur_class` to `c` and
                 clears `_cur_field_renames` (SELF is a `c` object, 5d); sets `_free_self` for
                 the body and clears it afterwards.
        Fails:   never; an owner with no INIT gets a link with no body of its own.
        Errors:  none of its own; an exception from a body's lowering propagates.

        The parent's link takes the arguments of the body's explicit SUPER, or none for an
        implicit SUPER. A PANIC in this level's own body leaves the levels below it built, so the
        body runs in a try whose handler calls their CLEANUPs, most-derived first, and rethrows;
        this level never finished, so its own CLEANUP does not run (what C++ did for a
        constructor that threw after its bases).
        """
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
        """Does:    emits an INIT as a C++ constructor: SUPER(args) lifted to the base initializer
                 at the head of the init-list, then every field's default init, then the body.
        When:    decl_class.emit_class, for a class that keeps its constructors: once with
                 `decl_only` and once with `out_of_line` when bodies go out of line, once
                 plainly otherwise.
        Expects: init: the IrInit. owner: its IrClass. decl_only: emit only the in-class
                 declaration. out_of_line: emit the namespace-scope definition.
        Returns: the declaration `Class(params);` (keeping `explicit`); the out-of-line
                 definition `<inline> Class::Class(params) : init {...}` (`explicit` dropped, it
                 is illegal there); or the in-class constructor. The body opens with the
                 `-debug` frame guard when it is active.
        Mutates: self: resets the per-body state; registers the parameters' borrow and const-ref
                 forms.
        Fails:   never.
        Errors:  AssertionError when an explicit SUPER appears in a class with no EXTENDS: a
                 compiler bug, never a user error. An exception from a body's lowering
                 propagates.

        An IMPLICIT SUPER (an INIT that wrote none) is C++'s own default base construction, so
        it is lifted out of the body and not spelled.
        """
        self._init_context(init, owner)
        params = ", ".join(self._init_param(p) for p in init.params)
        explicit_kw = self._init_explicit_kw(init, owner)
        # DECLARATION (out-of-line cutover): `explicit` stays on the decl, the
        # member-init list moves to the definition. No body computed.
        if decl_only:
            return f"    {explicit_kw}{owner.id.name}({params});"
        # SUPER(args) → base init at the head of the init-list, lifted out of the
        # body; then field default-init.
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
        """Does:    builds the field default-init parts of a constructor's init-list: `a{}, b{}`,
                 in member-declaration order.
        When:    emit_init and _synthetic_default_ctor.
        Expects: c: the IrClass.
        Returns: one part per non-constant field, public and internal fields first and private
                 last (the order emit_class declares them, so clang -Wreorder stays quiet and the
                 bytes match); a `T[,]` field starts as the empty array of its rank, never rank 0;
                 every other field, a FIXED_ARRAY included, gets `{}`. A field renamed for a
                 field/method collision uses its renamed spelling.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an exception from type lowering propagates.

        The fixed-array `(N, true)` carve-out is not built yet.
        """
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
        """Does:    emits the zero-argument constructor a class needs beside INITs that all take
                 parameters: the base's default init when the class EXTENDS one, then every
                 field's default init, and an empty body.
        When:    decl_class.emit_class, for a class with non-constant fields and no
                 zero-parameter INIT.
        Expects: c: the IrClass.
        Returns: the in-class constructor line.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an exception from type lowering propagates.
        """
        parts = []
        if c.extends:
            parts.append(f"{self.base_init_name(c)}()")
        parts.extend(self._ctor_field_inits(c))
        return f"    {c.id.name}() : {', '.join(parts)} {{}}"

    def _init_explicit_kw(self, init: ir.IrInit, owner: ir.IrClass) -> str:
        """Does:    decides whether a constructor is `explicit`: one parameter whose type is a
                 DIFFERENT class declared in this module, so no implicit cross-class conversion
                 exists.
        When:    emit_init, and decl_class.emit_class for a value class's constructors.
        Expects: init: the IrInit. owner: its IrClass.
        Returns: "explicit " or "". A wrapper type (array, OPTIONAL, REFERENCE and the rest) or a
                 type with no declaration is never explicit, and neither is a kernel or
                 dependency class parameter such as String, which keeps the legitimate String
                 literal to class conversion.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if len(init.params) != 1:
            return ""
        pt = init.params[0].type
        # Only a bare nominal type
        # can be `explicit`. Wrapper kinds (ARRAY/OPTIONAL/REFERENCE/…) bail.
        if pt.is_wrapper or pt.decl is None:
            return ""
        nm = pt.decl.name
        # `explicit` is gated on the MODULE's class names, so a kernel/dep
        # class param (String, …) is NOT explicit (allows the legitimate String-
        # literal→class implicit conversion). Use the
        # root-module class set, NOT u.classes (which includes kernel String).
        if nm != owner.id.name and nm in self._module_class_names():
            return "explicit "
        return ""

    def _init_param(self, p: ir.IrParam) -> str:
        """Does:    lowers one INIT parameter: a heap-class INIT parameter is ALWAYS const-ref (or
                 `&` under MODIFY) and ignores ownership; every other kind lowers as a METHOD
                 parameter does.
        When:    emit_init_chain, _emit_init_link and emit_init; decl_class.emit_class for a
                 value class's constructors.
        Expects: p: the IrParam.
        Returns: the parameter's C++ declaration.
        Mutates: self: adds the name to `_cur_borrowed_class_params` for a borrowed form (the
                 body passes it on as a pointer, never `.get()`) or to `_cur_const_ref_params`
                 for a const-ref form (a body move goes through const_cast); the METHOD path
                 registers through _param.
        Fails:   never.
        Errors:  none of its own; an exception from type lowering propagates.

        "every heap-class INIT param (T or T?, including String/String?) lowers to
        `const _ev_unique<T>&`" (a locked rule). The ownership contract is still
        honoured, at the body consume site: an owning parameter lowered const-ref is moved through
        a const_cast (see _s_IrAssign). The lowering table decides the INIT-specific shape; this
        site keeps only the bookkeeping that shape implies.
        """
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
        """Does:    resolves the INIT a CREATE calls and gives its parameters, by argument type
                 among the same-arity INITs, as METHOD resolution does.
        When:    expr_index_create._e_IrCreate, shaping the CREATE's arguments.
        Expects: e: an IrCreate.
        Returns: the upstream decision (IrCreate.init_params, read through chosen_init) when one
                 was made; else the only same-arity INIT, or among several the first viable one
                 whose parameter keys all match the arguments exactly, else the first viable (or
                 first) candidate. OCTET type arguments are substituted into the parameters.
        Mutates: nothing.
        Fails:   None for a class with no indexed INIT (a struct, a dependency without one) or no
                 INIT of the call's arity.
        Errors:  none of its own; an exception from type lowering propagates.

        INITs that are NOT VIABLE for the arguments are dropped before any exact-match or
        first-match fallback; otherwise `CREATE Thing(1)` against `INIT(boolean)` +
        `INIT(number)` matched neither key exactly and fell back to the FIRST, so declaration order
        decided which constructor ran. Arguments are peeled of IrCoerce first:
        resolution is about the source argument's own type. (An arity-only first match would
        give a primitive argument to `Logger::LogValue`, whose first INIT is
        `INIT(String value)`, a no-op `std::move`.)
        """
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
            # `e.args` may carry IrCoerce-wrapped scalar crossings —
            # overload resolution is about the SOURCE arg's own type, not
            # whatever a slot it might already be pinned to, so peel first.
            arg_keys = [self._ovl_key(getattr(self._peel_coerce(a), "type", None)) for a in e.args]
            # Drop inits that are NOT VIABLE for these args before any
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
        """Does:    tests whether C++ overload resolution could pick a DIFFERENT INIT than Envzn
                 did for a CREATE, so its arguments must be pinned.
        When:    expr_index_create._e_IrCreate.
        Expects: e: an IrCreate.
        Returns: True when a NUMERIC argument sits in a slot where some same-arity INIT
                 declares a `boolean` parameter; False otherwise, and when the class has no
                 indexed INIT or fewer than two of the call's arity.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Narrowed to the one conflict that actually diverges: C++ ranks int->bool (a standard
        conversion) above int->Number (user-defined), so it silently prefers the boolean
        constructor. Every other CREATE keeps its existing emit byte-for-byte. Arguments are
        peeled of IrCoerce first.
        """
        inits = self._class_inits.get(e.cls)  # #4b: keyed by TypeId (name, module)
        if not inits:
            return False
        n = len(e.args)
        cands = [ini for ini in inits if len(ini.params) == n]
        if len(cands) < 2:
            return False
        # `e.args` may carry IrCoerce-wrapped scalar crossings —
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
