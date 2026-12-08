# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/inline.py — InlineMixin — FINAL-method inlining (splice, inlinability checks).
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import dataclasses as _dc
from typing import TYPE_CHECKING

from compiler.common.resolved_type import TypeKind
from compiler.evir import nodes as ir
from compiler.cxx_emit.emitter.call_free import _params_key


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class InlineMixin(_MixinBase):
    def _inline_target(self, e):
        """The (owner IrClass, callee IrMethod) for a FINAL-class inline splice, or
        None. Mirrors bin's _maybe_inline_method_call gate (emit/emitter.py:3620):
        a ROOT-module FINAL class (dep = forward-decl, deferred), the resolved
        overload is inlinable, non-parametric (V1 scope here). The receiver must be
        a value object (not None / not a static call)."""
        if e.is_foreign:
            return None
        if e.recv is None:
            # Implicit-self call (`.bump()`): bin only inlines it once the
            # enclosing body is ITSELF spliced (the SELF→recv rewrite makes it an
            # explicit-recv call). In an out-of-line body bin emits the plain call,
            # so only inline when we're inside a splice (_inline_recv set).
            # Keyed on KIND, not on `owner is None`. SELF calls now carry their
            # owner (nodes.CallKind), so the old owner-nullability test read every
            # statement-position self-call as "not implicit self" and silently
            # stopped inlining it — golden caught it as bug103Smoke losing its
            # `bump()` splice. A genuine free function / lambda is not inlinable
            # here either, so SELF is exactly the admissible kind.
            if e.kind is not ir.CallKind.SELF or self._inline_recv is None:
                return None
            cls = self._inline_self_class
        else:
            rt = getattr(e.recv, "type", None)
            rt = rt.inner if (rt is not None and rt.kind is TypeKind.REFERENCE) else rt
            if rt is None or rt.decl is None:
                return None
            cls = self._root_class_index.get(rt.decl.name)
        if cls is None or not cls.is_final or cls.type_params:
            return None
        cands = [m for m in cls.methods if m.name == e.callee.name]
        if not cands:
            return None
        # The overload build_ir chose is the callee: when its signature names one
        # of these bodies, that is the body, and nothing below re-picks it.
        decided = (
            [m for m in cands if _params_key(m.params) == _params_key(e.callee.params)]
            if e.callee.params_declared
            else []
        )
        if len(decided) == 1:
            cands = decided
        # arg-type overload pick (mirrors _callee_params); first full match else first.
        #
        # Bug #85, THIRD path. The FINAL-class inliner re-picks the overload itself, and
        # had the same defect as the CREATE and method-call paths: an int literal matched
        # neither `boolean` nor `number` exactly, so the fallback spliced whichever body
        # was DECLARED FIRST. Unlike those two this is not a C++ delegation — the emitter
        # chooses the body directly — but it is the same root: a fallback that ignores
        # whether a candidate is even VIABLE. Drop the non-viable ones first (a numeric arg
        # can never bind a boolean param). No pin is needed: the body is spliced inline, so
        # C++ never re-resolves anything.
        arg_keys = [self._ovl_key(getattr(a, "type", None)) for a in e.args]
        same_arity = [m for m in cands if len(m.params) == len(e.args)]
        viable = [
            m
            for m in same_arity
            if all(self._param_viable(p, ak) for p, ak in zip(m.params, arg_keys))
        ]
        if viable:
            cands = viable
        method = cands[0]
        if len(cands) > 1:
            for m in cands:
                if len(m.params) == len(e.args) and all(
                    self._type_name(getattr(e.args[i], "type", None))
                    in (None, "?", self._type_name(m.params[i].type))
                    for i in range(len(e.args))
                ):
                    method = m
                    break
        # gh #205: never splice a body that reads a PRIVATE field — that puts a
        # private access at the CALL SITE, which C++ rejects once PRIVATE lowers
        # to `private:`. See _body_touches_private_field.
        if self._body_touches_private_field(method.body, cls):
            return None
        return (cls, method) if self._is_inlinable(method) else None

    def _is_inlinable(self, m) -> bool:
        """bin's is_inlinable_method (inline_method.py:164) over the IR: small body
        (≤5 top-level stmts, block-as-one), single non-pipe return, not AUTO, no
        type-params, and no THROW / SUPER / self-recursion / WHEN-IMPLEMENTS."""
        if m.is_auto or m.type_params or m.extra_returns or m.is_pipe_return or len(m.body) > 5:
            return False
        # The stmt-expr splice only handles a single TERMINAL return (converted to
        # the stmt-expr value) or a void body. A method with EARLY returns (e.g. a
        # `for` loop with `return false` + trailing `return true`) needs first-gen's
        # RETURN→assign+goto rewrite (inline_method.transform_returns_for_inline),
        # not yet ported — decline so it emits as a normal call (correct, just not
        # inlined). DEFERRED optimization: port the multi-return goto splice.
        n_ret = self._count_ir_returns(m.body)
        if n_ret > 1:
            return False
        if n_ret == 1 and not (m.body and isinstance(m.body[-1], ir.IrReturn)):
            return False
        if n_ret == 1 and self._returns_owned_self_place(m):
            return False
        return not self._body_has_inline_bailout(m.body, m.name)

    def _returns_owned_self_place(self, m) -> bool:
        """True when the method's RETURN hands back a place rooted at SELF — a
        field, a field of a field, an element of a field — that it does not own
        outright: a class, value class, array, struct or STATUS, anything but a
        scalar.

        The splice yields its RETURN as `std::move(<expr>)` against a NON-const
        receiver, so splicing `RETURN (.inner)` moved the field out of the object
        on a plain read: the second `t->part()` dereferenced an EMPTY handle, and a
        value-class field read back `""` (the #322 probe). The non-inlined method
        is `const`, and its RETURN lowers through `_s_IrReturn`, which copies a
        SELF field — so such a method keeps the ordinary call. A REFERENCE return
        borrows the place and is spliced as before."""
        rt = m.return_type
        if rt is not None and rt.kind is TypeKind.REFERENCE:
            return False
        if m.ref_return_positions and m.ref_return_positions[0]:
            return False
        v = m.body[-1].value
        if v is None:
            return False
        vt = getattr(v, "type", None)
        if vt is not None and not vt.is_wrapper and vt.kind in (TypeKind.PRIMITIVE, TypeKind.ENUM):
            return False
        node = v
        while isinstance(node, (ir.IrFieldRead, ir.IrIndex, ir.IrProvenReadAt)):
            node = node.obj
            if isinstance(node, ir.IrSelf):
                return True
        return False

    def _body_touches_private_field(self, body, cls) -> bool:
        """True when the body reads a field this class declares PRIVATE.

        Splicing such a body into a call site puts a private read OUTSIDE the
        class, which C++ rejects the moment `PRIVATE` actually lowers to
        `private:` (gh #205). Before that it compiled only because a FINAL
        class routed its private section to `public:` for this very reason
        (Bug #27) — so the language's visibility word was enforced nowhere in
        the artifact.

        Suppression is unconditional rather than "only when the call site is
        outside the class", which would need enclosing-class context the inliner
        does not carry. The extra suppression costs ~nothing: these bodies are
        one-line accessors whose definitions sit in the same header, so clang
        inlines them itself at -O3. What is bought is that `PRIVATE` can mean
        `private:`.
        """
        import dataclasses as _dc

        priv = {f.name for f in getattr(cls, "fields", []) or [] if getattr(f, "is_private", False)}
        if not priv:
            return False
        hit = [False]

        def walk(n):
            if hit[0] or n is None:
                return
            if isinstance(n, ir.IrFieldRead) and getattr(n, "field", None) in priv:
                hit[0] = True
                return
            if _dc.is_dataclass(n):
                for f in _dc.fields(n):
                    walk(getattr(n, f.name, None))
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        for s in body:
            walk(s)
        return hit[0]

    def _body_has_inline_bailout(self, body, own_name) -> bool:
        import dataclasses as _dc

        bail = [False]

        def walk(n):
            if bail[0] or n is None:
                return
            if isinstance(n, (ir.IrPanic, ir.IrSuperInit, ir.IrWhenImplements)):
                bail[0] = True
                return
            if (
                isinstance(n, ir.IrCall)
                and isinstance(n.recv, ir.IrSelf)
                and n.callee.name == own_name
            ):
                bail[0] = True
                return  # self-recursion
            if _dc.is_dataclass(n):
                for f in _dc.fields(n):
                    walk(getattr(n, f.name, None))
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        for s in body:
            walk(s)
        return bail[0]

    def _maybe_inline(self, e, *, has_value):
        """Return the FINAL-inline stmt-expr splice for this call, or None."""
        if self._suppress_inline:
            return None
        tgt = self._inline_target(e)
        if tgt is None:
            return None
        cls, method = tgt
        return self._emit_inline_splice(e, cls, method, has_value=has_value)

    def _emit_inline_splice(self, e, cls, method, *, has_value) -> str:
        """Splice a FINAL-class method body inline as a GCC statement-expression
        `({ auto&& _inl_N_recv = (recv); …params…; body; trailing; })`. SELF →
        recv_var, params → `_inl_N_<param>`, no `#line` inside. emit/emitter.py:3733."""
        prefix = f"_inl_{self._inline_counter}_"
        self._inline_counter += 1
        recv_var = f"{prefix}recv"
        # Header (receiver + materialised params) is emitted in the OUTER context.
        recv_cpp = self._self_ref() if e.recv is None else self.emit_expr(e.recv)
        # Member-access separator for SELF inside the splice. `_inl_N_recv` is
        # `auto&&` bound to recv_cpp: if the receiver is value-shaped (a `const T&`
        # ref-var param, a value-class, a singleton) the bound reference is a value
        # → `.`; if it is an owning handle (`_ev_unique<T>`) or a raw REFERENCE
        # pointer it is pointer-shaped → `->`. Computed in the OUTER context (before
        # the swap, where _cur_ref_var_names is still the caller's). Mirrors bin's
        # `receiver_is_ref_var` → registers the hoisted recv as a ref-var so the body
        # uses dot (emit/emitter.py:3816). e.recv None (implicit self / nested inline)
        # inherits the current separator.
        # _receiver_sep already distinguishes a value-reference receiver (a `const
        # T&` ref-var param / a `REFERENCE T` lowered to a value reference — in
        # _cur_ref_var_names → `.`) from a raw-pointer reference / owning handle
        # (→ `->`); recv_cpp = emit_expr(e.recv) is the same expression it keys on.
        recv_sep = self._inline_recv_sep if e.recv is None else self._receiver_sep(e.recv)
        inner = [f"auto&& {recv_var} = ({recv_cpp});"]
        _ops = tuple(getattr(e, "arg_ops", ()) or ())
        for _i, (p, a) in enumerate(zip(method.params, e.args)):
            # The STAMPED ownership op rides along (2026-09-23), exactly as the
            # ordinary call path passes it (call_core `arg()`): without it every
            # spliced argument was re-derived by `_argop_classify` even where
            # normalize_arg_ops had already decided it — a silent re-derivation
            # the fallback census counted as `argop`, twice on the hoist path.
            _op = _ops[_i] if _i < len(_ops) else None
            # PARAM-AWARE, not param-blind (2026-09-16). This bound each argument
            # through `_emit_call_arg`, which cannot see the callee's parameter —
            # so a handle-ABI argument never reached the borrow adapter and the
            # SPLICED body then handed a `const _ev_unique<String>` to a
            # `const String*` parameter.
            #
            # The pipe emitter made exactly this change for exactly this reason
            # (its own note: "PARAM-AWARE args (was a param-blind
            # `_emit_call_arg` map)"); the inliner kept the old form, so the same
            # call compiled or not depending purely on whether the callee was
            # small enough to splice. `String.isLessThan` crossed that threshold
            # the moment two statements were removed from it, and DataValue and
            # Path stopped building.
            raw = self.emit_expr(a)
            adapted = self._emit_method_call_arg(a, p, _op)
            # HOIST THE OWNER WHEN THE BORROW POINTS INTO A TEMPORARY
            # (2026-09-16). `_emit_borrow_arg`'s own docstring states the
            # invariant this splice breaks: "a `.get()` on a TEMPORARY handle is
            # safe: the temporary outlives the full-expression, so it outlives
            # the call." True of a call. NOT true here — the splice decomposes
            # one full-expression into a sequence of statements, so a
            # `make_ev_unique<String>(...).get()` bound to `auto&&` leaves the
            # handle dead at the semicolon and the parameter pointing at freed
            # storage. It compiles, it links, and it silently reads garbage:
            # `"true"->equals("true")` returned FALSE, which is how
            # conversionSmoke caught it.
            #
            # `auto&&` DOES extend a temporary bound directly to it, so binding
            # the unadapted argument first gives the borrow something
            # block-scoped to point at. Only when the argument can BE a
            # temporary: an IrVarRef / IrSelf / IrFieldRead names storage that
            # already outlives the splice (the same node test the ADDRESS_OF
            # arm uses for the same reason), and an argument the adapter passes
            # through unchanged has nothing to dangle.
            if adapted != raw and not isinstance(
                self._peel_coerce(a), (ir.IrVarRef, ir.IrSelf, ir.IrFieldRead)
            ):
                own = f"{prefix}{p.name}__own"
                inner.append(f"auto&& {own} = ({raw});")
                self._expr_override = (a, own)
                try:
                    adapted = self._emit_method_call_arg(a, p, _op)
                finally:
                    self._expr_override = None
            inner.append(f"auto&& {prefix}{p.name} = ({adapted});")
        # Body params + locals are renamed with the splice prefix (collision-free).
        renames = {p.name: f"{prefix}{p.name}" for p in method.params}
        for nm in self._collect_let_names(method.body):
            renames[nm] = f"{prefix}{nm}"
        # LABELS TOO (2026-09-17). A C++ label is FUNCTION-scoped, so splicing a
        # labelled method twice into one caller emitted `_ev_brk_<name>:` twice
        # and clang refused the redefinition. Locals were prefixed here from the
        # start; labels were the one binding class left out.
        for nm in self._collect_label_names(method.body):
            renames[nm] = f"{prefix}{nm}"
        saved = (
            self._inline_recv,
            self._inline_renames,
            self._suppress_line,
            self._inline_self_class,
            self._inline_recv_sep,
        )
        self._inline_recv = recv_var
        self._inline_renames = renames
        self._inline_self_class = cls
        self._inline_recv_sep = recv_sep
        self._suppress_line = True
        try:
            body = method.body
            n_ret = self._count_ir_returns(body)
            single_terminal = n_ret == 1 and body and isinstance(body[-1], ir.IrReturn)
            if single_terminal:
                for s in body[:-1]:
                    inner.append(self.emit_stmt(s, 0))
                term = body[-1]
                # gh #362: a DISCARDED result drops the terminal RETURN, so the body
                # before it is the whole splice. If that body ends in a value-array
                # element write, the stmt-expr would yield the non-copyable _Ref
                # proxy; end it with a void no-op, as the Bug #158 arm below does.
                if (
                    not (has_value and term.value is not None)
                    and len(body) > 1
                    and isinstance(body[-2], ir.IrIndexAssign)
                ):
                    inner.append("(void)0;")
                if has_value and term.value is not None:
                    is_ref = (
                        method.return_type is not None
                        and method.return_type.kind is TypeKind.REFERENCE
                    ) or bool(method.ref_return_positions and method.ref_return_positions[0])
                    # A REFERENCE-returning method's RETURN must lower through the
                    # reference-source machinery (owning field → `.get()` borrow),
                    # exactly as the non-inlined path does in _s_IrReturn. Emitting
                    # the raw return expr here would yield the owning `_ev_unique<…>`
                    # BY VALUE → a copy of a move-only handle (deleted ctor). Bug
                    # surfaced by Logger `fieldsRef()` (RETURNS REFERENCE Array[Field],
                    # `RETURN (.fields)`) inlined at a `=@` binding, 2026-06-17.
                    if is_ref:
                        inner.append(f"({self.emit_expr(term.value)});")
                    else:
                        inner.append(f"(std::move({self.emit_expr(term.value)}));")
            else:
                for s in body:
                    inner.append(self.emit_stmt(s, 0))
                # Bug #158: a void method ending in a value-array element write
                # (`arr[i] = v`) yields the non-copyable _Ref proxy; terminate with
                # a void no-op so the stmt-expr yields void. emit/emitter.py:3969.
                if body and isinstance(body[-1], ir.IrIndexAssign):
                    inner.append("(void)0;")
        finally:
            (
                self._inline_recv,
                self._inline_renames,
                self._suppress_line,
                self._inline_self_class,
                self._inline_recv_sep,
            ) = saved
        return "({ " + " ".join(inner) + " })"

    def _collect_label_names(self, body) -> list:
        """Every LABEL declared anywhere in an inline body — nested, unlike the
        top-level-only `IrLet` sweep, because a label may sit at any depth."""
        out: list = []

        def walk(n):
            if n is None:
                return
            if _dc.is_dataclass(n):
                nm = getattr(n, "label", None)
                if nm and type(n).__name__ not in ("IrBreak", "IrContinue"):
                    out.append(nm)
                for fld in _dc.fields(n):
                    walk(getattr(n, fld.name, None))
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(list(body or ()))
        return out

    def _collect_let_names(self, body) -> list:
        """Top-level IrLet names in an inline body (for prefix-renaming)."""
        return [s.name for s in body if isinstance(s, ir.IrLet)]

    def _count_ir_returns(self, body) -> int:
        import dataclasses as _dc

        cnt = [0]

        def walk(n):
            if n is None:
                return
            if isinstance(n, ir.IrReturn):
                cnt[0] += 1
            if _dc.is_dataclass(n):
                for f in _dc.fields(n):
                    walk(getattr(n, f.name, None))
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        for s in body:
            walk(s)
        return cnt[0]
