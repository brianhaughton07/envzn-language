# ─────────────────────────────────────────────────────────────────────────────
# compiler/driver/foreign_resolution.py — a dependency's FOREIGN name, `.headers`
# first, then `.evir` (plan Phase 5; Brian, 2026-10-14).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.driver.foreign_resolution
#
# A substrate `FOREIGN BIND` is never published in `.headers`: it is internal
# detail a developer must not see. A dependency's template body still calls them
# directly (`Mutex[T]` → `FOREIGN::ev_mutex_lock`), and a consumer that
# instantiates that template has to type the call. The rule: look in the
# dependency's `.headers` first; if the name is not there, look in its `.evir`,
# which carries every bind the module declares (`IrModule.foreign_binds`).
#
# WHY HERE. Both answers are dependency ARTIFACTS, and `driver/` is the one
# package allowed to read both `.headers` (a parsed Program) and `.evir` (a
# `SidecarIndex`). The analyzer receives the resolver as a callable and never
# learns where an answer came from beyond `ForeignDecl.resolved_from`.
#
# THE CONVERSION REFUSES WHAT IT DOES NOT MODEL. An `IrForeignBind` carries
# ResolvedTypes; the analyzer reads TypeRefs. A FOREIGN signature is narrow
# (primitives, String/ByteBuffer, opaque and FOREIGN_TYPE handles, arrays of
# those, a REFERENCE to one), and anything outside that set returns None, which
# the caller treats as "unavailable" — never a guessed TypeRef.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.common.ast_nodes import ForeignDecl, Param, TypeRef
from compiler.common.resolved_type import RefShape, TypeKind

_NOMINAL = {
    TypeKind.PRIMITIVE,
    TypeKind.CLASS,
    TypeKind.VALUE_CLASS,
    TypeKind.STRUCT,
    TypeKind.ENUM,
    TypeKind.INTERFACE,
    TypeKind.FOREIGN_OPAQUE,
    TypeKind.FOREIGN_CONCRETE,
    TypeKind.STATUS,
}


def _typeref(rt) -> TypeRef | None:
    """The TypeRef a FOREIGN signature slot was written as, or None."""
    if rt is None:
        return None
    if rt.kind is TypeKind.VOID:
        return TypeRef(name="void")
    if rt.kind is TypeKind.TYPE_PARAM and rt.decl is not None:
        # a generic bind's own `T` (`LOAD T out`, `LAYOUT OF T`; §16, §19.2)
        return TypeRef(name=rt.decl.name)
    if rt.kind in _NOMINAL and rt.decl is not None and not rt.args:
        # `UNSAFE.MUTEX` is `MUTEX` with an adjective; dropping it named a type that
        # does not exist (E2103 in every consumer of `Mutex[T]`).
        return TypeRef(name=rt.decl.name, runtime_adjectives=sorted(a.name for a in rt.adjectives))
    if rt.kind is TypeKind.ARRAY and len(rt.args) == 1:
        inner = _typeref(rt.args[0])
        if inner is None or inner.is_array:
            return None
        inner.is_array = True
        return inner
    if (
        rt.kind is TypeKind.REFERENCE
        and len(rt.args) == 1
        and rt.ref_shape in (RefShape.IMMUT, RefShape.MUTABLE)
    ):
        inner = _typeref(rt.args[0])
        if inner is None:
            return None
        if rt.ref_shape is RefShape.MUTABLE:
            inner.is_mutable_reference = True
        else:
            inner.is_reference = True
        return inner
    return None


def _param(ip) -> Param | None:
    t = _typeref(ip.type)
    if t is None:
        return None
    return Param(
        name=ip.name,
        type=t,
        variadic=ip.variadic,
        is_load=bool(ip.is_load),
        is_reference=ip.ref_shape is RefShape.IMMUT,
        is_mutable_reference=ip.ref_shape is RefShape.MUTABLE,
    )


def _fact(f) -> Param:
    """A generic bind's compiler-filled parameter, as the parser records it."""
    tname = f.type.decl.name if f.type.decl is not None else "T"
    return Param(name=f"{f.kind}Of{tname}", type=TypeRef(name=tname), fact=f.kind, fact_pos=f.pos)


def foreign_decl_of(bind, module: str) -> ForeignDecl | None:
    """An `IrForeignBind` as the declaration the analyzer reads, or None when its
    signature carries a shape `_typeref` does not model."""
    # `RETURNS [MUTABLE] REFERENCE T` is stored as the borrow; the declaration
    # names its referent and carries the mode in its own flags (§2.1)
    ret = _typeref(
        bind.return_type.inner if bind.returns_ref is not RefShape.NONE else bind.return_type
    )
    maybe_params = [_param(p) for p in bind.params]
    maybe_extras = [_param(p) for p in bind.extra_returns]
    params = [p for p in maybe_params if p is not None]
    extras = [p for p in maybe_extras if p is not None]
    if ret is None or len(params) != len(maybe_params) or len(extras) != len(maybe_extras):
        return None
    return ForeignDecl(
        name=bind.name,
        params=params,
        return_type=ret,
        return_name=bind.return_name or "",
        extra_returns=extras,
        is_bind=True,
        owned_return=bind.owned_return,
        type_params=list(bind.type_params),
        facts=[_fact(f) for f in bind.facts],
        returns_is_reference=bind.returns_ref is RefShape.IMMUT,
        returns_is_mutable_reference=bind.returns_ref is RefShape.MUTABLE,
        c_params=tuple(bind.c_params),
        c_return=bind.c_return,
        line=bind.span.start_line if bind.span else 0,
        source_file=bind.span.file if bind.span else "",
        resolved_from=f"evir:{module}",
    )


def resolve_foreign(name: str, headers_program, sidecar) -> ForeignDecl | None:
    """`name` as one dependency declares it: its `.headers` first, its `.evir` second."""
    for fd in getattr(headers_program, "foreigns", None) or ():
        if fd.name == name and getattr(fd, "is_bind", False):
            return fd
    if sidecar is None:
        return None
    bind = sidecar.foreign_bind(name)
    return foreign_decl_of(bind, sidecar.module_name) if bind is not None else None


def dependency_foreign_resolver(dep_programs: dict, dep_sidecars: dict):
    """A callable `(module, name) -> ForeignDecl | None` over every dependency, for
    the analyzer (which may not import `evir/`). Answers are memoized: a template
    instantiated twenty times asks for the same bind twenty times."""
    memo: dict = {}

    def resolve(module: str, name: str) -> ForeignDecl | None:
        key = (module, name)
        if key not in memo:
            memo[key] = resolve_foreign(
                name, (dep_programs or {}).get(module), (dep_sidecars or {}).get(module)
            )
        return memo[key]

    return resolve
