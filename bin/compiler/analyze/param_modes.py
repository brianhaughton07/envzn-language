# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/param_modes.py — which parameters OWN their argument.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.param_modes
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   param-modes-design.md §4 (LOCKED 2026-09-26): plain = OWN, `REFERENCE` =
#   READ, `MUTABLE REFERENCE` = WRITE. A mode matters only where the three
#   differ, which is a NON-BLITTABLE type (§4.1): a heap class, an interface, an
#   array, the text family, a non-blittable value class or struct, and a type
#   parameter. For those, plain means the callee takes ownership and the caller's
#   argument is consumed (E3010 on a later read). A blittable plain parameter is a
#   copy and consumes nothing.
#
#   `stamp_param_ownership` decides that ONCE, right after the blittability pass,
#   and records it on the parameter's `owns` flag. Every downstream consumer —
#   move analysis, argument ownership, build_ir, the emitter — follows that
#   flag, so a plain non-blittable parameter owns and its argument is moved in.
#
#   `param_kind` is the ONE classifier of which parameter kinds own.
# ─────────────────────────────────────────────────────────────────────────────
"""Which plain parameters own their argument (param-modes Phase 2)."""

from __future__ import annotations

# The kinds whose plain parameter OWNS (§4.2's non-blittable rows). `blittable`
# is a copy; `skip:*` and `unknown` keep today's borrow and are never guessed.
OWNING_KINDS = frozenset(
    {"array", "class", "interface", "struct", "value-class", "type-param", "move-only", "group"}
)


def _type_facts(t) -> tuple:
    """(name, is an array, written qualifier, has type arguments) of the type
    `param_kind` classifies: a parameter's DECLARED TypeRef (the stamping, which
    runs before names resolve) or an expression's RESOLVED type (move_rhs asks of
    a value it is about to move)."""
    from compiler.common.resolved_type import ResolvedType

    if isinstance(t, ResolvedType):
        from compiler.common.type_reading import (
            head_args,
            head_name,
            head_namespace,
            is_dynamic_array,
            is_ndarray,
        )

        return (
            head_name(t) or "",
            is_dynamic_array(t) or is_ndarray(t),
            head_namespace(t),
            bool(head_args(t)),
        )
    return (
        getattr(t, "name", "") or "",
        bool(getattr(t, "is_array", False) or getattr(t, "is_ndarray", False)),
        getattr(t, "namespace", None),
        bool(getattr(t, "params", None)),
    )


def param_kind(t, tparams, tables, quals=()) -> str:
    """Classify one parameter type. Returns a kind; `blittable` / `skip:*` are left plain."""
    name, is_array, ns, has_args = _type_facts(t)
    if name == "LAMBDA":
        return "skip:lambda"
    if is_array:
        return "array"
    # The type's `(name, module)` key when qualified, else its bare name — what the
    # tables' lookups accept (Phase 8 of 11, step 6b; the joined `ns::name` key is
    # retired).
    qual = (name, ns) if ns else name
    if name in tparams:
        # A type parameter whose constraint admits only primitives / BLITTABLE
        # (`HASH IS int32, int64, uint64`) never binds an object — the analyzer's
        # own per-parameter rule says so.
        from compiler.common.ast_nodes import qualifier_param_admits_owning

        for q in quals:
            if (
                q is not None
                and name in (getattr(q, "type_params", None) or [])
                and not qualifier_param_admits_owning(q, name)
            ):
                return "blittable"
        return "type-param"
    from compiler.common import primitives

    if primitives.is_move_only(name):
        return "move-only"  # `opaque`: one owner, so a plain param owns it
    if primitives.is_primitive(name) or name == "STATUS":
        return "blittable"
    if tables.is_enum(qual) or tables.is_enum(name):
        return "blittable"
    blit = getattr(tables, "blittable_types", set()) or set()
    if tables.is_interface(qual) or tables.is_interface(name):
        return "interface"
    # A PARAMETRIC value class or struct is judged on its declaration, where the
    # verdict cannot see the instantiation (`CollisionNode[K,V,H]` lists as
    # blittable and holds a String at K = String). §4.1: it takes the
    # non-blittable row.
    parametric = tables.is_parametric(qual) or tables.is_parametric(name) or has_args
    if tables.is_struct(qual) or tables.is_struct(name):
        return "blittable" if name in blit and not parametric else "struct"
    if tables.is_group(qual) or tables.is_group(name):
        # A GROUP lowers to `std::variant<member…>` by value. With an owning
        # member (a class, interface, String, non-blittable struct…) the variant
        # holds an owning handle and has no copy, so a plain parameter OWNS its
        # argument, exactly like a class handle. A group of plain data
        # (`Numeric`) is a copyable value and stays blittable.
        return "group" if _group_holds_owner(qual, tables) else "blittable"
    decl = tables.lookup_class(qual) or tables.lookup_class(name)
    if decl is not None:
        vc = getattr(decl, "is_value_class", False)
        vc = vc() if callable(vc) else vc
        if vc:
            return "blittable" if name in blit and not parametric else "value-class"
        return "class"
    return "unknown"


def _group_holds_owner(group, tables) -> bool:
    """Can a value of `group` (a bare name or a `(name, module)` key) hold an
    owning handle? True unless every transitive member is plain data — a
    primitive other than a move-only one, an enum, or a blittable struct. The
    closure is already transitive, so a nested group's members are listed too;
    the nested group's own name is skipped."""
    from compiler.analyze.group_diagnostics import group_members
    from compiler.common import primitives

    blit = getattr(tables, "blittable_types", set()) or set()
    for member in group_members(tables, group):
        bare = member.split("::")[-1]
        if tables.is_group(bare):
            continue
        if primitives.is_move_only(bare):
            return True
        if primitives.is_primitive(bare) or tables.is_enum(bare):
            continue
        if tables.is_struct(bare) and bare in blit:
            continue
        return True
    return False


def _walk(program):
    """(owner, declaration, owner type params) for every declaration whose
    parameters carry a mode — the same set Phase 1's rewriter migrated: class
    INITs, methods and operators, interface methods, primitive methods. A
    FOREIGN declaration is skipped (C ABI; `LOAD` is its own modifier)."""
    from compiler.analyze.support import _all_inits

    # DEPENDENCY declarations too (`symbols.classes` / `.interfaces`, lowered from
    # each dependency's headers): a consumer's call into the kernel's
    # `append(T value)` must see that `value` owns, or the consumer stops
    # poisoning its argument. Each declaration object is visited once — by
    # IDENTITY (`is`), since the compiler keeps `id()` off AST nodes
    # (test_nid_grep_zero). A handful of hosts, so a linear scan is the cost.
    syms = getattr(program, "symbols", None)
    seen: list = []
    classes = list(getattr(program, "classes", None) or []) + list(
        (getattr(syms, "classes", None) or {}).values()
    )
    ifaces = list(getattr(program, "interfaces", None) or []) + list(
        (getattr(syms, "interfaces", None) or {}).values()
    )
    for c in classes:
        if any(x is c for x in seen):
            continue
        seen.append(c)
        tp = getattr(c, "type_params", None) or []
        for ii in _all_inits(c):
            yield c, ii, tp
        for m in getattr(c, "methods", None) or []:
            yield c, m, tp
        for op in getattr(c, "operators", None) or []:
            yield c, op, tp
    for i in ifaces:
        if any(x is i for x in seen):
            continue
        seen.append(i)
        tp = getattr(i, "type_params", None) or []
        for m in getattr(i, "methods", None) or []:
            yield i, m, tp
    for pr in getattr(program, "primitives", None) or []:
        for m in getattr(pr, "methods", None) or []:
            yield pr, m, []


def param_owns(p, owner, decl, owner_tparams, tables) -> bool:
    """Does plain parameter `p` own its argument? Marked parameters answer for
    themselves: an owning param owns, a reference mode and `LOAD` do not."""
    if getattr(p, "owns", False):
        return True
    if (
        getattr(p, "is_reference", False)
        or getattr(p, "is_mutable_reference", False)
        or getattr(p, "is_load", False)
        or getattr(p, "variadic", False)
    ):
        return False
    tparams = set(owner_tparams) | set(getattr(decl, "type_params", None) or [])
    # A plain TYPE PARAMETER is `T` by value (§4.2 row 5) whatever its constraint.
    # One that admits only blittables (IntKeyedDictionary's integer `K`) is
    # classified blittable — Phase 1 rightly left it plain — but owning a value is
    # a copy, so the flag costs nothing at the call (a primitive is never poisoned)
    # and gives the by-value lowering instead of a borrow.
    if getattr(p.type, "name", None) in tparams and not getattr(p.type, "is_array", False):
        return True
    quals = (getattr(owner, "qualifier", None), getattr(decl, "qualifier", None))
    return param_kind(p.type, tparams, tables, quals) in OWNING_KINDS


def stamp_param_ownership(program, ctx) -> None:
    """Pass entry point: stamp every plain non-blittable parameter as owning."""
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    for owner, decl, tp in _walk(program):
        # DEAD-CANDIDATE 2026-10-10 — dropped names no AST node declares (Phase 7 of 11, step 16): `is_foreign` — `_walk` yields
        # no FOREIGN declaration, so the skip could never fire.
        # if getattr(decl, "is_foreign", False):
        #     continue
        for p in getattr(decl, "params", None) or []:
            if not getattr(p, "owns", False) and param_owns(p, owner, decl, tp, tables):
                p.owns = True
