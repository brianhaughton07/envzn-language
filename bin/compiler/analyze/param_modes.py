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
#   Parameter modes: plain = OWN, `REFERENCE` =
#   READ, `MUTABLE REFERENCE` = WRITE. A mode matters only where the three
#   differ, which is a NON-BLITTABLE type: a heap class, an interface, an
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
"""Which plain parameters own their argument."""

from __future__ import annotations

# The kinds whose plain parameter OWNS (the non-blittable kinds). `blittable`
# is a copy; `skip:*` and `unknown` keep today's borrow and are never guessed.
OWNING_KINDS = frozenset(
    {"array", "class", "interface", "struct", "value-class", "type-param", "move-only", "group"}
)


def _type_facts(t, home: str) -> tuple:
    """Does:    reads the four facts param_kind classifies on: the type's name, whether it is an
             array, its written namespace, and whether it has type arguments.
    When:    param_kind, first thing.
    Expects: t: a parameter's DECLARED TypeRef (the stamping, which runs before names
             resolve) or an expression's RESOLVED type (move_rhs asks of a value it is about
             to move). home: the module being compiled, against which a resolved type's
             declaring module is a dependency or not.
    Returns: (name, is an array, the namespace written or the dependency module, has type
             arguments); the name is "" when there is
             none. A dynamic array or an ndarray counts as an array.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
            head_namespace(t, home),
            bool(head_args(t)),
        )
    return (
        getattr(t, "name", "") or "",
        bool(getattr(t, "is_array", False) or getattr(t, "is_ndarray", False)),
        getattr(t, "namespace", None),
        bool(getattr(t, "params", None)),
    )


def param_kind(t, tparams, tables, quals=()) -> str:
    """Does:    classifies one parameter type into the kind that decides whether a plain
             parameter of it owns: the ONE classifier of which parameter kinds own.
    When:    param_owns, for every plain parameter; move_rhs_diagnostics, of a value about to
             be moved.
    Expects: t: a TypeRef or a ResolvedType. tparams: the type-parameter names in scope.
             tables: the SymbolTables. quals: the owner's and the declaration's qualifiers
             (either may be None), read for a type parameter's constraint.
    Returns: one of "array", "class", "interface", "struct", "value-class", "type-param",
             "move-only", "group" (the OWNING_KINDS), "blittable", "skip:lambda" or "unknown".
             A type parameter whose constraint admits only blittables is "blittable"; a
             parametric value class or struct takes the non-blittable row, since its
             declaration cannot see the instantiation.
    Mutates: nothing.
    Fails:   returns "unknown" for a name no table knows; never guessed into an owning kind.
    Errors:  none of its own; an error from a table lookup propagates.
    """
    name, is_array, ns, has_args = _type_facts(t, getattr(tables, "current_module", "") or "")
    if name == "LAMBDA":
        return "skip:lambda"
    if is_array:
        return "array"
    # The type's `(name, module)` key when qualified, else its bare name — what the
    # tables' lookups accept (the joined `ns::name` key is retired).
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
    # blittable and holds a String at K = String), so it takes the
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
    """Does:    tests whether a value of a GROUP can hold an owning handle.
    When:    param_kind, for a group-typed parameter; move_analysis._is_move_only_value, so the
             two rules agree on which groups move.
    Expects: group: a bare name or a `(name, module)` key. tables: the SymbolTables.
    Returns: True unless every transitive member is plain data: a primitive other than a
             move-only one, an enum, or a blittable struct. A nested group's own name is
             skipped, since the closure already lists its members.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from group_members propagates.
    """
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
    """Does:    yields every declaration whose parameters carry a mode, with its owner: class
             INITs, methods and operators, interface methods, primitive methods: every
             declaration a mode can be written on.
    When:    stamp_param_ownership.
    Expects: program: the Program, with its symbols tables.
    Returns: a generator of (owner, declaration, owner type params). Dependency classes and
             interfaces from `symbols` come too, each declaration object visited once, by
             identity; a primitive's owner has no type params.
    Mutates: nothing.
    Fails:   yields nothing for a program with no declarations.
    Errors:  never.

    DEPENDENCY declarations matter: a consumer's call into the kernel's `append(T value)`
    must see that `value` owns, or the consumer stops poisoning its argument. Identity is
    tested with `is`, since the compiler keeps `id()` off AST nodes (test_nid_grep_zero); a
    handful of hosts makes the linear scan cheap. A FOREIGN declaration is never yielded
    (C ABI; `LOAD` is its own modifier).
    """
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
    """Does:    decides whether plain parameter `p` owns its argument.
    When:    stamp_param_ownership, for each parameter not yet marked.
    Expects: p: a Param. owner: its class, interface or primitive. decl: the declaring
             method, INIT or operator. owner_tparams: the owner's type parameters. tables:
             the SymbolTables.
    Returns: True when `p` is already marked `owns`, or is a plain type parameter (by value,
             whatever its constraint), or its kind is one of OWNING_KINDS. False
             for a REFERENCE, MUTABLE REFERENCE, `LOAD` or variadic parameter.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from param_kind propagates.

    A type parameter that admits only blittables (IntKeyedDictionary's integer `K`) is
    classified blittable, but owning a value is a copy, so the flag costs nothing at the call
    (a primitive is never poisoned) and gives the by-value lowering instead of a borrow.
    """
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
    # A plain TYPE PARAMETER is `T` by value whatever its constraint.
    # One that admits only blittables (IntKeyedDictionary's integer `K`) is
    # classified blittable — rightly written plain — but owning a value is
    # a copy, so the flag costs nothing at the call (a primitive is never poisoned)
    # and gives the by-value lowering instead of a borrow.
    if getattr(p.type, "name", None) in tparams and not getattr(p.type, "is_array", False):
        return True
    quals = (getattr(owner, "qualifier", None), getattr(decl, "qualifier", None))
    return param_kind(p.type, tparams, tables, quals) in OWNING_KINDS


def stamp_param_ownership(program, ctx) -> None:
    """Does:    marks every plain non-blittable parameter as owning its argument, once, so every
             downstream consumer follows the flag.
    When:    the analyzer pipeline's param_ownership pass (pipeline_definition), right after
             the blittability pass; also tests/harness.py and tests/test_param_ownership.py.
    Expects: program: the Program, carrying symbols. ctx: the pass context (unused).
    Returns: nothing.
    Mutates: sets `owns = True` on each parameter that param_owns says owns, in this
             program's declarations and in the dependency declarations its tables hold.
    Fails:   does nothing when the program has no symbol tables.
    Errors:  none of its own; an error from param_owns propagates.
    """
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    for owner, decl, tp in _walk(program):
        for p in getattr(decl, "params", None) or []:
            if not getattr(p, "owns", False) and param_owns(p, owner, decl, tp, tables):
                p.owns = True
