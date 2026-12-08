# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/key.py — THE instantiation key, both routes.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.key
#
# WHAT A KEY IS. Two uses of a template are the SAME instantiation iff their keys
# are equal. Everything that changes the generated code is part of identity and
# everything else must not be, so the key encodes nominal name + module,
# primitives, recursive arguments, and every shape modifier — `is_array`,
# `fixed_dims`, `is_sso`, `is_ndarray`/`nd_dims` — with dims normalized to
# `IntDim.value` rather than the object, since two equal dims must not key apart
# on identity.
#
# WHY BOTH ROUTES LIVE HERE. The key was validated the way `translate/` validated
# its own (E0.1): compute it from the AST and from the EvIR by INDEPENDENT routes
# and require the sets to agree — a key computed one way cannot be checked against
# itself. That property is only worth having if the thing under test is the key
# the COMPILER uses. While both routes lived in `probes/mono/eK_key_parity.py`,
# the experiment validated the probe's copy, and probes are throwaway by policy.
# So the compiler owns both and the probe imports them; the parity check then
# measures what actually runs.
#
# Measured at parity when the routes were written: exact agreement on 9 modules,
# ZERO under-collection and zero over-collection — m1shapes 8/8, m2partial 2/2,
# m4kinds 3/3, m5dead 4/4, m13shape 4/4, m9when 2/2, Json 1/1, mda 4/4.
# Under-collection is the dangerous direction: a missed instantiation is one the
# monomorphizer never produces, and the program contains it anyway.
#
# NOT `analyze/facts.py:_instantiation_catalog`. Measured and rejected:
# it keys on strings via `_type_sig` (reads only `.name`/`.params`, dropping
# `is_array`/`fixed_dims`), carries no module, and shows a 3x dead-instantiation
# margin. Useful only as an upper-bound cross-check, never as the key.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses as _dc

from compiler.common import primitives
from compiler.common.ast_nodes import TypeRef
from compiler.common.resolved_type import ResolvedType, TypeKind, is_declared

# The primitive names, which key as themselves and have no module. Kept explicit
# rather than derived from `primitives.is_primitive` so the two ROUTES cannot
# disagree about what a primitive is midway through a parity run.
# Every declarable primitive name — ACTIVE and RESERVED alike, since a template
# key must spell `PRIM(decimal128)` the same way whether or not the type lowers
# yet. DERIVED from the registry (primitives.py) rather than listed: the former
# hand-written set carried eight names that are not primitives at all
# (`byte`, `char`, `decimal`, `double`, `float`, `float16`, `int`, `uint`),
# each of which silently keyed a nominal type as a PRIM.
PRIMS = frozenset(p.name for p in primitives.all_active() + primitives.all_reserved())

# The structural instantiations — an array shape is a template use even though it
# names no nominal template.
_STRUCTURAL = (
    TypeKind.ARRAY,
    TypeKind.FIXED_ARRAY,
    TypeKind.SSO_ARRAY,
    TypeKind.NDARRAY,
    TypeKind.FIXED_NDARRAY,
)


# ── ROUTE A — the AST key ────────────────────────────────────────────────────
def ast_key(t: "TypeRef", declared_in: dict) -> str:
    """Does:    encodes a TypeRef as its instantiation key, the way evir_key encodes a
             ResolvedType (ROUTE A).
    When:    templates/collect (each template use it collects), retarget, shadow and
             substitute, keying a use by its arguments; itself, for each argument.
    Expects: t: a TypeRef. declared_in: `program.symbols.declared_in`, bare name -> module.
    Returns: the key: `PRIM(name)`, or `NOM(name@module)` (`NOM(name)` when no module is
             known), then `[...]` over the argument keys; wrapped as `ARR<...>`,
             `FIXED<...>dims=[...]`, `SSO<...>dims=[...]` or `NDn<...>dims=[...]` for an
             array shape, and `ARR<element key>` for an array of arrays. A RETARGETed
             use keys as the template use it replaced, so every table keyed by it
             finds it under the same key before and after.
    Mutates: nothing; a retargeted TypeRef is replaced by a copy.
    Fails:   never.
    Errors:  never.

    Without `declared_in`, two same-named templates from different modules key
    identically, which is the collision `TypeId.module` exists to prevent.

    THE NORMALIZATION THAT MAKES PARITY POSSIBLE, and it is not cosmetic: on the AST the
    reference flags live on the SAME `TypeRef` as the array and parameter information —
    one node can be both `is_array` and `is_reference` — while EvIR splits them into
    `REFERENCE(ARRAY(...))`. The key therefore DROPS `is_reference` /
    `is_mutable_reference`: `&` is a property of the binding, not of the instantiated
    type, and `REFERENCE Widget` has no template to instantiate at all.
    """
    origin = getattr(t, "origin", None)
    if origin is not None:
        # A RETARGETed use keys as the template use it replaced, so every
        # table keyed by `ast_key` finds it under the same key before and after.
        template, args = origin[0], origin[1]  # a TypeRef's carries a third (namespace)
        t = _dc.replace(t, name=template, params=list(args), namespace=None, origin=None)
    name = t.name
    if name in PRIMS:
        head = f"PRIM({name})"
    else:
        mod = declared_in.get(name) or t.namespace
        head = f"NOM({name}{'@' + mod if mod else ''})"

    parts = [head]
    if getattr(t, "params", None):
        parts.append("[" + ",".join(ast_key(p, declared_in) for p in t.params) + "]")

    # Every shape modifier is part of identity — `Holder[int32]` and
    # `Holder[int32][]` are different instantiations.
    if getattr(t, "is_ndarray", False):
        dims = getattr(t, "nd_dims", None) or ()
        parts.insert(0, f"ND{len(dims) or getattr(t, 'nd_rank', 0)}<")
        parts.append(f">dims={[getattr(d, 'value', d) for d in dims]}")
    elif getattr(t, "fixed_dims", None):
        kind = "SSO" if getattr(t, "is_sso", False) else "FIXED"
        parts.insert(0, f"{kind}<")
        parts.append(f">dims={[getattr(d, 'value', d) for d in t.fixed_dims]}")
    elif (element := getattr(t, "element", None)) is not None:
        # An array of arrays: the element is a whole type of its own.
        return f"ARR<{ast_key(element, declared_in)}>"
    elif getattr(t, "is_array", False):
        parts.insert(0, "ARR<")
        parts.append(">")
    return "".join(p for p in parts if p)


def walk_typerefs(node, out: list, depth: int = 0, seen: set | None = None) -> None:
    """Does:    collects every TypeRef reachable from `node`, nested ones included.
    When:    templates/collect._keys_in; the key-parity probe (probes/mono/eK_key_parity.py).
    Expects: node: any AST value. out: the list to fill. depth, seen: recursion state;
             callers leave both at their defaults.
    Returns: nothing; TypeRefs are appended to `out`, outer before inner.
    Mutates: out; seen, the identity set shared by one walk.
    Fails:   stops quietly below depth 70 and at a node already seen; scalars, strings,
             None and classes add nothing.
    Errors:  never.

    Reflective over `dataclasses.fields` rather than a per-node visitor, for the same
    reason the site stamper is: a node type added later is walked without anyone editing
    this file. The depth cap and identity set guard the cyclic references the analyzed
    AST genuinely contains.
    """
    if seen is None:
        seen = set()
    if node is None or isinstance(node, (str, bytes, int, float, bool)):
        return
    if id(node) in seen or depth > 70:
        return
    if isinstance(node, TypeRef):
        seen.add(id(node))
        out.append(node)
        for f in _dc.fields(node):
            walk_typerefs(getattr(node, f.name, None), out, depth + 1, seen)
        return
    if isinstance(node, (list, tuple, set, frozenset)):
        for x in node:
            walk_typerefs(x, out, depth + 1, seen)
        return
    if _dc.is_dataclass(node) and not isinstance(node, type):
        seen.add(id(node))
        for f in _dc.fields(node):
            walk_typerefs(getattr(node, f.name, None), out, depth + 1, seen)


# ── ROUTE B — the EvIR key (the oracle) ──────────────────────────────────────
def evir_key(t: "ResolvedType") -> str:
    """Does:    encodes a ResolvedType as its instantiation key (ROUTE B, the oracle the
             AST key is checked against).
    When:    itself and ground_instantiations; the key-parity probe; tests. No other caller
             in the compiler.
    Expects: t: a ResolvedType.
    Returns: `PRIM(name)`, `TP(name)`, or `NOM(name@module)` with `[...]` over the argument
             keys; `ARR<...>`, `FIXED<...>dims=[...]`, `SSO<...>dims=[...]` or
             `NDn<...>dims=[...]` for an array shape. A REFERENCE keys as its referent. Only
             a module some Envzn source declares is part of the key: a marker module
             (`<language>`, `<template>`, FOREIGN) keys as the bare name, the key every
             catalog already holds.
    Mutates: nothing.
    Fails:   never raises on a malformed type: a missing decl or argument is keyed as `?`
             (`PRIM(?)`, `TP(?)`, `NOM(?)`), so the shape is recorded and the anomaly stays
             visible.
    Errors:  never.

    The key must be TOTAL: an exception here would break off a collection walk over an
    artifact the compiler already accepted.
    """
    # `decl` is `TypeId | None`. A PRIMITIVE or TYPE_PARAM without one is
    # malformed rather than merely unnamed, but the key must still be TOTAL — an
    # exception here would abort a collection walk over an artifact the compiler
    # already accepted, so the shape is recorded and the anomaly stays visible.
    if t.kind is TypeKind.PRIMITIVE:
        return f"PRIM({t.decl.name if t.decl else '?'})"
    if t.kind is TypeKind.TYPE_PARAM:
        return f"TP({t.decl.name if t.decl else '?'})"

    if t.kind is TypeKind.REFERENCE:
        # The referent IS the instantiation; the reference is the binding. Route A
        # cannot see this distinction at all (the flags co-habit one node), which
        # is exactly why it is normalized away on both sides.
        return evir_key(t.args[0]) if t.args else "?"

    if t.kind in _STRUCTURAL:
        inner = evir_key(t.args[0]) if t.args else "?"
        if t.kind is TypeKind.ARRAY:
            return f"ARR<{inner}>"
        if t.kind in (TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY):
            k = "SSO" if t.kind is TypeKind.SSO_ARRAY else "FIXED"
            return f"{k}<{inner}>dims={[d.value for d in t.dims]}"
        return f"ND{len(t.dims)}<{inner}>dims={[d.value for d in t.dims]}"

    # Only a module some Envzn source declares is part of the key. A marker
    # (`<language>`, `<template>`, FOREIGN) says no module declares the type, so
    # it keys as the bare name — the key every catalog already holds.
    mod = t.decl.module if t.decl is not None and is_declared(t.decl) else None
    head = f"NOM({t.decl.name}{'@' + mod if mod else ''})" if t.decl else "NOM(?)"
    if t.args:
        head += "[" + ",".join(evir_key(a) for a in t.args) + "]"
    return head


def contains_type_param(t: "ResolvedType") -> bool:
    """Does:    tests whether a ResolvedType mentions an unbound type parameter.
    When:    ground_instantiations; the key-parity probe; tests. No other caller in the
             compiler.
    Expects: t: a ResolvedType.
    Returns: True when `t` or any argument, at any depth, is a TYPE_PARAM.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A type that does is NOT a ground instantiation — `Array[T]` inside the declaration of
    `Array` is the template, not a use of it. Collecting it would hand the monomorphizer
    its own declaration as work.
    """
    return t.kind is TypeKind.TYPE_PARAM or any(contains_type_param(a) for a in t.args)


def is_instantiation(t: "ResolvedType") -> bool:
    """Does:    tests whether a ResolvedType is a template USE rather than a plain type or a
             binding.
    When:    ground_instantiations; tests. No other caller in the compiler.
    Expects: t: a ResolvedType.
    Returns: True for a structural array shape, or a nominal type with a decl carrying type
             arguments; False for a REFERENCE.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A REFERENCE carries its referent in `args`, so the naive "has non-empty args =>
    parametric" test OVER-COLLECTS — a normalization found by diffing the two routes
    rather than by reasoning, which is the argument for keeping the parity check alive.
    """
    return t.kind in _STRUCTURAL or (
        t.decl is not None and bool(t.args) and t.kind is not TypeKind.REFERENCE
    )


def ground_instantiations(node, out: set | None = None, depth: int = 0) -> set:
    """Does:    collects the key of every GROUND (type-param-free) instantiation that
             `node` reaches.
    When:    the key-parity probe (probes/mono/eK_key_parity.py), collecting ROUTE B's
             keys; no caller in the compiler or its tests.
    Expects: node: a ResolvedType, a collection, a dataclass, or anything else (ignored).
             out: the set to add to, or None for a new one. depth: passed down, never read.
    Returns: `out`, with evir_key of each instantiation that contains no type parameter,
             including those nested in another's arguments.
    Mutates: out.
    Fails:   never quietly; it has no depth cap and no seen set, so it relies on the input
             being acyclic.
    Errors:  RecursionError on a cyclic or very deep input.
    """
    out = out if out is not None else set()
    if node is None or isinstance(node, (str, bytes, int, float, bool)):
        return out
    if isinstance(node, ResolvedType):
        if is_instantiation(node) and not contains_type_param(node):
            out.add(evir_key(node))
        for a in node.args:
            ground_instantiations(a, out, depth + 1)
        return out
    if isinstance(node, (list, tuple, set, frozenset)):
        for x in node:
            ground_instantiations(x, out, depth + 1)
        return out
    if _dc.is_dataclass(node) and not isinstance(node, type):
        for f in _dc.fields(node):
            ground_instantiations(getattr(node, f.name, None), out, depth + 1)
    return out
