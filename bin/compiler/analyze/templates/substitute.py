# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/substitute.py — template -> concrete AST.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.substitute
#
# WHY THIS RUNS ON THE AST, PRE-build_ir. A template body does not merely LACK
# ownership information — it carries WRONG information. Diffing a substituted
# template against a hand-written concrete twin shows that the substantive
# differences are exactly the memory-safety facts:
#
#     value_shape   VALUE -> BORROW      a representation stamp
#     is_move       False -> True        an OWNERSHIP verdict
#     IrRefOf       -> IrGetPointee      a different node kind
#
# and for ONE borrowed class param the three available methods give three
# different answers — carried from the template says VALUE, a surgical type-only
# re-stamp says OWNING, the ground truth is BORROW. Both cheap options are wrong,
# in OPPOSITE directions: OWNING where the truth is BORROW is a double free,
# VALUE where the truth is BORROW hides an escape. `is_move` is decided by
# `analyze/move_analysis.py` and `value_shape` by `build_ir`, so substituting
# BEFORE both means a concrete class flows through the ordinary pipeline and gets
# all three right BY CONSTRUCTION. The memory-safety walk then needs no generic
# handling at all: an instantiated class is an ordinary class.
#
# And note the trap: for `T := int32` all three methods AGREE. The
# easy configuration hides the bug, which is why the fixtures must include a heap
# class and not only a primitive.
#
# THE 24-FIELD TRAP. A `TypeRef` carries 24 fields and the shape modifiers among
# them (`is_array`, `fixed_dims`, `is_sso`/`start_dims`, `is_ndarray`/`nd_dims`)
# have already caused three separate bugs. Substitution therefore takes the NAME
# from the binding and keeps the SHAPE from the occurrence: `T[]` with `T:=int32`
# is `int32[]`, not `int32`. Replacing the whole node with the binding — the
# obvious implementation — silently drops the array.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses

from compiler.common import template_names

import copy as _copy

from compiler.common import ast_nodes as ast
from compiler.common import primitives
from compiler.common.ast_nodes import restamp_nids as _restamp
# DEAD-CANDIDATE 2026-12-03 — imported only by _edge_str, retired below:
# from compiler.common.supertype_edges import render_edge


def _replace(node, **changes):
    """Does:    `dataclasses.replace` that keeps a node's NON-FIELD attributes and its `nid`.
    When:    every rebuild in this file (substitute_typeref, _subst_tree, _resolve_when_arms,
             instantiate).
    Expects: node: a dataclass AST node. changes: the fields to replace.
    Returns: the rebuilt node.
    Mutates: nothing outside the new node.
    Fails:   never.
    Errors:  none of its own; a TypeError from dataclasses.replace for an unknown field
             propagates.

    Passes mark declarations with plain attributes (serde's `SERDE_SYNTH` on an injected
    `toJson()`: empty body, `build_ir` supplies it), and `replace` rebuilds through
    `__init__`, which drops them: the instance's `toJson` lost its marker and definite-return
    reported E1119 (genericCloneInheritanceSmoke, flag-on).

    It also keeps the node's `nid`. An expression's nid is a FIELD, which `replace` copies;
    every other node's nid is an ATTRIBUTE stamped by `__init__`, so
    `replace` gave the rebuilt node a fresh one. The rebuilt node stands for the same template
    node, and `restamp_nids` records whatever nid it holds as its origin, so a fresh nid cut a
    declaration or statement off from the template, and the verdict ledger counted it once
    per instance. The node it replaces is discarded, so the nid stays unique.
    """
    out = dataclasses.replace(node, **changes)
    names = {f.name for f in dataclasses.fields(node)}
    for k, v in vars(node).items():
        if k not in names and (k not in vars(out) or k == "nid"):
            object.__setattr__(out, k, v)
    return out


def _deepcopy(node):
    """Does:    deep-copies a node.
    When:    instantiate, substitute_typeref, _qualified_from; templates/methods.
    Expects: node: any AST value.
    Returns: an independent deep copy; nids are copied, not restamped.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _copy.deepcopy(node)


# TWO KINDS OF MODIFIER, AND CONFLATING THEM LOSES A BORROW.
#
# STRUCTURAL — what the type IS. A bare `T` under `T := int32[]` should become
# `int32[]`, so when the occurrence carries no shape of its own these carry over
# FROM THE BINDING.
_STRUCTURAL_FIELDS = (
    "is_array",
    "fixed_dims",
    "is_sso",
    "start_dims",
    "is_ndarray",
    "nd_rank",
    "nd_dims",
    "nd_dim_exprs",
)

# BINDING-SITE — how this occurrence is BOUND. These describe the use, not the
# type, so they ALWAYS come from the occurrence and are never taken from the
# binding. Copying them from the binding turned `REFERENCE T` under `T := int32`
# into a plain `int32`: `is_reference` was overwritten with the binding's False.
# That is a borrow silently demoted to a value — the exact VALUE-where-the-truth-
# is-BORROW error, manufactured by the substituter itself. Caught
# by testing `REFERENCE T` rather than only `T` and `T[]`.
_BINDING_SITE_FIELDS = (
    "is_reference",
    "is_mutable_reference",
    "is_optional",
    "is_storage",
    # DEAD-CANDIDATE 2026-12-03 — TypeRef.is_brace is retired: no node ever set it, so this
    # entry copied nothing. Remove after a clean full run:
    # "is_brace",
)


def _has_shape(t) -> bool:
    """Does:    tests whether a TypeRef carries an array shape: `T[]`, a fixed `T[N]`, an N-D
             array or a pre-sized `T[N+]`.
    When:    substitute_typeref, _underlying_name, _select_when_arm; templates/diagnostics.
    Expects: t: a TypeRef or similar.
    Returns: True when any shape modifier is set.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(
        getattr(t, "is_array", False)
        or getattr(t, "fixed_dims", None)
        or getattr(t, "is_ndarray", False)
        or getattr(t, "is_sso", False)
    )


@dataclasses.dataclass(frozen=True)
class SubstResult:
    """One instantiated class, plus what could not be decided about it.

    `undecided` is not decoration. An arm this pass cannot resolve leaves BOTH
    arms in the body, and a body with both arms is not a concrete class — it is a
    template wearing a concrete name, which is worse than an honest template
    because everything downstream will treat it as ground.
    """

    decl: object  # the instantiated ClassDecl
    name: str  # the mangled name
    template: str  # the template it came from
    args: tuple[str, ...]  # rendered type arguments
    undecided: tuple[str, ...] = ()  # WHEN arms / shapes left unresolved


def render_arg(t) -> str:
    """Does:    renders one type argument readably, for the instance's recorded arguments and
             diagnostics: its name, its type arguments, and its shape (`[_,_]`, `[3]`, `[]`).
    When:    instantiate, substitute_typeref's undecided notes, fixpoint's skipped record;
             tests/test_templates_substitute.py.
    Expects: t: a TypeRef or similar.
    Returns: the rendering; "?" for a value with no name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    base = getattr(t, "name", "?")
    if getattr(t, "params", None):
        base += "[" + ",".join(render_arg(p) for p in t.params) + "]"
    if getattr(t, "is_ndarray", False):
        base += "[" + ",".join("_" for _ in (getattr(t, "nd_dims", None) or ())) + "]"
    elif getattr(t, "fixed_dims", None):
        base += "[" + ",".join(str(getattr(d, "value", d)) for d in t.fixed_dims) + "]"
    elif getattr(t, "is_array", False):
        base += "[]"
    return base


def _is_plain_array(t) -> bool:
    """Does:    tests whether a TypeRef is a growable 1-D `T[]` (an `EvArray`): not fixed,
             pre-sized, N-D or optional.
    When:    substitute_typeref, for an array of arrays.
    Expects: t: a TypeRef or similar.
    Returns: True for such an array.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        bool(getattr(t, "is_array", False))
        and not getattr(t, "fixed_dims", None)
        and not getattr(t, "is_sso", False)
        and not getattr(t, "is_ndarray", False)
        and not getattr(t, "is_optional", False)
    )


def substitute_typeref(t, binding: dict, undecided: list):
    """Does:    replaces a bound type parameter in `t`, SHAPE PRESERVED: the occurrence keeps
             every shape modifier and binding-site flag it had; only the nominal identity
             (`name`, `namespace`, `params`) comes from the binding.
    When:    _subst_tree, for every TypeRef; tests/test_templates_substitute.py,
             tests/test_templates_nested_array.py.
    Expects: t: any value; only a TypeRef is changed. binding: type-parameter name -> bound
             TypeRef. undecided: the list to note what cannot be composed.
    Returns: the substituted TypeRef (a new node), or `t` itself when nothing changed. A bare
             `T` takes the binding's structural shape too; a `T[]` bound to a growable `int32[]`
             becomes an array of arrays. The result records the type parameter it was
             written as (`_type_parameter`), for EMPTY as that type's default (I.D.iv).
    Mutates: `undecided`.
    Fails:   leaves `t` unchanged, noted in `undecided`, when two shapes would compose
             (`T[N]` with `T := int32[]`) or a bracket on `T` meets a binding with type
             arguments: recorded rather than guessed.
    Errors:  never.

    That asymmetry is the whole of the 24-field trap (see the header): `T[]` under
    `T:=int32` must become `int32[]`. A runtime adjective that is part of the bound type's
    NAME travels with it: `T := UNSAFE.HANDLE` is the name `HANDLE` carrying UNSAFE
    (I.I.viii(b)).
    """
    if not isinstance(t, ast.TypeRef):
        return t

    # recurse into type arguments first — `Pair[X, int64]` under `X:=int32`
    params = getattr(t, "params", None) or ()
    new_params = tuple(substitute_typeref(p, binding, undecided) for p in params)
    changed_params = any(a is not b for a, b in zip(new_params, params)) or len(new_params) != len(
        params
    )

    # A LAMBDA parameter's exported signature (`LAMBDA(T) -> boolean`, I.F.v) is written
    # in the template's parameters too; an instance states it in what they are bound to.
    lpts = getattr(t, "lambda_param_types", None) or []
    lrt = getattr(t, "lambda_return_type", None)
    if lpts or lrt is not None:
        new_lpts = [substitute_typeref(x, binding, undecided) for x in lpts]
        new_lrt = substitute_typeref(lrt, binding, undecided) if lrt is not None else None
        if any(a is not b for a, b in zip(new_lpts, lpts)) or new_lrt is not lrt:
            return _replace(
                t, params=list(new_params), lambda_param_types=new_lpts, lambda_return_type=new_lrt
            )

    bound = binding.get(getattr(t, "name", None))
    if bound is None:
        if changed_params:
            return _replace(t, params=list(new_params))
        return t

    if _is_plain_array(t) and _is_plain_array(bound):
        # `T[]` where `T := int32[]` — an array whose element is `int32[]`.
        # The one composition with a meaning today: both are the growable 1-D
        # `EvArray`, so the result is `EvArray` of `EvArray`. The occurrence keeps
        # its binding-site flags (REFERENCE, …); the head mirrors the element's.
        elem = _deepcopy(bound)
        return _replace(
            t,
            name=bound.name,
            namespace=getattr(bound, "namespace", None),
            params=list(getattr(bound, "params", None) or ()),
            element=elem,
        )
    if _has_shape(t) and _has_shape(bound):
        # `T[N]` where `T := int32[]`, and the like. Composing two shapes is not a rename and the
        # result is not obviously `int32[][]` in this language — so it is RECORDED
        # rather than guessed. Guessing here would produce a plausible wrong type
        # in a body the memory-safety walk is about to trust.
        undecided.append(
            f"cannot compose shapes: occurrence '{render_arg(t)}' with binding "
            f"'{render_arg(bound)}'"
        )
        return t

    # A type parameter takes no type arguments, so a bracket on a bound `T` is the
    # occurrence's DIMENSIONS (`T[cols, rows] out`, not yet reclassified — a
    # published body never went through run 1). They stay; composing them with a
    # binding that has arguments of its own is not a rename, so it is recorded.
    bound_params = list(getattr(bound, "params", None) or ())
    if params and bound_params:
        undecided.append(
            f"cannot compose a bracket on '{render_arg(t)}' with binding '{render_arg(bound)}'"
        )
        return t
    # A runtime adjective that is part of the bound type's NAME travels with it:
    # `T := UNSAFE.HANDLE` is the name `HANDLE` carrying UNSAFE (I.I.viii(b)).
    adjectives = list(getattr(t, "runtime_adjectives", None) or [])
    adjectives += [
        a for a in (getattr(bound, "runtime_adjectives", None) or []) if a not in adjectives
    ]
    out = _replace(
        t,
        name=getattr(bound, "name", t.name),
        namespace=getattr(bound, "namespace", None) or getattr(t, "namespace", None),
        params=bound_params or list(new_params),
        runtime_adjectives=adjectives,
    )
    if not _has_shape(t):
        # the occurrence is a bare `T`; the binding's own shape carries over
        for f in _STRUCTURAL_FIELDS:
            if hasattr(bound, f) and hasattr(out, f):
                out = _replace(out, **{f: getattr(bound, f)})
        # _BINDING_SITE_FIELDS are deliberately NOT copied — `out` already
        # carries the occurrence's, which is where they belong.
    # Provenance, as `_nid_provenance` is: the type parameter this occurrence was
    # written as (`V`, `K[]`'s `K`). An attribute, never a field — it changes no
    # equality and no emit. `EMPTY` into a slot written as a type parameter is that
    # type's default (I.D.iv), so the proof of an instance reads it here.
    vars(out)["_type_parameter"] = t.name
    return out


def _subst_tree(node, binding: dict, undecided: list, depth: int = 0):
    """Does:    rebuilds `node` with every TypeRef substituted, bottom-up, and points a WHEN
             whose target is a type parameter (`WHEN held IS T`) at the type the instance
             bound (before this it stayed `T`, and run 2 refused it, E1104).
    When:    instantiate; templates/methods, for generic-method instances.
    Expects: node: an AST value. binding: type-parameter name -> bound TypeRef. undecided:
             the list for substitute_typeref's notes. depth: the recursion depth.
    Returns: the rebuilt node; the same object where nothing changed; scalars and None as
             they are.
    Mutates: `undecided`.
    Fails:   stops descending past depth 90, returning the node unchanged.
    Errors:  never.

    Reflective over `dataclasses.fields` for the same reason the site stamper is: a node type
    added later is traversed with nobody editing this file. A hand-written visitor here would
    silently skip whatever it had not been taught.
    """
    if node is None or isinstance(node, (str, bytes, int, float, bool)) or depth > 90:
        return node
    if isinstance(node, ast.TypeRef):
        return substitute_typeref(node, binding, undecided)
    if isinstance(node, list):
        return [_subst_tree(x, binding, undecided, depth + 1) for x in node]
    if isinstance(node, tuple):
        return tuple(_subst_tree(x, binding, undecided, depth + 1) for x in node)
    if (
        isinstance(node, ast.WhenImplementsStmt)
        and node.interface_name in binding
        and not getattr(node, "interface_name_namespace", None)
    ):
        # A type-parameter TARGET (`WHEN held IS T`) names the type the instance
        # bound — before this it stayed `T`, and run 2 refused it (E1104).
        bt = binding[node.interface_name]
        node = _replace(
            node,
            interface_name=getattr(bt, "name", node.interface_name),
            interface_name_namespace=getattr(bt, "namespace", None),
            interface_type_args=list(getattr(bt, "params", None) or []),
            target_from_type_param=True,
        )
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        changes = {}
        for f in dataclasses.fields(node):
            v = getattr(node, f.name, None)
            nv = _subst_tree(v, binding, undecided, depth + 1)
            if nv is not v:
                changes[f.name] = nv
        return _replace(node, **changes) if changes else node
    return node


# ── WHEN arm selection ───────────────────────────────────────────────────────
# The live arm is the one clang selects TODAY from the `if constexpr` predicate
# that `cxx_emit/emitter/when.py:_when_cond` emits — not the one the TEMPLATE
# qualifier matcher would pick, and the two genuinely differ. The qualifier admits
# `int32` as Equatable intrinsically; `WHEN T IMPLEMENTS Equatable` lowers to
# `std::is_base_of_v`, which is false for every primitive, so `Array[int32]`'s
# `contains` takes the ELSE arm. Mirroring the emitted predicate is what keeps the
# emit flip behaviour-identical, and the facts both sides need live in
# `primitives` so the two deciders read one source.


def _underlying_name(t) -> str | None:
    """Does:    names what `_ev_underlying_t<T>` names for a bound argument, in the vocabulary
             the WHEN predicates compare: a primitive's C++ type (so aliases compare equal, as
             `std::is_same_v` does) or a class / interface's own name.
    When:    _select_when_arm.
    Expects: t: the bound TypeRef.
    Returns: the name; None for a shaped bound (an array lowers to a hand-written array
             template that no WHEN predicate matches) or one with no name.
    Mutates: nothing.
    Fails:   returns None in those cases.
    Errors:  never.
    """
    if _has_shape(t):
        return None
    name = getattr(t, "name", "") or ""
    if primitives.is_primitive(name):
        return primitives.lower(name)
    return name or None


def _is_base_of(hierarchy, base: str, x: str) -> bool:
    """Does:    `std::is_base_of_v<base, x>` over the declared edges: `x` is `base`; a class whose
             EXTENDS chain reaches it; a class (or ancestor) implementing `base` or an
             interface that extends it; or an interface extending it.
    When:    _select_when_arm; qualifier_licence._reaches_cloneable.
    Expects: hierarchy: the type hierarchy. base: the base's name. x: the tested name.
    Returns: True in any of those cases.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The hierarchy's `class_implements_interface` alone is not this: it deliberately skips
    interface-EXTENDS, which C++ inheritance does not.
    """
    if hierarchy.class_is_or_extends(x, base):
        return True
    for c in (x, *hierarchy.class_ancestors(x)):
        if any(hierarchy.interface_is_or_extends(i, base) for i in hierarchy.direct_implements(c)):
            return True
    return hierarchy.interface_is_or_extends(x, base)


def _group_direct_members(name: str, symbols) -> list | None:
    """Does:    lists a GROUP's DIRECT members, as written: the list the emitter tests member by
             member (`when.py:_group_member_names`: baked groups first, then declared ones).
    When:    _select_when_arm, for `WHEN T IS <group>`.
    Expects: name: the tested name. symbols: the SymbolTables, or None.
    Returns: the members; None when `name` is no group. Not the transitive closure: there, a
             member that is itself a group matches nothing.
    Mutates: nothing.
    Fails:   returns None for a name that is not a group.
    Errors:  never.
    """
    if name in primitives.BAKED_GROUP_MEMBERS:
        return list(primitives.BAKED_GROUP_MEMBERS[name])
    decl = (getattr(symbols, "groups", None) or {}).get(name)
    if decl is None:
        return None
    return list(decl.qualified_members)  # as written: compared against bound names


def _select_when_arm(
    node, binding: dict, hierarchy, symbols, undecided: list, dropped: set | None = None
):
    """Does:    decides the live arm of one compile-time `WHEN` on a class type parameter,
             against the predicate the emitter would emit: IS ARRAY / FOREIGN_TYPE /
             PRIMITIVE / CLASS / VALUE CLASS, IS a group or a primitive, IS or IMPLEMENTS a
             class or interface.
    When:    _resolve_when_arms, for each WhenImplementsStmt in a statement list.
    Expects: node: the WhenImplementsStmt. binding: type-parameter name -> bound TypeRef.
             hierarchy: the type hierarchy, or None. symbols: the SymbolTables, or None.
             undecided: the list for undecidable tests. dropped: a set to collect the names
             the dead arm reads (W10091 asks this), or None.
    Returns: the live arm's statements as a list; None to leave the node.
    Mutates: `undecided`; `dropped`.
    Fails:   returns None, noted in `undecided`, when a decidable test lacks the symbol tables
             or the hierarchy (BOTH arms kept). None is no failure when the subject is not one
             of this class's type parameters: a VALUE subject is a runtime narrowing, and a
             generic method's own type parameter is bound per call.
    Errors:  never.

    ARRAY and FOREIGN_TYPE are the two shape categories beside PRIMITIVE:
    `opaque`'s one `wrap[T]` / `unwrap[T]` dispatches on them. VALUE CLASS never
    holds for a primitive's backing class. `IS NOT` negates an IS test only, as the emitter
    does. IMPLEMENTS also holds for a primitive in VALUE_CLASS_IFACE_IMPLEMENTERS.
    """
    param = getattr(node, "type_param_name", None)
    if param not in binding:
        return None
    # The tested type as written (`mod::X` joined): the hierarchy and group
    # tables below key a dependency's type by that spelling.
    iface = node.qualified_interface_name
    x = _underlying_name(binding[param])

    if getattr(node, "predicate", "IMPLEMENTS") == "IS":
        # Two shape categories beside PRIMITIVE: ARRAY — any
        # array argument, whatever its element (an array matches no element arm:
        # `_underlying_name` is None for it) — and FOREIGN_TYPE, a typed C handle.
        # `opaque`'s one `wrap[T]` / `unwrap[T]` dispatches on them.
        if iface == "ARRAY":
            held = _has_shape(binding[param])
        elif iface == "FOREIGN_TYPE":
            if symbols is None:
                undecided.append(f"WHEN {param} IS FOREIGN_TYPE: no symbol tables — BOTH arms kept")
                return None
            held = x is not None and x in (getattr(symbols, "foreign_type_names", None) or ())
        elif iface == "PRIMITIVE":
            held = x is not None and x in primitives.when_primitive_candidates()
        elif iface == "CLASS":
            # The qualifier atom's own test (`_type_satisfies_atom`): a class or an
            # interface the tables declare, value classes included.
            if symbols is None:
                undecided.append(f"WHEN {param} IS CLASS: no symbol tables — BOTH arms kept")
                return None
            held = (
                x is not None
                and not primitives.is_primitive(x)
                and (symbols.lookup_class(x) is not None or symbols.lookup_interface(x) is not None)
            )
        elif iface == "VALUE CLASS":
            # A value class, never a primitive's backing class.
            if symbols is None:
                undecided.append(f"WHEN {param} IS VALUE CLASS: no symbol tables — BOTH arms kept")
                return None
            cd = (
                symbols.lookup_class(x)
                if x is not None and not primitives.is_primitive(x)
                else None
            )
            held = cd is not None and bool(cd.is_value_class)
        elif (
            symbols is None
            and iface not in primitives.BAKED_GROUP_MEMBERS
            and not primitives.is_primitive(iface)
        ):
            undecided.append(f"WHEN {param} IS {iface}: no symbol tables — BOTH arms kept")
            return None
        elif (members := _group_direct_members(iface, symbols)) is not None:
            held = x is not None and any(
                x == (primitives.lower(m) if primitives.is_primitive(m) else m) for m in members
            )
        elif primitives.is_primitive(iface):
            held = x is not None and x == primitives.lower(iface)
        elif hierarchy is None:
            undecided.append(f"WHEN {param} IS {iface}: no hierarchy — BOTH arms kept")
            return None
        else:
            held = x is not None and _is_base_of(hierarchy, iface, x)
        if getattr(node, "negated", False):  # `IS NOT` — the emitter negates IS only
            held = not held
    elif hierarchy is None:
        undecided.append(f"WHEN {param} IMPLEMENTS {iface}: no hierarchy — BOTH arms kept")
        return None
    else:
        held = x is not None and (
            _is_base_of(hierarchy, iface, x)
            or x in primitives.VALUE_CLASS_IFACE_IMPLEMENTERS.get(iface, ())
        )
    if dropped is not None:
        # The dead arm leaves the instance, but not the source: a name it reads is
        # still read in the text the developer wrote (W10091 asks this).
        dropped.update(_names_read(node.else_body if held else node.if_body))
    return list((node.if_body if held else node.else_body) or [])


def _names_read(node, depth: int = 0) -> set:
    """Does:    collects every name a VarRef in `node` reads.
    When:    _select_when_arm, for the dead arm.
    Expects: node: an AST value. depth: the recursion depth.
    Returns: the names as a set; empty for scalars and None.
    Mutates: nothing.
    Fails:   stops descending past depth 90.
    Errors:  never.
    """
    out: set = set()
    if node is None or isinstance(node, (str, bytes, int, float, bool)) or depth > 90:
        return out
    if isinstance(node, ast.VarRef):
        out.add(node.name)
    if isinstance(node, (list, tuple)):
        for x in node:
            out |= _names_read(x, depth + 1)
    elif dataclasses.is_dataclass(node) and not isinstance(node, type):
        for f in dataclasses.fields(node):
            out |= _names_read(getattr(node, f.name, None), depth + 1)
    return out


def _resolve_when_arms(
    node,
    binding: dict,
    hierarchy,
    undecided: list,
    depth: int = 0,
    symbols=None,
    dropped: set | None = None,
):
    """Does:    selects the live arm of every decidable `WHEN` and SPLICES it into the statement
             list that held it; the dead arm is dropped.
    When:    instantiate; templates/methods, for generic-method instances.
    Expects: node: an AST value. binding: type-parameter name -> bound TypeRef. hierarchy:
             the type hierarchy, or None. undecided: the list for undecidable tests. depth:
             the recursion depth. symbols: the SymbolTables, or None. dropped: a set for the
             names dead arms read, or None.
    Returns: the rebuilt node; the same object where nothing changed.
    Mutates: `undecided` and `dropped`.
    Fails:   leaves an undecidable WHEN in place; stops descending past depth 90.
    Errors:  never.

    All 33 kernel WHEN sites are inside templated classes and all resolve statically.
    There is no `dead_arm` field to set (it is only a CFG edge label, and `verify/ir_cfg.py`
    deliberately walks BOTH arms), so selection is this pass's job and nothing downstream will
    do it.

    SPLICED, NOT NESTED. A `WHEN` is a statement, so the live arm's statements take its place
    in the enclosing list, the shape `analyze/build_conditionals.py:_resolve_stmts` already
    uses for `WHEN Build IS ...`. An arm returned as a list nested INSIDE the statement list
    is not a statement at all, and every pass that walks a body by node kind reads straight
    past it. The kernel shadow run found exactly that: four E1119 fall-throughs
    (`Array[DataValue].contains` and `DefaultHasher[String].hash` among them) whose only
    defect was a trailing `WHEN` turned into a nested list.
    """
    if node is None or isinstance(node, (str, bytes, int, float, bool)) or depth > 90:
        return node
    if isinstance(node, list):
        out: list = []
        for x in node:
            if isinstance(x, ast.WhenImplementsStmt):
                kept = _select_when_arm(x, binding, hierarchy, symbols, undecided, dropped)
                if kept is not None:
                    out.extend(
                        _resolve_when_arms(
                            kept, binding, hierarchy, undecided, depth + 1, symbols, dropped
                        )
                    )
                    continue
            out.append(
                _resolve_when_arms(x, binding, hierarchy, undecided, depth + 1, symbols, dropped)
            )
        return out
    if isinstance(node, tuple):
        return tuple(
            _resolve_when_arms(x, binding, hierarchy, undecided, depth + 1, symbols, dropped)
            for x in node
        )

    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        changes = {}
        for f in dataclasses.fields(node):
            v = getattr(node, f.name, None)
            nv = _resolve_when_arms(v, binding, hierarchy, undecided, depth + 1, symbols, dropped)
            if nv is not v:
                changes[f.name] = nv
        return _replace(node, **changes) if changes else node
    return node


def templates_of(program) -> dict:
    """Does:    collects every template the program declares, by bare name: the parametric
             classes AND the parametric interfaces (an interface is instantiated by
             the same pipeline, one more declaration kind).
    When:    templates/shadow and template_expansion_diagnostics, before the fixpoint; tests.
    Expects: program: the Program.
    Returns: {bare name: declaration}; a later declaration of a name replaces an earlier one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: dict = {}
    for d in list(getattr(program, "classes", ()) or ()) + list(
        getattr(program, "interfaces", ()) or ()
    ):
        if getattr(d, "type_params", None):
            out[d.name] = d
    return out


# DEAD-CANDIDATE 2026-12-03 — no caller in compiler/ or tests/: the edge string mirrors it
# rendered for are no longer re-rendered. Remove after a clean full run:
# def _edge_str(t) -> str:
#     """Does:    renders a parent edge in the parser's own spelling (`Base<arg, arg>`,
#              `ns::Name`) through `render_edge`, the one renderer.
#     When:    no caller: the edge string mirrors it rendered for are no longer re-rendered.
#     Expects: t: an edge TypeRef.
#     Returns: the rendering.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  none of its own; an error from render_edge propagates.
#     """
#     return render_edge(t)


def _home(name: str, symbols, module: str | None) -> str | None:
    """Does:    names the module a template is DECLARED in: its home, which names the instance,
             never the consuming module.
    When:    instantiate; templates/methods.
    Expects: name: the template's bare name. symbols: the SymbolTables, or None. module: the
             current module, or None.
    Returns: the declaring module recorded in the tables, else `module`.
    Mutates: nothing.
    Fails:   falls back to `module` when the tables record none.
    Errors:  never.
    """
    declared_in = symbols.declared_in if symbols is not None else {}
    return declared_in.get(name) or module


def _span_of(use) -> tuple | None:
    """Does:    reads a use site's location, for an instance's `instantiated_from`.
    When:    instantiate.
    Expects: use: the node that required the instance, or None.
    Returns: (file, line, col); None for no use or one with no line.
    Mutates: nothing.
    Fails:   returns None in those cases.
    Errors:  never.
    """
    if use is None or not getattr(use, "line", 0):
        return None
    return (getattr(use, "source_file", "") or "", use.line, getattr(use, "col", 0) or 0)


def _bare_param(t, binding) -> str | None:
    """Does:    names the type parameter a TypeRef names bare (`T`, not `T[]`, `T[N]` or
             `Box[T]`).
    When:    _stamp_presence_tests.
    Expects: t: a TypeRef, or None. binding: type-parameter name -> bound TypeRef.
    Returns: the parameter's name; None otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None or getattr(t, "name", None) not in binding:
        return None
    if (
        getattr(t, "params", None)
        or getattr(t, "is_array", False)
        or getattr(t, "fixed_dims", None)
    ):
        return None
    return t.name


def _stamp_presence_tests(decl, binding: dict) -> None:
    """Does:    stamps every `IS VALID` / `IS NOT VALID` whose subject was declared
             with a type parameter (a parameter, a local or a field typed `T`, or a field of a
             peer value of this very template) with `(T, the name T binds)`.
    When:    instantiate and templates/methods, before substitution, while the declared types
             still say `T`; tests/test_census_drive_2026_11_29.py.
    Expects: decl: the copied template declaration. binding: type-parameter name -> bound
             TypeRef.
    Returns: nothing.
    Mutates: `template_param` on each matching IsValidExpr in the methods and INITs.
    Fails:   leaves a test whose subject is not so declared unstamped.
    Errors:  never.

    Run 2 reads the stamp: a primitive binding answers the question, so the
    applicability check does not report it.
    """
    fields = {
        f.name: p
        for f in (getattr(decl, "fields", None) or [])
        if (p := _bare_param(getattr(f, "type", None), binding))
    }
    bodies = list(getattr(decl, "methods", None) or [])
    bodies += [
        b
        for b in [getattr(decl, "init", None)] + list(getattr(decl, "extra_inits", None) or [])
        if b
    ]
    own_name = getattr(decl, "name", None)

    def _same_template(t) -> bool:
        # A value of this very template (`REFERENCE CollisionNode[K, V, HASH] other`):
        # its fields are declared as this class's are, `other.key` a `K` like `.key`.
        """Does:    tests whether a parameter's type is a value of this very template
                 (`REFERENCE CollisionNode[K, V, HASH] other`): its fields are declared as this
                 class's are, so `other.key` is a `K` like `.key`.
        When:    _stamp_presence_tests, collecting peer parameters.
        Expects: t: a parameter's TypeRef, or None.
        Returns: True for a non-array TypeRef named as the template.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (
            t is not None
            and getattr(t, "name", None) == own_name
            and not getattr(t, "is_array", False)
        )

    for body_owner in bodies:
        names = {
            pr.name: p
            for pr in (getattr(body_owner, "params", None) or [])
            if (p := _bare_param(getattr(pr, "type", None), binding))
        }
        peers = {
            pr.name
            for pr in (getattr(body_owner, "params", None) or [])
            if _same_template(getattr(pr, "type", None))
        }
        stack = [getattr(body_owner, "body", None)]
        seen: set = set()
        found: list = []
        while stack:
            n = stack.pop()
            if n is None or isinstance(n, (str, bytes, int, float, bool)) or id(n) in seen:
                continue
            seen.add(id(n))
            if isinstance(n, (list, tuple)):
                stack.extend(n)
                continue
            if not dataclasses.is_dataclass(n) or isinstance(n, type):
                continue
            if isinstance(n, ast.VarDecl) and (p := _bare_param(n.type, binding)):
                names[n.name] = p
            if isinstance(n, ast.IsValidExpr):
                found.append(n)
            stack.extend(getattr(n, f.name, None) for f in dataclasses.fields(n))
        for test in found:
            subj = test.expr
            param = None
            if isinstance(subj, ast.VarRef):
                param = names.get(subj.name)
            elif isinstance(subj, ast.FieldAccess) and (
                isinstance(subj.obj, ast.SelfRef)
                or (isinstance(subj.obj, ast.VarRef) and subj.obj.name in peers)
            ):
                param = fields.get(subj.field)
            if param:
                test.template_param = (param, getattr(binding[param], "name", ""))


def _stamp_type_param_ownership(decl, tparams: set) -> None:
    """Does:    marks every plain `T` parameter as owning its argument, whatever `T` is bound to
             (`param_modes.param_owns`), while `T` is still a type parameter.
    When:    instantiate and templates/methods, before substitution.
    Expects: decl: the copied template declaration. tparams: its type-parameter names.
    Returns: nothing.
    Mutates: `owns = True` on each such parameter of its methods, operators and INITs.
    Fails:   leaves arrays and REFERENCE, MUTABLE REFERENCE, LOAD and variadic parameters
             alone.
    Errors:  never.

    After substitution the parameter reads `Money` or `int32`, a blittable that the same pass
    leaves a borrow, and the instance's `append(T value)` lowered to `Money&` where the
    generic took `T` by value (money, flag-on). The instance keeps the generic's answer.
    """
    owners = list(getattr(decl, "methods", None) or ())
    owners += list(getattr(decl, "operators", None) or ())
    if getattr(decl, "init", None) is not None:
        owners.append(decl.init)
    owners += list(getattr(decl, "extra_inits", None) or ())
    for m in owners:
        mtp = tparams | set(getattr(m, "type_params", None) or ())
        for p in getattr(m, "params", None) or ():
            t = getattr(p, "type", None)
            if (
                t is not None
                and getattr(t, "name", None) in mtp
                and not getattr(t, "is_array", False)
                and not (
                    getattr(p, "is_reference", False)
                    or getattr(p, "is_mutable_reference", False)
                    or getattr(p, "is_load", False)
                    or getattr(p, "variadic", False)
                )
            ):
                p.owns = True


def instantiate(
    template_decl, args, *, module: str | None = None, hierarchy=None, symbols=None, use=None
) -> SubstResult:
    """Does:    builds one instantiation: clone the template, stamp presence tests and parameter
             ownership, substitute, resolve WHEN arms, restamp nids, clear the parameters, and
             name it with its type symbol (`ENVZN:Array[ENVZN:String]`).
    When:    fixpoint, per worklist item; templates/crossmodule, for a dependency's template;
             tests.
    Expects: template_decl: the template's ClassDecl or InterfaceDecl. args: the type-argument
             TypeRefs, often the real program's own. module: the current module, or None.
             hierarchy: the type hierarchy, or None. symbols: the SymbolTables, or None. use:
             the node that required the instance, or None.
    Returns: a SubstResult: the instance (template_id, template_args copies of their own,
             instantiated_from, dropped_arm_reads set), its name, template, rendered
             arguments, and what stayed undecided.
    Mutates: nothing outside the new declaration; the arguments are deep-copied first.
    Fails:   records undecidable WHEN arms and shapes in the result's `undecided`.
    Errors:  ValueError from template_names.mangled_name for an argument it cannot name (a
             missing module is refused there, never invented).

    The arguments are copied because an instance holding the caller's originals lets a later
    in-place rewrite (RETARGET) reach the real program: found on the kernel, where
    `DataValue`'s real field was renamed and emit failed (E9061).

    DEEP COPY FIRST, THEN RE-STAMP ("re-stamp, never inherit"). `dataclasses.replace` copies
    every field including `nid` and returns an untouched subtree by identity, so an instance
    built by replace alone would read the TEMPLATE's types through `program.expr_types`, and
    restamping in place would corrupt the template through the shared nodes. The shadow run
    found this on the first module it was pointed at ("nid collision (m2partial)").
    `restamp_nids` also records `_nid_provenance`, the map back to the original that the "in
    instantiation of / required from" report needs.
    """
    # The arguments are the CALLER's TypeRefs — often the real program's own (the
    # collector hands over the use site's nodes). Substitution splices them into the
    # body and `template_args` keeps them, so an instance holding the originals lets
    # a later in-place rewrite (RETARGET) reach the real program: found on the
    # kernel, where `DataValue`'s real field was renamed and emit failed (E9061).
    args = tuple(_deepcopy(a) for a in args)
    tparams = [
        p if isinstance(p, str) else getattr(p, "name", str(p))
        for p in (getattr(template_decl, "type_params", ()) or ())
    ]
    binding = {p: a for p, a in zip(tparams, args)}
    undecided: list = []

    # DEEP COPY FIRST, THEN RE-STAMP — "re-stamp, never inherit".
    #
    # `dataclasses.replace` COPIES every field including `nid`, and returns an
    # untouched subtree BY IDENTITY. So a substituted class built by replace
    # alone carries its template's nids on every node, and shares the untouched
    # ones as the same objects. `nid` is the key into `program.expr_types`, so an
    # instantiation would read the TEMPLATE's types — and restamping in place
    # would corrupt the template through the shared nodes.
    #
    # The shadow run found this on the first module it was pointed at: run 2
    # aborted with "nid collision (m2partial): 2 duplicated nid(s) across 23
    # nodes". `ast_nodes` already warns of exactly this shape for deepcopy sites
    # and supplies `restamp_nids`, which also records `_nid_provenance` — the
    # map from a fabricated node back to its original that the "in instantiation
    # of / required from" report needs.
    decl = _deepcopy(template_decl)
    _stamp_presence_tests(decl, binding)
    _stamp_type_param_ownership(decl, set(tparams))
    decl = _subst_tree(decl, binding, undecided)
    dropped: set = set()
    decl = _resolve_when_arms(decl, binding, hierarchy, undecided, symbols=symbols, dropped=dropped)
    # The names the dropped arms read, for the advisories that judge the source
    # text (W10091). Set on an interface instance too, which simply never reads it.
    object.__setattr__(decl, "dropped_arm_reads", frozenset(dropped))
    _restamp(decl)

    rendered = tuple(render_arg(a) for a in args)
    # The type symbol (names.py): `ENVZN:Array[ENVZN:String]` — template and
    # every declared-type argument module-qualified, primitives bare. A missing
    # module is refused there, never invented.
    declared_in = symbols.declared_in if symbols is not None else {}
    template_name = getattr(template_decl, "name", "?")
    home = _home(template_name, symbols, module)
    name = template_names.mangled_name(home, template_name, args, declared_in)
    # The origin, as data — read by every later phase instead of the name.
    decl = _replace(
        decl,
        name=name,
        type_params=[],
        template_id=f"{home}:{template_name}",
        # Copies of their own, re-stamped: the args may be another
        # instance's nodes, and a shared nid aborts run 2.
        template_args=[_restamp(_deepcopy(a)) for a in args],
        instantiated_from=_span_of(use),
    )

    return SubstResult(
        decl=decl,
        name=name,
        template=getattr(template_decl, "name", "?"),
        args=rendered,
        undecided=tuple(undecided),
    )


# ── the fixpoint ─────────────────────────────────────────────────────────────
@dataclasses.dataclass(frozen=True)
class FixpointResult:
    items: tuple[SubstResult, ...]
    rounds: int
    undecided: tuple[str, ...]
    # (template, rendered args) the qualifier rejected — never instantiated.
    skipped: tuple = ()


def _parametric_refs(node, out: list, depth: int = 0) -> None:
    """Does:    collects every TypeRef with type arguments in `node`, plus the uses nothing wrote
             down: a native array's backing instance (`NativeArray[elem]` /
             `NativeNdArray[elem]`) and a CREATE that names a template by string with
             TypeRef arguments (`CREATE ChainedHashDictionary[V, int64, H]()` in `Set`'s INIT).
    When:    fixpoint, on each new instance, for what substituting required.
    Expects: node: an AST value. out: the list to append to. depth: the recursion depth.
    Returns: nothing.
    Mutates: `out`.
    Fails:   stops descending past depth 90.
    Errors:  never.

    Without the CREATE case the fixpoint never generated the dictionary a Set instance
    constructs (a RETARGET miss).
    """
    if node is None or isinstance(node, (str, bytes, int, float, bool)) or depth > 90:
        return
    if isinstance(node, ast.TypeRef):
        if getattr(node, "params", None):
            out.append(node)
        for p in node.params or ():
            _parametric_refs(p, out, depth + 1)
        _nb = _native_backing(node)
        if _nb is not None:
            # A native array IS its backing instance (`NativeArray[elem]` /
            # `NativeNdArray[elem]`), so naming one uses the template.
            _tname, _elem = _nb
            out.append(
                ast.TypeRef(
                    name=_tname,
                    params=[_elem],
                    line=getattr(node, "line", 0),
                    source_file=getattr(node, "source_file", ""),
                )
            )
        return
    if isinstance(node, (list, tuple)):
        for x in node:
            _parametric_refs(x, out, depth + 1)
        return
    if isinstance(node, ast.CreateExpr) and node.type_args:
        # `CREATE ChainedHashDictionary[V, int64, H]()` in `Set`'s INIT names a
        # template by STRING, with its arguments as TypeRefs: as a use it is a
        # TypeRef nothing wrote down. Without it the fixpoint never generated the
        # dictionary a Set instance would construct (a RETARGET miss).
        out.append(
            ast.TypeRef(
                name=node.class_name,
                params=list(node.type_args),
                namespace=node.class_namespace,
                line=getattr(node, "line", 0),
                source_file=getattr(node, "source_file", ""),
            )
        )
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        for f in dataclasses.fields(node):
            _parametric_refs(getattr(node, f.name, None), out, depth + 1)


def _array_element(t):
    """Does:    builds the element of a 1-D array occurrence: its NAME without its SHAPE (the
             24-field trap), keeping the adjective that is part of the name
             (`UNSAFE.HANDLE[]` names `UNSAFE.HANDLE`, I.I.viii(b)).
    When:    _native_backing.
    Expects: t: an array TypeRef.
    Returns: an array of arrays' own `element`, whole; otherwise a new TypeRef with t's name,
             type arguments, namespace and runtime adjectives.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(t, "element", None) is not None:
        return t.element
    return ast.TypeRef(
        name=t.name,
        params=list(t.params or []),
        namespace=t.namespace,
        runtime_adjectives=list(getattr(t, "runtime_adjectives", None) or []),
    )


def _native_backing(t):
    """Does:    names the backing template of a native array:
             `NativeArray[elem]` for a one-axis array, `NativeNdArray[elem]` for an
             N-D one of any rank.
    When:    _parametric_refs; templates/collect and templates/methods; common/template_names.
    Expects: t: a TypeRef.
    Returns: (the template's name, the element TypeRef); None for any other type.
    Mutates: nothing.
    Fails:   returns None for a non-array.
    Errors:  never.

    A fixed `T[N]` / `T[M,N]` stores C's own cells, and its methods are that same instance's,
    reached through a view of the cells.
    """
    if _is_one_d_array(t):
        return "NativeArray", _array_element(t)
    if getattr(t, "is_ndarray", False):
        return "NativeNdArray", _array_element(t)
    return None


def _is_one_d_array(t) -> bool:
    """Does:    tests whether a TypeRef is a one-axis native array: `T[]`, `T[N+]` or a fixed
             `T[N]` (never N-D).
    When:    _native_backing.
    Expects: t: a TypeRef.
    Returns: True for such an array.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(t, "is_ndarray", False):
        return False
    fixed = getattr(t, "fixed_dims", None)
    return bool(
        getattr(t, "is_array", False) or getattr(t, "is_sso", False) or (fixed and len(fixed) == 1)
    )


def fixpoint(
    seeds,
    templates: dict,
    *,
    module: str | None = None,
    hierarchy=None,
    symbols=None,
    max_rounds: int = 12,
) -> FixpointResult:
    """Does:    instantiates `seeds`, then whatever THOSE instantiations require, until closed.
    When:    templates/shadow (the instantiation and reach runs); tests.
    Expects: seeds: (template, args) or (template, args, use) items. templates: bare name ->
             template declaration. module: the current module, or None. hierarchy: the type
             hierarchy, or None. symbols: the SymbolTables, or None. max_rounds: the
             non-termination backstop.
    Returns: a FixpointResult: the instances, the rounds taken, everything undecided, and the
             (template, rendered args) never instantiated.
    Mutates: `qualifier_admitted = True` on each instance's declaration.
    Fails:   skips, and records, an item with the wrong number of type arguments (here or
             nested), one the qualifier rejects, or one no type symbol can name (a
             fixed/N-D array); the use site's E2133 / E6092 / qualifier error is
             reported once, by run 2. Skips a template with no declaration (a dependency that
             did not publish it: crossmodule.unavailable reports E9062). Notes non-convergence
             in `undecided`.
    Errors:  none of its own; an error from instantiate other than ValueError propagates.

    MANDATORY, NOT AN OPTIMIZATION. In `m2partial` the whole program's ground set is
    `HalfBound[int32]`: `Pair[int32,int64]` appears NOWHERE in the source and exists only as a
    consequence of substituting `X:=int32` into `HalfBound`'s field type `Pair[X, int64]`. A
    single pass over what the program mentions therefore misses a class the program genuinely
    needs, and the miss is invisible.

    Measured closures: `Array[int32]` -> 4 items in 2 rounds, `Array[String]` -> 6,
    `ChainedHashDictionary[String,int32,DefaultHasher[String]]` -> 11 items in 3 rounds,
    spanning CLASS, VALUE_CLASS and INTERFACE (so instantiated INTERFACES are worklist members
    too). Real modules: 8 items each. Items are keyed on the structured instance key, so one type
    spelled two ways (`m::Widget`, `Widget`) is one instance. Hitting `max_rounds` means
    the closure is not converging, a defect to surface rather than a limit to quietly accept.
    """
    from .key import ast_key

    declared_in = symbols.declared_in if symbols is not None else {}
    done: dict = {}
    skipped: set = set()
    skipped_record: list = []
    undecided: list = []
    # A seed is (template, args) or (template, args, the use that required it).
    work = [(seed[0], tuple(seed[1]), seed[2] if len(seed) > 2 else None) for seed in seeds]
    rounds = 0

    while work and rounds < max_rounds:
        rounds += 1
        nxt: list = []
        for tname, args, use in work:
            # Keyed on the STRUCTURED instance key — the key `collect` uses — so one
            # type spelled two ways (`m::Widget`, `Widget`) is one instance.
            key = (tname, tuple(ast_key(a, declared_in) for a in args))
            if key in done or key in skipped:
                continue
            tdecl = templates.get(tname)
            if tdecl is None:
                # No declaration to substitute into: a dependency that did not
                # publish it (crossmodule.unavailable reports that, E9062).
                continue
            if len(args) != len(getattr(tdecl, "type_params", ()) or ()) or any(
                _misapplied(a, templates) for a in args
            ):
                # Wrong number of type arguments, here or in an argument
                # (`Crate[Tag]` with `Tag` parametric): no instance — a body with
                # a parameter left unbound is not code. The use site's E2133 /
                # E6092 is reported once, by run 2 (as for a qualifier refusal).
                skipped.add(key)
                skipped_record.append((tname, tuple(render_arg(a) for a in args)))
                continue
            if not _qualifier_admits(tdecl, args, symbols):
                # Never analyze a body over an argument the qualifier
                # rejects; the use-site diagnostic is reported once, by run 2.
                skipped.add(key)
                skipped_record.append((tname, tuple(render_arg(a) for a in args)))
                continue
            try:
                res = instantiate(
                    tdecl, args, module=module, hierarchy=hierarchy, symbols=symbols, use=use
                )
            except ValueError as refused:
                # An argument no type symbol can name (a fixed/N-D array): recorded,
                # never named after its element — two instances under one name.
                undecided.append(f"{tname}: {refused}")
                skipped.add(key)
                skipped_record.append((tname, tuple(render_arg(a) for a in args)))
                continue
            # The qualifier admitted these arguments (above): the judgment the
            # instance's qualifier copy owes (QUALIFIER_ADMITS_INSTANCE).
            setattr(res.decl, "qualifier_admitted", True)  # `decl` is typed `object`
            done[key] = res
            undecided.extend(res.undecided)

            # what did substituting REQUIRE that nobody wrote down?
            refs: list = []
            _parametric_refs(res.decl, refs)
            for r in refs:
                if r.name in templates:
                    nxt.append((r.name, tuple(r.params or ()), r))
        work = nxt

    if work:
        undecided.append(
            f"fixpoint did not converge in {max_rounds} rounds; "
            f"{len(work)} item(s) still pending — closure may be unbounded"
        )
    return FixpointResult(
        items=tuple(done.values()),
        rounds=rounds,
        undecided=tuple(undecided),
        skipped=tuple(skipped_record),
    )


def _misapplied(arg, templates: dict) -> bool:
    """Does:    tests whether `arg`, or any argument nested in it, names a template with the
             wrong number of type arguments, a parametric template spelled bare included.
    When:    fixpoint, before instantiating; tests/test_templates_substitute.py.
    Expects: arg: a type-argument TypeRef. templates: bare name -> template declaration.
    Returns: True when one does.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    name = getattr(arg, "name", None)
    params = list(getattr(arg, "params", None) or ())
    decl = templates.get(name) if name else None
    if decl is not None and len(params) != len(getattr(decl, "type_params", ()) or ()):
        return True
    return any(_misapplied(p, templates) for p in params)


def _qualifier_admits(tdecl, args, symbols, home: "str | None" = None) -> bool:
    """Does:    the one authority on whether arguments satisfy a template's qualifier:
             `template_qualifier_diagnostics._type_satisfies_constraint` per constrained
             parameter.
    When:    fixpoint, before instantiating; templates/methods, for a generic method.
    Expects: tdecl: the template declaration. args: the type-argument TypeRefs. symbols: the
             SymbolTables, or None. home: the template's module when it is a DEPENDENCY's, or
             None.
    Returns: True when every constrained parameter's argument satisfies its constraint; True
             for no qualifier, an unconstrained parameter, an argument that still holds a type
             parameter (the qualifier is asked of the binding, later), and an `UNSAFE` handle
             element of an array backing class.
    Mutates: nothing.
    Fails:   returns False on the first argument that does not satisfy.
    Errors:  none of its own; an error from _type_satisfies_constraint propagates.

    With `home`, the qualifier was written in that module, so a bare atom (`IS Fillable`)
    names the home's type, which the caller's tables key as `home::Fillable`.
    `UNSAFE.HANDLE[]` is legal (I.I.viii(b), I.K.ii(h.vi)), and behind the switch gate it IS
    `NativeArray[UNSAFE.HANDLE]`: the array templates admit every element an array may
    hold. The PRIMITIVE atom itself is unchanged.
    """
    qual = getattr(tdecl, "qualifier", None)
    if qual is None:
        return True
    if home and symbols is not None and getattr(symbols, "current_module", None) != home:
        qual = _qualified_from(qual, home, symbols)
    from compiler.analyze.template_qualifier_diagnostics import (
        _constraint_for,
        _type_satisfies_constraint,
    )

    tparams = [
        p if isinstance(p, str) else getattr(p, "name", str(p))
        for p in (getattr(tdecl, "type_params", ()) or ())
    ]
    for tp, arg in zip(tparams, args):
        tc = _constraint_for(qual, tp)
        if tc is None:
            continue
        if _has_type_param(arg, set(tparams)):
            continue  # not ground: the qualifier is asked of the binding, later
        if (
            getattr(tdecl, "name", None) in primitives.ARRAY_BACKING_CLASSES
            and "UNSAFE" in (getattr(arg, "runtime_adjectives", None) or ())
            and getattr(arg, "name", None) in primitives.UNSAFE_PRIMITIVE_TYPES
        ):
            # `UNSAFE.HANDLE[]` is legal (I.I.viii(b), I.K.ii(h.vi)), and behind the switch
            # gate it IS `NativeArray[UNSAFE.HANDLE]`: the array templates admit
            # every element an array may hold. The PRIMITIVE atom itself is unchanged.
            continue
        if not _type_satisfies_constraint(arg, tc, symbols):
            return False
    return True


def _qualified_from(qual, home: str, symbols):
    """Does:    copies `qual` so its atoms name the home module's interfaces and groups by the
             caller's key for them (`Fillable` -> `liba::Fillable`).
    When:    _qualifier_admits, for a dependency's template; tests/test_qualified_name_storage.py.
    Expects: qual: the template's qualifier. home: the template's module. symbols: the
             caller's SymbolTables.
    Returns: the copy; an atom the home declares, with no namespace, gets the home as its
             `name_namespace` (stored apart from its bare name).
    Mutates: nothing outside the copy.
    Fails:   leaves an atom unqualified when the home does not declare it, or is the
             caller's own module.
    Errors:  never.

    The caller's tables may hold the bare name too, but its own types implement the qualified
    one.
    """
    q = _deepcopy(qual)
    local_module = getattr(symbols, "current_module", None)

    def home_declares(name: str) -> bool:
        """Does:    tests whether the home module, a dependency of the caller, declares an interface
                 or group named `name` (by module, not by a joined `home::name`
                 key).
        When:    _qualified_from, per atom.
        Expects: name: the atom's bare name.
        Returns: True when it does; False when the home is the caller's own module or the tables
                 cannot answer by module.
        Mutates: nothing.
        Fails:   returns False in those cases.
        Errors:  never.
        """
        if home == local_module or not hasattr(symbols, "declaration"):
            return False
        return (
            symbols.declaration("interfaces", name, home) is not None
            or symbols.declaration("groups", name, home) is not None
        )

    for tc in getattr(q, "constraints", None) or ():
        for conj in getattr(tc, "alternatives", None) or ():
            for atom in getattr(conj, "atoms", None) or ():
                name = getattr(atom, "name", "") or ""
                if name and atom.name_namespace is None and home_declares(name):
                    atom.name_namespace = home
    return q


def _has_type_param(t, tparams: set) -> bool:
    """Does:    tests whether a TypeRef names a type parameter, at any depth of its arguments.
    When:    _qualifier_admits.
    Expects: t: a TypeRef. tparams: the type-parameter names.
    Returns: True when it or a nested argument does.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return getattr(t, "name", None) in tparams or any(
        _has_type_param(p, tparams) for p in (getattr(t, "params", None) or ())
    )
