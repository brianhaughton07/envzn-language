# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/substitute.py — template -> concrete AST (#76 §6.3).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.substitute
#
# WHY THIS RUNS ON THE AST, PRE-build_ir. A template body does not merely LACK
# ownership information — it carries WRONG information. §6.5 diffed a substituted
# template against a hand-written concrete twin and the substantive differences
# are exactly the memory-safety facts:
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
# And note the trap §6.5 names: for `T := int32` all three methods AGREE. The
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
from compiler.common.supertype_edges import render_edge


def _replace(node, **changes):
    """`dataclasses.replace` that keeps a node's NON-FIELD attributes. Passes mark
    declarations with plain attributes — serde's `SERDE_SYNTH` on an injected
    `toJson()` (empty body, `build_ir` supplies it) — and `replace` rebuilds through
    `__init__`, which drops them: the instance's `toJson` lost its marker and
    definite-return reported E1119 (genericCloneInheritanceSmoke, flag-on).

    It also keeps the node's `nid`. An expression's nid is a FIELD, which `replace`
    copies; every other node's nid is an ATTRIBUTE stamped by `__init__` (Phase 7
    of 11, step 17), so `replace` gave the rebuilt node a fresh one. The rebuilt
    node stands for the same template node, and `restamp_nids` records whatever nid
    it holds as its origin — so a fresh nid cut a declaration or statement off from
    the template, and the verdict ledger counted it once per instance (step 20).
    The node it replaces is discarded, so the nid stays unique."""
    out = dataclasses.replace(node, **changes)
    names = {f.name for f in dataclasses.fields(node)}
    for k, v in vars(node).items():
        if k not in names and (k not in vars(out) or k == "nid"):
            object.__setattr__(out, k, v)
    return out


def _deepcopy(node):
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
# is-BORROW error §6.5 measures, manufactured by the substituter itself. Caught
# by testing `REFERENCE T` rather than only `T` and `T[]`.
_BINDING_SITE_FIELDS = (
    "is_reference",
    "is_mutable_reference",
    "is_optional",
    "is_storage",
    "is_brace",
)  # is_brace: DEAD-CANDIDATE 2026-10-13, never set (see ast_nodes)


def _has_shape(t) -> bool:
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


# DEAD-CANDIDATE 2026-10-14 — the `ENVZN$Array[int32]` name, replaced by the §9 type
# symbol (`analyze/templates/names.mangled_name`, Phase 2 of the template-monomorphization
# plan). Its last caller was `instantiate` above. Remove after a clean full-suite run.
# def mangled_name(module: str | None, template: str, args) -> str:
#     """`ENVZN$Array[int32]` — the mangled form used AS the in-memory name (§6.3).
#
#     Nothing lexes an in-memory name, so the mangled form can be the name itself.
#     E1033 is a LEXER rule and does not apply here, and because no user identifier
#     can contain `$` or `[`, the name is collision-proof BY CONSTRUCTION against
#     E9010 (duplicate type names) and E9040 (unshadowable kernel names).
#     Diagnostics then print `Array[int32]` — readable for free.
#     """
#     head = f"{module}${template}" if module else template
#     return f"{head}[{','.join(args)}]"


def render_arg(t) -> str:
    """A readable rendering of one type argument, for the name and diagnostics."""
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
    """A growable 1-D `T[]` (an `EvArray`) — not fixed, pre-sized, N-D or optional."""
    return (
        bool(getattr(t, "is_array", False))
        and not getattr(t, "fixed_dims", None)
        and not getattr(t, "is_sso", False)
        and not getattr(t, "is_ndarray", False)
        and not getattr(t, "is_optional", False)
    )


def substitute_typeref(t, binding: dict, undecided: list):
    """Return `t` with any bound type parameter replaced, SHAPE PRESERVED.

    The occurrence keeps every shape modifier it had; only the nominal identity
    (`name`, `namespace`, `params`) comes from the binding. That asymmetry is the
    whole of the 24-field trap: `T[]` under `T:=int32` must become `int32[]`.
    """
    if not isinstance(t, ast.TypeRef):
        return t

    # recurse into type arguments first — `Pair[X, int64]` under `X:=int32`
    params = getattr(t, "params", None) or ()
    new_params = tuple(substitute_typeref(p, binding, undecided) for p in params)
    changed_params = any(a is not b for a, b in zip(new_params, params)) or len(new_params) != len(
        params
    )

    bound = binding.get(getattr(t, "name", None))
    if bound is None:
        if changed_params:
            return _replace(t, params=list(new_params))
        return t

    if _is_plain_array(t) and _is_plain_array(bound):
        # `T[]` where `T := int32[]` — an array whose element is `int32[]` (#435).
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
    # type's default (I.D.iv, gh #423), so the proof of an instance reads it here.
    vars(out)["_type_parameter"] = t.name
    return out


def _subst_tree(node, binding: dict, undecided: list, depth: int = 0):
    """Rebuild `node` with every `TypeRef` substituted. Reflective, bottom-up.

    Reflective over `dataclasses.fields` for the same reason the site stamper is:
    a node type added later is traversed with nobody editing this file. A
    hand-written visitor here would silently skip whatever it had not been taught.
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
    """What `_ev_underlying_t<T>` names for a bound argument, in the vocabulary the
    predicates compare: a primitive's C++ type — so aliases compare equal, as
    `std::is_same_v` does — or a class / interface's own name. None for a shaped
    bound: an array lowers to a hand-written array template that no WHEN
    predicate matches."""
    if _has_shape(t):
        return None
    name = getattr(t, "name", "") or ""
    if primitives.is_primitive(name):
        return primitives.lower(name)
    return name or None


def _is_base_of(hierarchy, base: str, x: str) -> bool:
    """`std::is_base_of_v<base, x>` over the declared edges: `x` is `base`; a class
    whose EXTENDS chain reaches it; a class (or ancestor) implementing `base` or an
    interface that extends it; or an interface extending it. The hierarchy's
    `class_implements_interface` alone is not this — it deliberately skips
    interface-EXTENDS, which C++ inheritance does not."""
    if hierarchy.class_is_or_extends(x, base):
        return True
    for c in (x, *hierarchy.class_ancestors(x)):
        if any(hierarchy.interface_is_or_extends(i, base) for i in hierarchy.direct_implements(c)):
            return True
    return hierarchy.interface_is_or_extends(x, base)


def _group_direct_members(name: str, symbols) -> list | None:
    """A GROUP's DIRECT members, or None if `name` is not a group — the list the
    emitter tests member by member (`when.py:_group_member_names`: baked groups
    first, then declared ones). Not the transitive closure: there, a member that
    is itself a group matches nothing."""
    if name in primitives.BAKED_GROUP_MEMBERS:
        return list(primitives.BAKED_GROUP_MEMBERS[name])
    decl = (getattr(symbols, "groups", None) or {}).get(name)
    if decl is None:
        return None
    return list(decl.qualified_members)  # as written: compared against bound names


def _select_when_arm(
    node, binding: dict, hierarchy, symbols, undecided: list, dropped: set | None = None
):
    """The live arm of one `WHEN` as a statement list, or None to leave the node.

    None is not a failure when the subject is not one of this class's type
    parameters: a VALUE subject is a runtime narrowing, and a generic method's own
    type parameter is bound per call (§11), not per class — both correctly stay.
    It is recorded as undecided only when a decidable test lacks the tables to
    decide it."""
    param = getattr(node, "type_param_name", None)
    if param not in binding:
        return None
    # The tested type as written (`mod::X` joined): the hierarchy and group
    # tables below key a dependency's type by that spelling.
    iface = node.qualified_interface_name
    x = _underlying_name(binding[param])

    if getattr(node, "predicate", "IMPLEMENTS") == "IS":
        # Two shape categories beside PRIMITIVE (Brian, 2026-10-29): ARRAY — any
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
            # A value class (2026-11-10), never a primitive's backing class.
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
    """Every name a VarRef in `node` reads."""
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
    """Select the live arm of every decidable `WHEN` and SPLICE it into the
    statement list that held it; the dead arm is dropped.

    §6.3: all 33 kernel WHEN sites are inside templated classes and all resolve
    statically. There is no `dead_arm` field to set — it is only a CFG edge label,
    and `verify/ir_cfg.py` deliberately walks BOTH arms — so selection is this
    pass's job and nothing downstream will do it. Which arm is live is decided by
    `_select_when_arm`, against the predicate the emitter would emit.

    SPLICED, NOT NESTED. A `WHEN` is a statement, so the live arm's statements take
    its place in the enclosing list — the shape `analyze/build_conditionals.py:
    _resolve_stmts` already uses for `WHEN Build IS …`. An arm returned as a list
    nested INSIDE the statement list is not a statement at all, and every pass that
    walks a body by node kind reads straight past it. The kernel shadow run found
    exactly that (2026-09-14): four E1119 fall-throughs — `Array[DataValue].contains`
    and `DefaultHasher[String].hash` among them — whose only defect was a trailing
    `WHEN` turned into a nested list.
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
    """Every template the program declares, by bare name: the parametric classes
    AND the parametric interfaces (§6.6, R9 — an interface is instantiated by the
    same pipeline, one more declaration kind)."""
    out: dict = {}
    for d in list(getattr(program, "classes", ()) or ()) + list(
        getattr(program, "interfaces", ()) or ()
    ):
        if getattr(d, "type_params", None):
            out[d.name] = d
    return out


def _edge_str(t) -> str:
    """A parent edge in the parser's own spelling (`Base<arg, arg>`, `ns::Name`) —
    `render_edge`, the one renderer (Phase 8 of 11, step 6a)."""
    return render_edge(t)


# DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a) — the edge STRING mirrors are no longer
# read outside the parser: every reader (conformance included) takes the substituted
# edge REFS through compiler/common/supertype_edges.py, so re-rendering the strings
# is dead work. Remove after a clean full-suite run.
# def _rewrite_edge_mirrors(decl):
#     """M4 (§6.3.1 item 5): after substitution the edge REFS hold the arguments
#     (`Ranked[Box[int32]]`), so the string mirrors are re-rendered from them —
#     otherwise conformance compares the instance against the template's `T`
#     (E7010 ×4 on the kernel). The refs are the source of truth (#220)."""
#     changes: dict = {}
#     if isinstance(decl, ast.ClassDecl):
#         refs = list(decl.implements_refs or ())
#         if refs and len(refs) == len(decl.implements or ()):
#             changes["implements"] = [_edge_str(r) for r in refs]
#             changes["implements_args"] = [[_edge_str(p) for p in (r.params or ())] for r in refs]
#         ext = decl.extends_ref
#         if ext is not None and decl.extends:
#             changes["extends"] = _edge_str(ext)
#             changes["extends_args"] = [_edge_str(p) for p in (ext.params or ())]
#     elif isinstance(decl, ast.InterfaceDecl):
#         refs = list(decl.extends_refs or ())
#         if refs and len(refs) == len(decl.extends or ()):
#             changes["extends"] = [_edge_str(r) for r in refs]
#             changes["extends_args"] = [[_edge_str(p) for p in (r.params or ())] for r in refs]
#     return _replace(decl, **changes) if changes else decl


def _home(name: str, symbols, module: str | None) -> str | None:
    """The module a template is DECLARED in — its home, which names the instance
    (§9), never the consuming module."""
    declared_in = symbols.declared_in if symbols is not None else {}
    return declared_in.get(name) or module


def _span_of(use) -> tuple | None:
    if use is None or not getattr(use, "line", 0):
        return None
    return (getattr(use, "source_file", "") or "", use.line, getattr(use, "col", 0) or 0)


def _bare_param(t, binding) -> str | None:
    """The type parameter a TypeRef names bare (`T`, not `T[]` or `Box[T]`), or None."""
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
    """R24 (§6.4.2): stamp every `IS VALID` / `IS NOT VALID` whose subject was
    declared with a type parameter — a parameter, a local or a field typed `T` —
    with `(T, the name T binds)`. Run before substitution, while the declared
    types still say `T`. Run 2 reads the stamp: a primitive binding answers the
    question (R25), so the applicability check does not report it."""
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
    """A plain `T` parameter OWNS its argument, whatever `T` is bound to (§4.2 row 5;
    `param_modes.param_owns`). Decided here, while `T` is still a type parameter:
    after substitution the parameter reads `Money` or `int32`, a blittable that the
    same pass leaves a borrow, and the instance's `append(T value)` lowered to
    `Money&` where the generic took `T` by value (money, flag-on). The instance
    keeps the generic's answer."""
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
    """One instantiation: clone, substitute, resolve WHEN, clear params, name it."""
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
    # map from a fabricated node back to its original that §8's "in instantiation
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
    # The §9 type symbol (names.py): `ENVZN:Array[ENVZN:String]` — template and
    # every declared-type argument module-qualified, primitives bare. It replaced
    # the `ENVZN$Array[String]` form in Phase 2 (2026-10-14); a missing module is
    # refused there, never invented.
    declared_in = symbols.declared_in if symbols is not None else {}
    template_name = getattr(template_decl, "name", "?")
    home = _home(template_name, symbols, module)
    name = template_names.mangled_name(home, template_name, args, declared_in)
    # DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a) — see `_rewrite_edge_mirrors`.
    # decl = _rewrite_edge_mirrors(decl)
    # The origin, as data (§6.3.1 item 2) — read by every later phase instead of the name.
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
    # (template, rendered args) the qualifier rejected — never instantiated (§6.0.8 #3).
    skipped: tuple = ()


def _parametric_refs(node, out: list, depth: int = 0) -> None:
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
            # `NativeNdArray[elem]`), so naming one uses the template (§19.2).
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
        # dictionary a Set instance constructs (RETARGET misses, Phase 5 census).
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
    """The element of a 1-D array occurrence: its NAME without its SHAPE (the 24-field
    trap above), keeping the adjective that is part of the name (`UNSAFE.HANDLE[]`
    names `UNSAFE.HANDLE`, I.I.viii(b)). An array of arrays carries its element
    whole (`element`)."""
    if getattr(t, "element", None) is not None:
        return t.element
    return ast.TypeRef(
        name=t.name,
        params=list(t.params or []),
        namespace=t.namespace,
        runtime_adjectives=list(getattr(t, "runtime_adjectives", None) or []),
    )


def _native_backing(t):
    """(the backing template's name, the element) when `t` IS a native array's
    backing instance (native-array-primitive-design §19.2): `NativeArray[elem]` for a
    one-axis array, `NativeNdArray[elem]` for an N-D one of any rank. A fixed `T[N]` /
    `T[M,N]` stores C's own cells, and its methods are that same instance's, reached
    through a view of the cells (§3; the view switch, 2026-11-05). None otherwise."""
    if _is_one_d_array(t):
        return "NativeArray", _array_element(t)
    if getattr(t, "is_ndarray", False):
        return "NativeNdArray", _array_element(t)
    return None


def _is_one_d_array(t) -> bool:
    """`T[]`, `T[N+]` or a fixed `T[N]`: a one-axis native array (never N-D)."""
    if getattr(t, "is_ndarray", False):
        return False
    fixed = getattr(t, "fixed_dims", None)
    return bool(
        getattr(t, "is_array", False) or getattr(t, "is_sso", False) or (fixed and len(fixed) == 1)
    )


# DEAD-CANDIDATE 2026-11-04 — the native-array switch retired the gate (native-array-primitive §19.3); remove after a clean full run:
# def _native_arrays_on() -> bool:
#     from compiler.common.native_gate import native_arrays_on
#     return native_arrays_on()


def fixpoint(
    seeds,
    templates: dict,
    *,
    module: str | None = None,
    hierarchy=None,
    symbols=None,
    max_rounds: int = 12,
) -> FixpointResult:
    """Instantiate `seeds`, then whatever THOSE instantiations require, until closed.

    MANDATORY, NOT AN OPTIMIZATION (§6.3). In `m2partial` the whole program's
    ground set is `HalfBound[int32]` — `Pair[int32,int64]` appears NOWHERE in the
    source and exists only as a consequence of substituting `X:=int32` into
    `HalfBound`'s field type `Pair[X, int64]`. A single pass over what the
    program mentions therefore misses a class the program genuinely needs, and
    the miss is invisible: nothing in the source is wrong, the type simply never
    gets generated.

    Measured closures: `Array[int32]` -> 4 items in 2 rounds, `Array[String]` ->
    6, `ChainedHashDictionary[String,int32,DefaultHasher[String]]` -> 11 items in
    3 rounds, spanning CLASS, VALUE_CLASS and INTERFACE (so instantiated
    INTERFACES are worklist members too). Real modules: 8 items each.

    `max_rounds` is a non-termination backstop, not a policy. Hitting it means
    the closure is not converging, which is a defect to surface rather than a
    limit to quietly accept — so it is reported in `undecided`.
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
            # Keyed on the STRUCTURED §6.1 key — the key `collect` uses — so one
            # type spelled two ways (`m::Widget`, `Widget`) is one instance (#426).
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
                # §6.0.8 #3: never analyze a body over an argument the qualifier
                # rejects; the use-site diagnostic is reported once, by run 2.
                skipped.add(key)
                skipped_record.append((tname, tuple(render_arg(a) for a in args)))
                continue
            try:
                res = instantiate(
                    tdecl, args, module=module, hierarchy=hierarchy, symbols=symbols, use=use
                )
            except ValueError as refused:
                # An argument §9 cannot name (a fixed/N-D array, #435): recorded,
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
    """Does `arg`, or any argument nested in it, name a template with the wrong
    number of type arguments — a parametric template spelled bare included?"""
    name = getattr(arg, "name", None)
    params = list(getattr(arg, "params", None) or ())
    decl = templates.get(name) if name else None
    if decl is not None and len(params) != len(getattr(decl, "type_params", ()) or ()):
        return True
    return any(_misapplied(p, templates) for p in params)


def _qualifier_admits(tdecl, args, symbols, home: "str | None" = None) -> bool:
    """The one authority on whether an argument satisfies a template's qualifier:
    `template_qualifier_diagnostics._type_satisfies_constraint` (§6.0.8 #3). A
    template without a qualifier, or a parameter it does not constrain, admits.

    `home` is the template's module when it is a DEPENDENCY's: its qualifier was
    written in that module, so a bare atom (`IS Fillable`) names the home's type,
    which the caller's tables key as `home::Fillable` (#468)."""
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
            # gate it IS `NativeArray[UNSAFE.HANDLE]` (§19.2): the array templates admit
            # every element an array may hold. The PRIMITIVE atom itself is unchanged.
            continue
        if not _type_satisfies_constraint(arg, tc, symbols):
            return False
    return True


def _qualified_from(qual, home: str, symbols):
    """A copy of `qual` whose atoms name the home module's interfaces and groups by
    the caller's key for them (`Fillable` → `liba::Fillable`). The caller's tables
    may hold the bare name too, but its own types implement the qualified one.
    The home is stored on the atom apart from its bare name (Phase 8 step 4)."""
    q = _deepcopy(qual)
    local_module = getattr(symbols, "current_module", None)

    def home_declares(name: str) -> bool:
        """Does the home module — a dependency of the caller — declare an interface
        or group named `name`? (Phase 8 of 11, step 6b: by module, not by a joined
        `home::name` key.)"""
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
    return getattr(t, "name", None) in tparams or any(
        _has_type_param(p, tparams) for p in (getattr(t, "params", None) or ())
    )
