# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/archetypes.py — archetype instantiations.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.archetypes
#
# A template body is analyzed concretely only for the arguments its home module
# happens to instantiate, so a kernel collection the kernel uses only over
# primitives would have its class-argument behaviour analyzed nowhere. In its
# home build every template is therefore ALSO instantiated over archetypes:
# synthesized minimal arguments that satisfy its qualifier, one per qualifier
# alternative:
#
#   - an interface or `(A AND B)` alternative → a synthesized FINAL CLASS
#     implementing every named interface (arguments substituted), with minimal
#     bodies: `clone()` constructs itself, comparisons return FALSE, a hash 0;
#   - a named class atom → that class;
#   - a GROUP atom → one class member and one primitive member;
#   - `PRIMITIVE (EXCEPT …)` / `BLITTABLE` → one admitted primitive per family
#     (integer, float, char, octet), chosen deterministically;
#   - a concrete primitive atom → itself;
#   - several parameters → archetypes per parameter, the others held at their
#     first archetype: linear, never a cartesian product.
#
# The three construction rules:
#   (a) WHEN arms resolve against tables that already CONTAIN the archetypes —
#       the caller builds the tables after `synthesize` returns the classes;
#   (b) an interface atom's arguments bind to what they NAME (`H IS Hasher[K]`
#       binds `K`'s current value, not H's archetype);
#   (c) a parameter whose constraint names another parameter is re-synthesized
#       for each value of that parameter.
#
# Every candidate is checked against the qualifier by the one authority
# (`template_qualifier_diagnostics._type_satisfies_constraint`); one that fails
# is a construction error, recorded, never seeded.
#
# Analysis-only: archetype classes and every instance over one carry
# `is_archetype`; nothing writes them to `.headers`, `.evir`,
# `facts.instantiations` or C++. Their names (`Array~T~1`) use `~`, which no
# authored identifier can contain, so no authored name can meet them.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses
import re

from compiler.common import ast_nodes as ast
from compiler.common import primitives

# One admitted primitive per family, first match wins (deterministic).
_FAMILIES = (
    (
        "integer",
        ("int64", "int32", "uint64", "uint32", "int128", "uint128", "int16", "int8", "uint8"),
    ),
    ("float", ("float64", "float32", "decimal128")),
    ("char", ("char32", "char16", "char8")),
    ("octet", ("binary",)),
)


@dataclasses.dataclass
class Plan:
    """What `synthesize` decided for one module: the archetype classes to add and
    the (template, args) seeds to instantiate over them."""

    classes: list = dataclasses.field(default_factory=list)
    seeds: list = dataclasses.field(default_factory=list)
    errors: list = dataclasses.field(default_factory=list)


def _tparam_names(decl) -> list:
    """Does:    lists a declaration's type-parameter names.
    When:    synthesize, for each template; _contract, to bind an interface's parameters.
    Expects: decl: a class or interface declaration.
    Returns: the names in declaration order, a parameter given as a string kept as is;
             empty when it has none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return [
        p if isinstance(p, str) else getattr(p, "name", str(p))
        for p in (getattr(decl, "type_params", None) or [])
    ]


def _render(t, subst: dict) -> str:
    """Does:    spells a TypeRef as Envzn source, with type parameters substituted.
    When:    _contract, for an EXTENDS edge's arguments; _class_source, for parameter and
             return types; itself for nested parameters.
    Expects: t: a TypeRef. subst: {type-parameter name: the spelling to put in its place}.
    Returns: the spelling, e.g. `Hasher[int64]`; a bare name in `subst` becomes its value,
             and an array type gains `[]`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    name = getattr(t, "name", "")
    if name in subst and not getattr(t, "params", None):
        base = subst[name]
    else:
        base = name
        if getattr(t, "params", None):
            base += "[" + ", ".join(_render(p, subst) for p in t.params) + "]"
    return base + ("[]" if getattr(t, "is_array", False) else "")


def _default_return(t, self_name: str, iface_names: set) -> str | None:
    """Does:    picks the minimal body of a stubbed archetype method from its return type.
    When:    _class_source, for each method the archetype must implement.
    Expects: t: the method's return TypeRef, or None. self_name: the archetype's
             placeholder name. iface_names: the interfaces it implements.
    Returns: "" for no return or `void`; `RETURN (FALSE)` for boolean, `RETURN (SUCCESS)`
             for STATUS, `RETURN ("")` for String, `RETURN (CREATE <self>())` for its own
             type or an implemented interface, `RETURN (0)` for an integer primitive,
             `RETURN (0.0)` for a float.
    Mutates: nothing.
    Fails:   returns None for None, an array, or any other type: no minimal value exists.
    Errors:  never.
    """
    if t is None or getattr(t, "is_array", False):
        return None
    name = getattr(t, "name", "")
    if name in ("", "void"):
        return ""
    if name == "boolean":
        return "RETURN (FALSE)"
    if name == "STATUS":
        return "RETURN (SUCCESS)"
    if name == "String":
        return 'RETURN ("")'
    if name == self_name or name in iface_names:
        return f"RETURN (CREATE {self_name}())"
    if primitives.is_primitive(name) and name.startswith(("int", "uint")):
        return "RETURN (0)"
    if name.startswith("float"):
        return "RETURN (0.0)"
    return None


def _contract(iface, interfaces: dict, args: list, seen=None) -> list:
    """Does:    lists every method an interface obliges, through its EXTENDS chain, with
             the interface's parameters bound.
    When:    _class_source, for each interface the archetype implements; itself for each
             parent.
    Expects: iface: the interface declaration, or None. interfaces: the interface table,
             a dict by name (or one with `declared_by`, used for a qualified parent).
             args: the argument spellings for its type parameters. seen: the interface
             names already listed, or None.
    Returns: [(method declaration, {parameter name: spelling})], the interface's own
             methods first; empty for None or an interface already seen.
    Mutates: seen, gaining each interface listed.
    Fails:   a parent missing from `interfaces` contributes nothing.
    Errors:  never.

    A qualified parent is its module's interface.
    """
    seen = seen if seen is not None else set()
    if iface is None or iface.name in seen:
        return []
    seen.add(iface.name)
    subst = dict(zip(_tparam_names(iface), args))
    out = [(m, subst) for m in (iface.methods or [])]
    for ref in getattr(iface, "extends_refs", None) or []:
        # A qualified parent is its module's interface.
        parent = (
            interfaces.declared_by(ref.name, ref.namespace)
            if ref.namespace and hasattr(interfaces, "declared_by")
            else interfaces.get(ref.name)
        )
        parent_args = [_render(p, subst) for p in (ref.params or [])]
        out += _contract(parent, interfaces, parent_args, seen)
    return out


def _class_source(placeholder: str, implements: list, interfaces: dict) -> str | None:
    """Does:    writes the Envzn source of one synthesized FINAL CLASS implementing the
             given interfaces with minimal method bodies.
    When:    synthesize.synth_class.
    Expects: placeholder: the class's parseable stand-in name. implements: [(interface
             name, [argument spellings])], `__SELF__` standing for the archetype itself.
             interfaces: the interface table.
    Returns: `FINAL CLASS <placeholder> IMPLEMENTS ... { INIT() { } ... }` with one stub
             per obliged method (the first of a name wins), each parameter keeping its
             REFERENCE / MUTABLE REFERENCE mode, a MODIFY contract implemented by a
             MODIFY method (E6094), and a return type naming an implemented interface
             replaced by the archetype's own (covariant).
    Mutates: nothing.
    Fails:   returns None when a method's return type has no minimal value.
    Errors:  never.
    """
    heads, stubs, done = [], [], set()
    iface_names = {n for n, _ in implements}
    for name, args in implements:
        heads.append(name + (f"[{', '.join(args)}]" if args else ""))
        for m, subst in _contract(interfaces.get(name), interfaces, args):
            if m.name in done:
                continue
            done.add(m.name)
            params = []
            for p in m.params or []:
                mode = (
                    "MUTABLE REFERENCE "
                    if (p.is_mutable_reference or p.type.is_mutable_reference)
                    else "REFERENCE "
                    if (p.is_reference or p.type.is_reference)
                    else ""
                )
                params.append(f"{mode}{_render(p.type, subst)} {p.name}")
            ret = getattr(m, "return_type", None)
            body = _default_return(ret, placeholder, iface_names)
            if body is None:
                return None
            returns = (
                f" RETURNS {_render(ret, subst)}"
                if ret is not None and ret.name not in ("", "void")
                else ""
            )
            if returns and ret is not None and ret.name in iface_names:
                returns = f" RETURNS {placeholder}"  # covariant: an impl returns its own type
            # A MODIFY contract is implemented by a MODIFY method (E6094).
            modify = "MODIFY " if m.is_modify else ""
            stubs.append(f"    {modify}METHOD {m.name}({', '.join(params)}){returns} {{ {body} }}")
    impl = f" IMPLEMENTS {', '.join(heads)}" if heads else ""
    return "\n".join([f"FINAL CLASS {placeholder}{impl} {{", "    INIT() { }", *stubs, "}"])


def synthesize(templates: dict, program, symbols, module: str, parse_source=None) -> Plan:
    """Does:    plans the archetype instantiations for every template the module
             declares: the archetype classes and the (template, args) seeds over them.
    When:    templates/shadow._archetype_run, in a template's home build.
    Expects: templates: {name: template declaration}. program: the Program (not read).
             symbols: the symbol tables. module: the module name. parse_source: the
             driver's parser (`AnalysisCtx.parse_source`), or None.
    Returns: a Plan. `classes`: the archetype ClassDecls, parsed, named `T~param~n` and
             flagged `is_archetype`, ready to be added to a COPY of the program; the
             caller parses nothing. `seeds`: (template name, tuple of TypeRefs), the
             first archetype of every parameter, then one seed per further value of a
             parameter with the others held at their first (linear, never a cartesian
             product), dependants re-synthesized for it (construction rule c). `errors`: one
             message per construction failure.
    Mutates: nothing outside the Plan it returns.
    Fails:   a template with no qualifier or no type parameters is skipped; one with a
             parameter that has no archetype gets an error in the Plan and no seed.
    Errors:  none of its own; an error from the qualifier helpers propagates.

    A parameter is synthesized after the parameters its atoms name (construction rule c), so a
    dependant sees its dependency's current value.
    """
    from compiler.analyze.template_qualifier_diagnostics import _constraint_for

    plan = Plan()
    interfaces = dict(getattr(symbols, "interfaces", None) or {})
    counter = [0]

    def synth_class(tname: str, param: str, implements: list) -> str | None:
        """Does:    synthesizes, parses and names one archetype class.
        When:    _alternative_values, for an interface alternative, through values_for.
        Expects: tname: the template name. param: the type parameter it stands for.
                 implements: [(interface name, [argument spellings])].
        Returns: the archetype's name, `<tname>~<param>~<n>`.
        Mutates: the shared counter; plan.classes, gaining the parsed class; plan.errors.
        Fails:   returns None, with a message in plan.errors, when a method has no minimal
                 body or the source does not parse.
        Errors:  never.

        A `~` name is not source-writable, so the class is parsed under a placeholder, and
        any other archetype named in its source under an `ArchetypeRef<i>x<n>` stand-in;
        _parse_class renames all of them back after the parse.
        """
        counter[0] += 1
        placeholder = f"ArchetypePlaceholder{counter[0]}"
        src = _class_source(placeholder, implements, interfaces)
        if src is None:
            plan.errors.append(f"{tname}.{param}: no minimal body for {implements}")
            return None
        real = f"{tname}~{param}~{counter[0]}"
        # Another archetype's name (`~`) is not source-writable: spell it with a
        # placeholder for the parse and rename it back after.
        renames = {placeholder: real}
        for i, other in enumerate(sorted(set(re.findall(r"[A-Za-z_]\w*~\w+~\d+", src)))):
            stand_in = f"ArchetypeRef{i}x{counter[0]}"
            src = src.replace(other, stand_in)
            renames[stand_in] = other
        decl = _parse_class(src, module, placeholder, renames, parse_source)
        if decl is None:
            plan.errors.append(f"{tname}.{param}: synthesized source did not parse")
            return None
        plan.classes.append(decl)
        return real

    for tname, tdecl in templates.items():
        qual = getattr(tdecl, "qualifier", None)
        params = _tparam_names(tdecl)
        if qual is None or not params:
            continue
        constraints = {p: _constraint_for(qual, p) for p in params}

        def values_for(p: str, bound: dict, constraints=constraints, tname=tname) -> list:
            """Does:    lists the archetype values of one type parameter.
            When:    synthesize, for each parameter in dependency order, and to re-synthesize
                     a dependant for a new value of the parameter it names.
            Expects: p: the parameter name. bound: {parameter: current value} for the
                     parameters its atoms may name. constraints, tname: bound at definition,
                     the template's constraints and name.
            Returns: the values of every qualifier alternative, duplicates removed, first-seen
                     order; empty when the parameter has no constraint.
            Mutates: through synth_class, the counter, plan.classes and plan.errors.
            Fails:   an alternative with no archetype contributes nothing.
            Errors:  never.
            """
            tc = constraints.get(p)
            if tc is None:
                return []
            out: list = []
            for alt in tc.alternatives:
                out += _alternative_values(tname, p, alt, bound, symbols, synth_class)
            seen, uniq = set(), []
            for v in out:
                if v not in seen:
                    seen.add(v)
                    uniq.append(v)
            return uniq

        # (c): a parameter is synthesized after the parameters its atoms name.
        order = sorted(params, key=lambda p: _depends_on(constraints.get(p), params, p))
        base: dict = {}
        per_param: dict = {}
        for p in order:
            vals = values_for(p, base)
            per_param[p] = vals
            if not vals:
                break
            base[p] = vals[0]
        if len(base) != len(params):
            plan.errors.append(f"{tname}: no archetype for {[p for p in params if p not in base]}")
            continue
        combos = [dict(base)]
        for p in order:
            for v in per_param[p][1:]:
                combo = dict(base)
                combo[p] = v
                for q in order:  # (c): re-synthesize dependants
                    if q != p and p in _names_in(constraints.get(q)):
                        dep_vals = values_for(q, combo)
                        if dep_vals:
                            combo[q] = dep_vals[0]
                combos.append(combo)
        for combo in combos:
            plan.seeds.append((tname, tuple(ast.TypeRef(name=combo[p]) for p in params)))
    return plan


def _names_in(tc) -> set:
    """Does:    collects the names a type constraint's atoms pass as type arguments.
    When:    _depends_on; synthesize, finding the dependants of a parameter.
    Expects: tc: a TypeConstraint, or None.
    Returns: the argument names across every alternative's atoms; empty for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: set = set()
    for alt in getattr(tc, "alternatives", None) or []:
        for atom in alt.atoms:
            for a in getattr(atom, "type_args", None) or []:
                out.add(getattr(a, "name", a))
    return out


def _depends_on(tc, params: list, me: str) -> int:
    """Does:    counts how many other type parameters a parameter's constraint names.
    When:    synthesize, as the sort key that orders parameters after their dependencies.
    Expects: tc: the parameter's TypeConstraint, or None. params: every parameter name.
             me: the parameter itself.
    Returns: the count, 0 for an independent parameter.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return len((_names_in(tc) & set(params)) - {me})


def _alternative_values(tname, param, alt, bound: dict, symbols, synth_class) -> list:
    """Does:    finds the archetype values for one qualifier alternative (its atoms ANDed).
    When:    synthesize.values_for.
    Expects: tname, param: the template and the parameter. alt: the alternative.
             bound: {parameter: current value}. symbols: the symbol tables.
             synth_class: the callback that makes an archetype class.
    Returns: for primitive and GROUP atoms only, the first name of each primitive family
             (integer, float, char, octet) and the group's first class member that
             satisfies every atom; for a single class atom, that class; for interface
             and CLASS atoms (and atoms of no known kind, which fall to the same arm),
             one synthesized class implementing them, its arguments
             binding to what they NAME (construction rule b: the parameter itself becomes the
             archetype, another parameter its bound value).
    Mutates: through synth_class, the synthesize Plan.
    Fails:   returns [] for a mix the arms do not cover (a class beside an interface) or
             when synth_class fails.
    Errors:  none of its own; an error from _type_satisfies_atom propagates.
    """
    from compiler.analyze.template_qualifier_diagnostics import _type_satisfies_atom

    atoms = list(alt.atoms)
    kinds = set()
    for a in atoms:
        if a.name in ("PRIMITIVE", "BLITTABLE") or primitives.is_primitive(a.name):
            kinds.add("prim")
        elif a.name in (getattr(symbols, "groups", None) or {}):
            kinds.add("group")
        elif a.name in (getattr(symbols, "interfaces", None) or {}) or a.name == "CLASS":
            kinds.add("iface")
        elif a.name in (getattr(symbols, "classes", None) or {}):
            kinds.add("class")
    if kinds and kinds <= {"prim", "group"}:
        # One admitted primitive per family, and a group's first class member —
        # each kept only if it satisfies every atom of the alternative.
        from compiler.analyze.group_diagnostics import group_members

        candidates = [names_ for _family, names_ in _FAMILIES]
        classes_ = []
        for a in atoms:
            if a.name in (getattr(symbols, "groups", None) or {}):
                classes_ += sorted(
                    m
                    for m in group_members(symbols, a.name)
                    if m in (getattr(symbols, "classes", None) or {})
                )
        out = []
        for family in candidates + [tuple(classes_[:1])]:
            for n in family:
                if all(_type_satisfies_atom(ast.TypeRef(name=n), a, symbols) for a in atoms):
                    out.append(n)
                    break
        return out
    if kinds == {"class"} and len(atoms) == 1:
        return [atoms[0].name]
    if kinds <= {"iface"}:
        implements = []
        for a in atoms:
            if a.name == "CLASS":
                continue
            # (b): an atom's arguments bind to what they NAME — the parameter
            # itself becomes the archetype (filled in by the placeholder), any
            # other parameter its current value.
            args = []
            for arg in getattr(a, "type_args", None) or []:
                n = getattr(arg, "name", arg)
                args.append("__SELF__" if n == param else bound.get(n, n))
            implements.append((a.name, args))
        val = synth_class(tname, param, implements)
        return [val] if val else []
    return []


def _parse_class(src: str, module: str, placeholder: str, renames: dict, parse_source):
    """Does:    parses one synthesized class and gives it its unwritable name.
    When:    synthesize.synth_class.
    Expects: src: the class source. module: the module name. placeholder: the name
             `__SELF__` is spelled as. renames: {stand-in: real archetype name}.
             parse_source: the driver's parser, `parse_source(text, file) -> Program`, or
             None.
    Returns: the ClassDecl, renamed and flagged `is_archetype`.
    Mutates: the parsed declaration (a new object).
    Fails:   returns None when parse_source is None, the parse raises, or the source
             yields no class: a construction error the caller records.
    Errors:  never; a parse exception is swallowed.

    The driver hands the analyzer the parser rather than the analyzer reaching for it:
    `analyze/` may not import `parse/` (run_stage_layering.sh).
    """
    if parse_source is None:
        return None
    text = f"MODULE {module}\n" + src.replace("__SELF__", placeholder)
    try:
        prog = parse_source(text, "<archetype>")
    except Exception:  # noqa: BLE001 — a construction error, recorded by the caller
        return None
    if prog is None or not prog.classes:
        return None
    decl = prog.classes[0]
    _rename(decl, renames)
    decl.is_archetype = True
    return decl


def _rename(node, renames: dict, seen=None) -> None:
    """Does:    renames stand-in names throughout a parsed declaration.
    When:    _parse_class; itself, walking the tree.
    Expects: node: any AST node, list or tuple. renames: {old name: new name}.
             seen: the ids already walked, or None.
    Returns: nothing.
    Mutates: the name of each TypeRef and ClassDecl, and the class_name of each
             CreateExpr, found in `renames`; seen.
    Fails:   never.
    Errors:  never.

    It walks reflectively over dataclass fields, so a new node shape is covered.
    """
    seen = seen if seen is not None else set()
    if node is None or isinstance(node, (str, bytes, int, float, bool)) or id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, (list, tuple)):
        for x in node:
            _rename(x, renames, seen)
        return
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return
    if isinstance(node, (ast.TypeRef, ast.ClassDecl)) and node.name in renames:
        node.name = renames[node.name]
    # A CREATE target's qualifier is stored apart, so the bare
    # name is renamed whether or not a `mod::` is written — the placeholder is
    # compiler-invented, so a qualified spelling names the same class (the way
    # `_rename_text` renames the bare token inside an `IMPLEMENTS mod::X`).
    if isinstance(node, ast.CreateExpr) and node.class_name in renames:
        node.class_name = renames[node.class_name]
    for f in dataclasses.fields(node):
        _rename(getattr(node, f.name, None), renames, seen)
