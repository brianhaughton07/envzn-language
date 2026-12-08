# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/retarget.py — RETARGET.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.retarget
#
# The generic and its instances coexist: `Main` spells `Box[int32]` as
# `TypeRef(name="Box", params=[int32])`, which names the GENERIC. RETARGET points
# every ground use at the instance, by four rules, each forced by a measurement:
#
#   1. One key. A ground TypeRef naming a template, and a CreateExpr
#      (`class_name` + `type_args`), map to the instance through the instance key the
#      collector and the fixpoint use. The node takes the instance name, its
#      arguments clear, and it records the ORIGIN (template, arguments as written).
#   2. Outer first. A use is keyed on its original arguments before inner ones
#      are renamed — children-first missed the kernel's
#      `CREATE ChainedHashDictionary[String, DataValue, DefaultHasher[String]]`.
#   3. Every signature the module can see: its own declarations and the
#      instances' (a retargeted use meeting an unretargeted signature is two
#      spellings of one type — M6).
#   4. Receipt. After RETARGET no ground use of an instantiated template remains.
#      A template's own `T` references are left alone.
#
# It rewrites IN PLACE, so it must only ever be given the augmented COPY
# (`shadow.augment_program_copy`), never the real program — X1 found the
# `.headers` writer exporting instance names when it was not.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import copy
import dataclasses

from compiler.common import ast_nodes as ast

from .key import ast_key


def _where(node) -> str:
    """Does:    spells a node's location as `<file basename>:<line>` for a miss or receipt entry.
    When:    _Retargeter.typeref, create and when_type, and ground_template_uses' probe.
    Expects: node: an AST node.
    Returns: the location; `:0` parts for a node with no file or line.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    f = (getattr(node, "source_file", "") or "").rsplit("/", 1)[-1]
    return f"{f}:{getattr(node, 'line', 0)}"


def _tparams(decl) -> set:
    """Does:    collects a declaration's type-parameter names.
    When:    _Retargeter.walk, on entering a generic class or interface.
    Expects: decl: a declaration.
    Returns: the names (a parameter object contributes its `name`); empty for a non-generic one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return {
        p if isinstance(p, str) else getattr(p, "name", str(p))
        for p in (getattr(decl, "type_params", ()) or ())
    }


def _mentions(t, tparams: set) -> bool:
    """Does:    tests whether a TypeRef mentions a type parameter, i.e. is NOT ground.
    When:    the retargeter's typeref, create, when_type and _admit_arguments; the detect and
             receipt probes.
    Expects: t: a TypeRef, or None. tparams: the type parameters in scope; a use mentioning one is
             not ground.
    Returns: True when its name, an argument, a lambda parameter type or its lambda return type
             names one of `tparams`; False for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None:
        return False
    if getattr(t, "name", None) in tparams:
        return True
    return (
        any(_mentions(p, tparams) for p in (getattr(t, "params", None) or ()))
        or any(_mentions(p, tparams) for p in (getattr(t, "lambda_param_types", None) or ()))
        or _mentions(getattr(t, "lambda_return_type", None), tparams)
    )


# `_counts`: a miss, and a receipt entry, is a ground use in code that is not
# itself generic. A generic template's body emits no C++ and is not a
# COLLECT root ("root authored, prune later"), so a ground use
# there that nothing instantiated is not owed an instance; once the template is
# instantiated, the use is in the instance's copy and is collected there.
class _Retargeter:
    def __init__(self, items, templates: dict, declared_in: dict):
        """Does:    indexes the instances by the instance key (template, arguments as written) and
                 records the template uses an instance was made over as admitted.
        When:    retarget, retarget_expr_types and retarget_dependency; the detect and receipt
                 probes, with no items.
        Expects: items: the substituted instance items (`template`, `name`, `decl.template_args`).
                 templates: the template declarations by name. declared_in: each type name's module.
        Returns: nothing.
        Mutates: self: `templates`, `declared_in`, `index` (key -> instance name), `stats`
                 ({typerefs, creates, misses}) and `admitted`.
        Fails:   never.
        Errors:  none of its own; ast_key's propagate.

        `admitted` holds the nids of the template uses written as ARGUMENTS of a retargeted
        use, each of which has an instance of its own: the qualifier admitted it
        (`substitute._qualifier_admits` instantiates nothing it refuses), though the use is kept
        as written in `origin` and never retargeted. `generic_proofs` reads it for
        TYPE_ARGS_SATISFY_QUALIFIER.
        """
        self.templates = templates
        self.declared_in = declared_in
        self.index: dict = {}
        for item in items:
            args = tuple(getattr(item.decl, "template_args", ()) or ())
            self.index[self._key(item.template, args)] = item.name
        self.stats: dict = {"typerefs": 0, "creates": 0, "misses": []}
        # The nids of the template uses written as ARGUMENTS of a retargeted use, each
        # of which has an instance of its own: the qualifier admitted it
        # (`substitute._qualifier_admits` instantiates nothing it refuses), though the
        # use is kept as written in `origin` and never retargeted. Read by
        # `generic_proofs` for TYPE_ARGS_SATISFY_QUALIFIER.
        self.admitted: set = set()
        # An instance's own record of what it was made over holds the same admitted
        # uses: `Set[int32, DefaultHasher[int32]]` names `DefaultHasher[int32]`.
        for item in items:
            self._admit_arguments(getattr(item.decl, "template_args", ()) or (), set())

    def _admit_arguments(self, args, tparams: set) -> None:
        """Does:    records as admitted every ground template use, at any depth, among a use's
                 arguments that has an instance of its own.
        When:    __init__, for each instance's `template_args`; typeref and create, on a retargeted
                 use.
        Expects: args: argument TypeRefs. tparams: the type parameters in scope; a use mentioning
                 one is not ground.
        Returns: nothing.
        Mutates: self.admitted: the nid of each such use.
        Fails:   skips an argument with no arguments of its own, and one with no nid.
        Errors:  never.
        """
        for a in args:
            nested = list(getattr(a, "params", None) or ())
            if not nested:
                continue
            if (
                self._names_template(a.name, a.namespace)
                and not _mentions(a, tparams)
                and self.index.get(self._key(a.name, nested)) is not None
            ):
                nid = getattr(a, "nid", None)
                if nid is not None:
                    self.admitted.add(nid)
            self._admit_arguments(nested, tparams)

    def _key(self, name: str, args) -> tuple:
        """Does:    builds the instance key for a template and its arguments, the key the
                 collector and the fixpoint use.
        When:    __init__, the use rewriters, and the detect probe.
        Expects: name: the template's name. args: its argument TypeRefs.
        Returns: (name, the arguments' ast_key tuple).
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; ast_key's propagate.
        """
        return (name, tuple(ast_key(a, self.declared_in) for a in args))

    def _names_template(self, name: str, namespace) -> bool:
        """Does:    tests whether a name names one of the templates, where a qualified name must
                 qualify the template's own module.
        When:    typeref, create, when_type and _admit_arguments; the detect probe.
        Expects: name: the bare name. namespace: the written qualifier, or None.
        Returns: True when the template is known and the qualifier is absent or its module.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if name not in self.templates:
            return False
        # A qualified name must qualify the template's own module.
        return not namespace or namespace == self.declared_in.get(name, namespace)

    def typeref(self, t, tparams: set) -> None:
        """Does:    re-points a ground TypeRef naming an instantiated template at its instance,
                 keyed on its ORIGINAL arguments (rule 2, outer first), recording the ORIGIN;
                 otherwise recurses into its arguments and lambda types.
        When:    walk, for every TypeRef; create, for a CREATE's arguments; retarget_expr_types, on
                 a copy; itself.
        Expects: t: a TypeRef. tparams: the type parameters in scope; a use mentioning one is not
                 ground.
        Returns: nothing.
        Mutates: t: on a hit, `origin` = (template, arguments as written, namespace as written; the
                 third lets a writer restore the authored form), the instance name, no
                 params, no namespace. self: stats and admitted.
        Fails:   a ground use with no instance is recorded in stats['misses'] when no type parameter
                 is in scope; one inside generic code is not (a generic body emits no C++
                 and is collected once instantiated).
        Errors:  never.
        """
        params = list(getattr(t, "params", None) or ())
        if params and self._names_template(t.name, t.namespace) and not _mentions(t, tparams):
            inst = self.index.get(self._key(t.name, params))  # rule 2: original args
            if inst is not None:
                self._admit_arguments(params, tparams)
                # (template, arguments as written, namespace as written): the
                # third element lets a writer restore the authored form.
                t.origin = (t.name, params, t.namespace)
                t.name, t.params, t.namespace = inst, [], None
                self.stats["typerefs"] += 1
                return
            if not tparams:  # see `_counts`
                self.stats["misses"].append(f"TypeRef {t.name}[{len(params)}] {_where(t)}")
        for p in params:
            self.typeref(p, tparams)
        for p in getattr(t, "lambda_param_types", None) or ():
            self.typeref(p, tparams)
        if getattr(t, "lambda_return_type", None) is not None:
            self.typeref(t.lambda_return_type, tparams)

    def create(self, c, tparams: set) -> None:
        """Does:    re-points a ground `CREATE Template[args]` at its instance, recording the
                 ORIGIN; otherwise retargets its arguments.
        When:    walk, for every CreateExpr.
        Expects: c: a CreateExpr, whose qualifier rides `class_namespace` (`CREATE
                 ENVZN::Array[int32]()`; the template is the bare tail). tparams: the type
                 parameters in scope; a use mentioning one is not ground.
        Returns: nothing.
        Mutates: c: on a hit, `origin` = (qualified class name, arguments), the instance name, no
                 namespace, no type arguments. self: stats and admitted.
        Fails:   a ground CREATE with no instance outside generic code is recorded in
                 stats['misses'].
        Errors:  never.
        """
        args = list(c.type_args or ())
        # `CREATE ENVZN::Array[int32]()` carries its qualifier in the string, as
        # collect reads it; the template is the bare tail (a1_I_N_d_ii_namespace).
        ns, bare = c.class_namespace, (c.class_name or "")
        if (
            args
            and self._names_template(bare, ns or None)
            and not any(_mentions(a, tparams) for a in args)
        ):
            inst = self.index.get(self._key(bare, args))
            if inst is not None:
                self._admit_arguments(args, tparams)
                c.origin = (c.qualified_class_name, args)
                c.class_name, c.class_namespace, c.type_args = inst, None, []
                self.stats["creates"] += 1
                return
            if not tparams:  # see `_counts`
                self.stats["misses"].append(
                    f"CREATE {c.qualified_class_name}[{len(args)}] {_where(c)}"
                )
        for a in args:
            self.typeref(a, tparams)

    def when_type(self, w, tparams: set) -> None:
        """Does:    re-points `WHEN c IS LinkedList[String]` at its instance: it names its type as a
                 string plus an argument list, like a CREATE, a runtime type test against the
                 generic that the flag-on kernel never emits (monoLinkageSmoke).
        When:    walk, for every WhenImplementsStmt.
        Expects: w: a WhenImplementsStmt. tparams: the type parameters in scope; a use mentioning
                 one is not ground.
        Returns: nothing.
        Mutates: w: on a hit, the instance name with no qualifier (an instance name is complete on
                 its own) and no type arguments. self: stats.
        Fails:   a ground test with no instance outside generic code is recorded in stats['misses'].
        Errors:  never.
        """
        args = list(getattr(w, "interface_type_args", None) or ())
        namespace, bare = w.interface_name_namespace, (w.interface_name or "")
        if (
            args
            and self._names_template(bare, namespace)
            and not any(_mentions(a, tparams) for a in args)
        ):
            inst = self.index.get(self._key(bare, args))
            if inst is not None:
                # An instance name is complete on its own: it carries no qualifier.
                w.interface_name, w.interface_name_namespace = inst, None
                w.interface_type_args = []
                self.stats["typerefs"] += 1
                return
            if not tparams:
                self.stats["misses"].append(f"WHEN IS {bare}[{len(args)}] {_where(w)}")

    def walk(self, node, tparams: set, seen: set) -> None:
        """Does:    walks a subtree and rewrites every TypeRef, CREATE and type-WHEN in it, adding a
                 generic declaration's type parameters to the scope as it enters one.
        When:    retarget and retarget_dependency, per declaration; the detect and receipt probes.
        Expects: node: any AST value. tparams: the type parameters in scope; a use mentioning one is
                 not ground. seen: ids already walked, shared across declarations so an aliased node
                 is walked once.
        Returns: nothing.
        Mutates: the nodes rewritten, as above; seen.
        Fails:   never.
        Errors:  never.

        The `origin` field and an instance's `template_args` are skipped: they are the arguments
        AS WRITTEN, the key the index was built from, and are never renamed.
        """
        stack = [(node, tparams)]
        while stack:
            n, tp = stack.pop()
            if n is None or isinstance(n, (str, bytes, int, float, bool)) or id(n) in seen:
                continue
            seen.add(id(n))
            if isinstance(n, (list, tuple)):
                stack.extend((x, tp) for x in n)
                continue
            if isinstance(n, ast.TypeRef):
                self.typeref(n, tp)
                continue
            if not dataclasses.is_dataclass(n) or isinstance(n, type):
                continue
            if isinstance(n, ast.CreateExpr):
                self.create(n, tp)
            if isinstance(n, ast.WhenImplementsStmt):
                self.when_type(n, tp)
            if isinstance(n, (ast.ClassDecl, ast.InterfaceDecl)) and getattr(
                n, "type_params", None
            ):
                tp = tp | _tparams(n)
            for f in dataclasses.fields(n):
                # The origin and an instance's `template_args` are the arguments AS
                # WRITTEN — the key the index was built from. Never renamed.
                if f.name in ("origin", "template_args"):
                    continue
                stack.append((getattr(n, f.name, None), tp))


def _declarations(program) -> list:
    """Does:    lists every declaration of a program a RETARGET walks: classes, interfaces, structs,
             unions, foreigns and aliases.
    When:    retarget and ground_template_uses.
    Expects: program: a Program.
    Returns: the declarations; empty for none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: list = []
    for attr in ("classes", "interfaces", "structs", "unions", "foreigns", "aliases"):
        out += list(getattr(program, attr, None) or ())
    return out


def retarget(program, items, templates: dict) -> dict:
    """Does:    points every ground use of an instantiated template, in every declaration of the
             program (authored and instances alike, rule 3), at its instance.
    When:    templates/flip.instantiate, after AUGMENT; templates/shadow._archetype_run (the
             stand-in check); tests/test_templates_retarget.py and tests/test_cxx_instances.py.
    Expects: program: the augmented COPY, never the real program (X1 found the `.headers` writer
             exporting instance names when it was). items: the substituted instance items.
             templates: the template declarations by name.
    Returns: the stats {typerefs, creates, misses}; a miss is a ground use with no instance (a
             dependency's template, which the cross-module pass expands, or one the qualifier
             refused).
    Mutates: program, in place: the uses rewritten, and `template_arguments_admitted` grown by the
             admitted argument nids.
    Fails:   never.
    Errors:  never.
    """
    declared_in = (
        program.symbols.declared_in if getattr(program, "symbols", None) is not None else {}
    )
    r = _Retargeter(items, templates, declared_in)
    seen: set = set()
    for decl in _declarations(program):
        r.walk(decl, set(), seen)
    admitted = getattr(program, "template_arguments_admitted", None)
    program.template_arguments_admitted = (admitted or set()) | r.admitted
    return r.stats


def retarget_expr_types(program, items, templates) -> int:
    """Does:    re-points every expression type naming an instantiated template with ground
             arguments at its instance: rule 3 for the signatures a module SEES but does not own.
    When:    the analyzer pipeline's expression-typing pass (pipeline_definition), in an
             instantiation round only.
    Expects: program: the program being analyzed, with expr_types and symbols. items: the instance
             items. templates: the template declarations by name, or None.
    Returns: the number of expression types replaced; 0 with no items or no expression types.
    Mutates: program.expr_types: each such entry replaced by a retargeted COPY (an expression's type
             can be a dependency declaration's own TypeRef node).
    Fails:   leaves an entry whose template has no instance as it was.
    Errors:  never.

    Run 2 types `iv->iterator()` from the kernel's published `RETURNS ValueIterator OF
    binary` (D-b restores authored types), so the expression's type named the generic, and
    C++ spelled `ValueIterator<binary>`, a template the flag-on kernel never emits
    (bufferSmoke).
    """
    types = program.expr_types
    if not items or not types:
        return 0
    templates = templates or {}
    declared_in = (
        program.symbols.declared_in if getattr(program, "symbols", None) is not None else {}
    )
    r = _Retargeter(items, templates, declared_in)
    changed = 0
    for key, t in list(types.items()):
        if not isinstance(t, ast.TypeRef) or not _names_ground_template(t, templates):
            continue
        fresh = copy.deepcopy(t)
        before = r.stats["typerefs"]
        r.typeref(fresh, set())
        if r.stats["typerefs"] != before:
            types[key] = fresh
            changed += 1
    return changed


def _names_ground_template(t, templates: dict) -> bool:
    """Does:    tests whether a TypeRef, or any argument of it, names a template with arguments.
    When:    retarget_expr_types, before copying an expression type; itself.
    Expects: t: a TypeRef. templates: the template declarations by name.
    Returns: True when it does; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(t, "params", None) and t.name in templates:
        return True
    return any(_names_ground_template(p, templates) for p in (getattr(t, "params", None) or ()))


def retarget_dependency(dep_program, items, templates: dict, declared_in: dict):
    """Does:    re-points a dependency's NON-GENERIC class and interface declarations that name one
             of this module's instances: rule 3 for the signatures this module SEES.
    When:    templates/flip.lowering_dependencies, for each dependency;
             tests/test_templates_retarget.py.
    Expects: dep_program: a dependency's Program, shared with every other reader. items: this
             module's instance items. templates: the template declarations by name. declared_in:
             each type name's module.
    Returns: a copy of `dep_program` with each such declaration replaced by a retargeted deep copy
             (copy-on-write per declaration, so the cost follows the uses), or `dep_program` itself
             when none names an instance.
    Mutates: nothing; the original is never touched.
    Fails:   never.
    Errors:  never.

    `DataValue`'s `INIT(Dictionary[String, DataValue, DefaultHasher[String]] entries)`
    reaches build_ir from the kernel's `.headers` naming the generic, while the consumer's
    argument is its instance, so INIT overload resolution matched nothing and the argument
    lost its move (dataValueSerdeSmoke, flag-on).
    """
    probe = _Retargeter(items, templates, declared_in)

    class _Detect(_Retargeter):
        def __init__(self):
            """Does:    builds a detector that shares the real retargeter's instance index and has
                     found nothing yet.
            When:    retarget_dependency, once per non-generic declaration.
            Expects: nothing.
            Returns: nothing.
            Mutates: self: the shared `index` and `found` = False.
            Fails:   never.
            Errors:  never.
            """
            super().__init__((), templates, declared_in)
            self.index = probe.index
            self.found = False

        def typeref(self, t, tparams):
            """Does:    notes a ground TypeRef that names one of this module's instances, without
                     rewriting it; otherwise recurses as the retargeter does.
            When:    _Retargeter.walk, while detecting.
            Expects: t: a TypeRef. tparams: the type parameters in scope; a use mentioning one is
                     not ground.
            Returns: nothing.
            Mutates: self.found, set True on a hit.
            Fails:   never.
            Errors:  never.
            """
            params = list(getattr(t, "params", None) or ())
            if (
                params
                and self._names_template(t.name, t.namespace)
                and not _mentions(t, tparams)
                and self._key(t.name, params) in self.index
            ):
                self.found = True
                return
            super().typeref(t, tparams)

        def create(self, c, tparams):
            """Does:    ignores a CREATE: only signatures are seen, never a body.
            When:    _Retargeter.walk, while detecting.
            Expects: c: a CreateExpr. tparams: the type parameters in scope; a use mentioning one is
                     not ground.
            Returns: nothing.
            Mutates: nothing.
            Fails:   does nothing, always.
            Errors:  never.
            """
            return  # signatures only; a body is not seen

    changed = False
    out: dict = {}
    for attr in ("classes", "interfaces"):
        decls = list(getattr(dep_program, attr, None) or ())
        new = []
        for d in decls:
            if getattr(d, "type_params", None):
                new.append(d)
                continue
            det = _Detect()
            det.walk(d, set(), set())
            if not det.found:
                new.append(d)
                continue
            fresh = copy.deepcopy(d)
            probe.walk(fresh, set(), set())
            new.append(fresh)
            changed = True
        out[attr] = new
    return dataclasses.replace(dep_program, **out) if changed else dep_program


def ground_template_uses(program, templates: dict) -> list:
    """Does:    lists the receipt (rule 4): every TypeRef or CREATE outside generic code still
             naming a template with arguments.
    When:    tests/test_templates_retarget.py; no caller in the compiler.
    Expects: program: a Program, normally the retargeted copy. templates: the template declarations
             by name.
    Returns: `TypeRef <name> <where>` / `CREATE <name> <where>` entries; empty after a complete
             RETARGET.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    found: list = []

    class _Probe(_Retargeter):
        def __init__(self):
            """Does:    builds a receipt probe with an empty index, so it rewrites nothing.
            When:    ground_template_uses.
            Expects: nothing.
            Returns: nothing.
            Mutates: self: the retargeter's state, empty.
            Fails:   never.
            Errors:  never.
            """
            super().__init__((), templates, {})

        def typeref(self, t, tparams):
            """Does:    records a TypeRef naming a template with arguments outside generic code,
                     then recurses into its arguments.
            When:    _Retargeter.walk, while probing; the retargeter's own recursion.
            Expects: t: a TypeRef. tparams: the type parameters in scope; a use mentioning one is
                     not ground.
            Returns: nothing.
            Mutates: the enclosing `found` list.
            Fails:   never.
            Errors:  never.
            """
            if (
                getattr(t, "params", None)
                and t.name in templates
                and not tparams
                and not _mentions(t, tparams)
            ):
                found.append(f"TypeRef {t.name} {_where(t)}")
            super().typeref(t, tparams)

        def create(self, c, tparams):
            """Does:    records a CREATE naming a template with ground arguments outside generic
                     code, then probes inside its arguments.
            When:    _Retargeter.walk, while probing.
            Expects: c: a CreateExpr. tparams: the type parameters in scope; a use mentioning one is
                     not ground.
            Returns: nothing.
            Mutates: the enclosing `found` list.
            Fails:   never.
            Errors:  never.

            Each argument goes through the base typeref, so the argument itself is not recorded
            here, only what it nests; the walk's own visit of the CREATE's fields still probes it.
            """
            if (
                c.type_args
                and (c.class_name or "") in templates
                and not tparams
                and not any(_mentions(a, tparams) for a in c.type_args)
            ):
                found.append(f"CREATE {c.qualified_class_name} {_where(c)}")
            for a in c.type_args or ():
                super().typeref(a, tparams)

    probe = _Probe()
    seen: set = set()
    for decl in _declarations(program):
        probe.walk(decl, set(), seen)
    return found
