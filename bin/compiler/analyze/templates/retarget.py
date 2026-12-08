# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/retarget.py — RETARGET (#76 §6.0.5).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.retarget
#
# The generic and its instances coexist (§6.0.5): `Main` spells `Box[int32]` as
# `TypeRef(name="Box", params=[int32])`, which names the GENERIC. RETARGET points
# every ground use at the instance, by four rules, each forced by a measurement:
#
#   1. One key. A ground TypeRef naming a template, and a CreateExpr
#      (`class_name` + `type_args`), map to the instance through the §6.1 key the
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
    f = (getattr(node, "source_file", "") or "").rsplit("/", 1)[-1]
    return f"{f}:{getattr(node, 'line', 0)}"


def _tparams(decl) -> set:
    return {
        p if isinstance(p, str) else getattr(p, "name", str(p))
        for p in (getattr(decl, "type_params", ()) or ())
    }


def _mentions(t, tparams: set) -> bool:
    """Does this TypeRef mention a type parameter — is it NOT ground?"""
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
# itself generic. A generic template's body emits no C++ (§10.3) and is not a
# COLLECT root (§6.2 amendment, "root authored, prune later"), so a ground use
# there that nothing instantiated is not owed an instance; once the template is
# instantiated, the use is in the instance's copy and is collected there.
class _Retargeter:
    def __init__(self, items, templates: dict, declared_in: dict):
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
        # `generic_proofs` for TYPE_ARGS_SATISFY_QUALIFIER (Phase 9 of 11, step 4).
        self.admitted: set = set()
        # An instance's own record of what it was made over holds the same admitted
        # uses: `Set[int32, DefaultHasher[int32]]` names `DefaultHasher[int32]`.
        for item in items:
            self._admit_arguments(getattr(item.decl, "template_args", ()) or (), set())

    def _admit_arguments(self, args, tparams: set) -> None:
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
        return (name, tuple(ast_key(a, self.declared_in) for a in args))

    def _names_template(self, name: str, namespace) -> bool:
        if name not in self.templates:
            return False
        # A qualified name must qualify the template's own module.
        return not namespace or namespace == self.declared_in.get(name, namespace)

    def typeref(self, t, tparams: set) -> None:
        params = list(getattr(t, "params", None) or ())
        if params and self._names_template(t.name, t.namespace) and not _mentions(t, tparams):
            inst = self.index.get(self._key(t.name, params))  # rule 2: original args
            if inst is not None:
                self._admit_arguments(params, tparams)
                # (template, arguments as written, namespace as written): the
                # third element lets a writer restore the authored form (§7, D-b).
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
        """`WHEN c IS LinkedList[String]` names its type as a STRING plus an
        argument list, like a CREATE: a runtime type test against the generic
        spelled `LinkedList` in C++, which the flag-on kernel never emits
        (monoLinkageSmoke). Re-pointed at the instance like any other use."""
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


# DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a) — the edge STRING mirrors are no longer
# read outside the parser: every reader takes the retargeted edge REF (its instance
# name, `origin` set) through compiler/common/supertype_edges.py, so keeping the
# strings in step is dead work. Remove after a clean full-suite run.
# def _rerender_edges(decl) -> None:
#     """The edge string mirrors follow a retargeted edge ref: its instance name,
#     no arguments (the refs are the source of truth, #220)."""
#     if isinstance(decl, ast.ClassDecl):
#         refs = list(decl.implements_refs or ())
#         if refs and len(refs) == len(decl.implements or ()):
#             args = list(decl.implements_args or [[] for _ in refs])
#             for i, r in enumerate(refs):
#                 if r.origin is not None:
#                     decl.implements[i] = r.name
#                     if i < len(args):
#                         args[i] = []
#             decl.implements_args = args
#         ext = decl.extends_ref
#         if isinstance(ext, ast.TypeRef) and ext.origin is not None:
#             decl.extends, decl.extends_args = ext.name, []
#     elif isinstance(decl, ast.InterfaceDecl):
#         refs = list(decl.extends_refs or ())
#         if refs and len(refs) == len(decl.extends or ()):
#             args = list(decl.extends_args or [[] for _ in refs])
#             for i, r in enumerate(refs):
#                 if r.origin is not None:
#                     decl.extends[i] = r.name
#                     if i < len(args):
#                         args[i] = []
#             decl.extends_args = args


def _declarations(program) -> list:
    out: list = []
    for attr in ("classes", "interfaces", "structs", "unions", "foreigns", "aliases"):
        out += list(getattr(program, attr, None) or ())
    return out


def retarget(program, items, templates: dict) -> dict:
    """Point every ground use of an instantiated template, in every declaration
    of `program` (authored and instances alike, rule 3), at its instance. Mutates
    `program` — the augmented COPY only. Returns `{typerefs, creates, misses}`;
    a miss is a ground use with no instance (a dependency's template — §7's —
    or one the qualifier refused)."""
    declared_in = (
        program.symbols.declared_in if getattr(program, "symbols", None) is not None else {}
    )
    r = _Retargeter(items, templates, declared_in)
    seen: set = set()
    for decl in _declarations(program):
        r.walk(decl, set(), seen)
    admitted = getattr(program, "template_arguments_admitted", None)
    program.template_arguments_admitted = (admitted or set()) | r.admitted
    # DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a) — see `_rerender_edges`.
    # for decl in list(program.classes) + list(program.interfaces or ()):
    #     _rerender_edges(decl)
    return r.stats


def retarget_expr_types(program, items, templates) -> int:
    """Rule 3 for the signatures a module SEES but does not own: run 2 types
    `iv->iterator()` from the kernel's published `RETURNS ValueIterator OF binary`
    (D-b restores authored types), so the expression's type names the generic,
    and C++ spelled `ValueIterator<binary>` — a template the flag-on kernel never
    emits (bufferSmoke). Every expression type naming an instantiated template
    with ground arguments is re-pointed at its instance. COPIES: an expression's
    type can be a dependency declaration's own TypeRef node. Returns the count."""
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
    """Does `t` (or any argument of it) name a template with arguments?"""
    if getattr(t, "params", None) and t.name in templates:
        return True
    return any(_names_ground_template(p, templates) for p in (getattr(t, "params", None) or ()))


def retarget_dependency(dep_program, items, templates: dict, declared_in: dict):
    """Rule 3 for a dependency's declarations: the signatures this module SEES.
    `DataValue`'s `INIT(Dictionary[String, DataValue, DefaultHasher[String]] entries)`
    reaches build_ir from the kernel's `.headers` naming the generic, while the
    consumer's argument is its instance, so INIT overload resolution matched
    nothing and the argument lost its move (dataValueSerdeSmoke, flag-on).

    Returns a copy of `dep_program` whose NON-GENERIC declarations naming one of
    this module's instances are re-pointed at it — copy-on-write per declaration,
    so the cost follows the uses — or `dep_program` itself when none does. The
    original is never touched: it is shared with every other reader."""
    probe = _Retargeter(items, templates, declared_in)

    class _Detect(_Retargeter):
        def __init__(self):
            super().__init__((), templates, declared_in)
            self.index = probe.index
            self.found = False

        def typeref(self, t, tparams):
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
            # DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a) — see `_rerender_edges`.
            # _rerender_edges(fresh)
            new.append(fresh)
            changed = True
        out[attr] = new
    return dataclasses.replace(dep_program, **out) if changed else dep_program


def ground_template_uses(program, templates: dict) -> list:
    """The receipt (rule 4): every TypeRef/CREATE still naming a template in
    `templates` with ground arguments. Empty after a complete RETARGET."""
    found: list = []

    class _Probe(_Retargeter):
        def __init__(self):
            super().__init__((), templates, {})

        def typeref(self, t, tparams):
            if (
                getattr(t, "params", None)
                and t.name in templates
                and not tparams
                and not _mentions(t, tparams)
            ):
                found.append(f"TypeRef {t.name} {_where(t)}")
            super().typeref(t, tparams)

        def create(self, c, tparams):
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
