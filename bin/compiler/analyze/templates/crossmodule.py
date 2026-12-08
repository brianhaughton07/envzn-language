# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/crossmodule.py — a dependency's template, instantiated
# in the consumer.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.crossmodule
#
# There is no IR-level substitution. A consumer
# instantiates a dependency's template from its PUBLISHED declaration — the whole
# verbatim declaration `.headers` carries, read back into
# `program.published_templates` with its source path and lines — and the instance
# then goes the same-module way: SUBSTITUTE on the AST, run 2, `build_ir`. Identical to the
# producer's own lowering by construction, because it IS that lowering.
#
# Three things only the cross-module case needs live here:
#   - which templates the dependencies publish (`dependency_templates`);
#   - the `FOREIGN::` names a dependency's template body calls, resolved
#     `.headers` first and `.evir` second by the driver's resolver
#     (`attach_dependency_foreigns`);
#   - the use of a dependency's template whose declaration was NOT published
#     (`unavailable`, E9062): the dependency was built by a compiler that did not
#     publish it, and the consumer cannot instantiate what it cannot read.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.analyze.support import _iter_method_calls
from compiler.common.ast_nodes import VarRef

from . import uses as template_uses


def dependency_templates(dep_programs) -> dict:
    """Does:    maps each bare template name to the declaration a dependency publishes for it, over
             every dependency.
    When:    templates/flip.instantiate and analyze/driver (for rewrite_format_calls);
             tests/test_templates_crossmodule.py.
    Expects: dep_programs: dependency name -> Program, each carrying `published_templates`, or None.
    Returns: {bare name: published declaration}; empty when there are no dependencies or none
             publishes.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The first dependency to publish a name wins; a module may not shadow a kernel name
    (E9040), so two publishers of one name do not arise in a legal build.
    """
    out: dict = {}
    for dep in (dep_programs or {}).values():
        for decl in getattr(dep, "published_templates", None) or ():
            out.setdefault(decl.name, decl)
    return out


def unavailable(collected_uses, templates: dict, symbols) -> list:
    """Does:    finds each use of a DEPENDENCY's template that no publication serves: a generic
             class or interface the symbol tables know, declared in another module, with no
             declaration in `templates` (E9062).
    When:    templates/flip.instantiate, before substitution, feeding report_unavailable;
             tests/test_templates_crossmodule.py.
    Expects: collected_uses: the collected template uses, with parallel `items` ((name, args)) and
             `uses` (the use nodes; may be empty). templates: the available declarations by bare
             name. symbols: the SymbolTables, or None.
    Returns: a (name, home module, use) triple per template name, first use only; the use is None
             when no use nodes were collected. [] when `symbols` is None or every use is served.
    Mutates: nothing.
    Fails:   skips a name that is served, local, not generic, or of unknown home.
    Errors:  never.
    """
    if symbols is None:
        return []
    declared_in = symbols.declared_in or {}
    current = symbols.current_module
    known = {**(symbols.interfaces or {}), **(symbols.classes or {})}
    out, seen = [], set()
    uses = list(collected_uses.uses) or [None] * len(collected_uses.items)
    for (name, _args), use in zip(collected_uses.items, uses):
        if name in templates or name in seen:
            continue
        decl = known.get(name)
        home = declared_in.get(name)
        if decl is None or not getattr(decl, "type_params", None) or not home or home == current:
            continue
        seen.add(name)
        out.append((name, home, use))
    return out


def report_unavailable(entries) -> None:
    """Does:    reports E9062 at each use `unavailable` found: the dependency was built by a
             compiler that did not publish the template, and the consumer cannot instantiate what it
             cannot read.
    When:    templates/flip.instantiate, with unavailable's result;
             tests/test_templates_crossmodule.py.
    Expects: entries: (name, home module, use) triples.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no CES engine is active.
    Errors:  E9062 through `ces._ces`, as an error; the RecoverableError it raises is caught so
             every entry is reported. At the flip it is the build's own error.
    """
    from compiler.common import ces
    from compiler.common.ces import RecoverableError

    if ces._ces is None:
        return
    for name, home, use in entries:
        try:
            ces._ces.report_error(
                9062,
                getattr(use, "source_file", "") or "",
                getattr(use, "line", 0) or 0,
                0,
                detail=f"`{name}` is declared in {home}",
                at=use,
            )
        except RecoverableError:
            pass


def report_file_name_clashes(items) -> None:
    """Does:    reports E9063 for two instances of this module's closure whose file names are
             equal under case-folding, at the SECOND instance's instantiation site.
    When:    templates/flip.instantiate, after substitution and before any backend writes a
             file (the emitters cannot diagnose).
    Expects: items: the substituted instance items, each with a `name` and a `decl` carrying
             `instantiated_from` (file, line, col).
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no CES engine is active or there are no items. A clash with no
             recorded site is reported at line 0 of no file.
    Errors:  E9063 through `ces._ces`, as an error; the RecoverableError it raises is caught so
             every clash is reported.
    """
    from compiler.common import ces
    from compiler.common.ces import RecoverableError
    from compiler.common.instance_names import file_name_clashes

    if ces._ces is None or not items:
        return
    by_name = {getattr(i, "name", None): i for i in items}
    for first, second in file_name_clashes([getattr(i, "name", "") for i in items]):
        # `instantiated_from` is the use's `(file, line, col)` (substitute._span_of).
        site = getattr(getattr(by_name.get(second), "decl", None), "instantiated_from", None)
        file, line, col = site if site else ("", 0, 0)
        try:
            ces._ces.report_error(
                9063, file, line, col, detail=f"`{first}` and `{second}` map to one file"
            )
        except RecoverableError:
            pass


def foreign_calls(decl) -> set:
    """Does:    collects the `FOREIGN::name` names a declaration's bodies call.
    When:    dependency_foreigns, for each dependency instance; tests/test_templates_crossmodule.py.
    Expects: decl: a class or interface declaration.
    Returns: the set of called names; empty when there is none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return {
        mc.method
        for mc in _iter_method_calls(decl)
        if isinstance(mc.obj, VarRef) and mc.obj.name == "FOREIGN"
    }


def dependency_foreigns(program, instances, resolver) -> tuple[list, list]:
    """Does:    resolves the `FOREIGN BIND`s the dependency instances call that the program does not
             already declare, for each instance's HOME module: `.headers` first, then `.evir`, by
             the driver's resolver.
    When:    templates/flip.instantiate, before AUGMENT, which indexes the result like any
             declaration; tests/test_templates_crossmodule.py.
    Expects: program: the program being compiled, with its `foreigns`. instances: the substituted
             instance items. resolver: `(home, name) -> ForeignDecl or None`, or None.
    Returns: (declarations, missing): the ForeignDecls read from `.evir`, and the (name, home) pairs
             nothing resolved. A declaration resolved from `.headers` is not returned: it is indexed
             already.
    Mutates: nothing.
    Fails:   skips an instance with no home module (a local one). With no resolver, every name lands
             in `missing`.
    Errors:  none of its own; the resolver's propagate.
    """
    have = {fd.name for fd in (getattr(program, "foreigns", None) or ())}
    found, missing = [], []
    for inst in instances:
        home = template_uses.home_module(inst.decl, "")
        if not home:
            continue
        for name in sorted(foreign_calls(inst.decl) - have):
            fd = resolver(home, name) if resolver is not None else None
            if fd is None:
                missing.append((name, home))
            elif fd.resolved_from:  # from `.evir`; a `.headers` one is indexed already
                found.append(fd)
            have.add(name)
    return found, missing


# DEAD-CANDIDATE 2026-12-03 — the two-path oracle: called only by templates/shadow.run_shadow
# (the retired EV_MONO_SHADOW measurement); ast_first_difference serves only it.
# Remove after a clean full run:
# # ── the two-path oracle ──────────────────────────────────────────────────────
# #
# # The consumer does not re-implement anything: it runs the same-module path over
# # the PUBLISHED declaration. What can still differ is the publication itself — a
# # declaration `.headers` rendered lossily, a line the `@source` restore got wrong,
# # a body the headers parser read differently from the source parser. So the
# # oracle instantiates the same template with the same arguments from the
# # PRODUCER'S SOURCE and diffs the two instance declarations. Equal declarations
# # take the same pipeline in the same context, so equality here is equality of
# # everything downstream; a difference is located by its node path.
#
#
# def ast_first_difference(a, b, path: str = "decl") -> str | None:
#     """Does:    finds the first difference between two AST trees by `==`'s own rules, skipping
#              fields declared `compare=False` (spans, `nid`, metadata) and `source_file`.
#     When:    oracle, diffing an instance from the publication against its twin from the producer's
#              source; itself, recursively.
#     Expects: a, b: AST nodes, lists, tuples, dicts or leaves. path: the node path so far.
#    Returns: a description naming the node path of the first difference (a type, length, key-set or
#              value mismatch), or None when the trees are equal.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#
#     `source_file` is relative in a publication and absolute from a parse, by design (D-b);
#     the LINES, which do compare, are what it locates.
#     """
#     import dataclasses
#
#     if type(a) is not type(b):
#         return f"{path}: {type(a).__name__} != {type(b).__name__}"
#     if dataclasses.is_dataclass(a) and not isinstance(a, type):
#         for f in dataclasses.fields(a):
#             # `source_file` is relative in a publication and absolute from a parse,
#             # by design (D-b); the LINES, which do compare, are what it locates.
#             if not f.compare or f.name == "source_file":
#                 continue
#             d = ast_first_difference(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}")
#             if d:
#                 return d
#         return None
#     if isinstance(a, (list, tuple)):
#         if len(a) != len(b):
#             return f"{path}: length {len(a)} != {len(b)}"
#         for i, (x, y) in enumerate(zip(a, b)):
#             d = ast_first_difference(x, y, f"{path}[{i}]")
#             if d:
#                 return d
#         return None
#     if isinstance(a, dict):
#         if set(a) != set(b):
#             return f"{path}: keys differ"
#         for k in a:
#             d = ast_first_difference(a[k], b[k], f"{path}[{k!r}]")
#             if d:
#                 return d
#         return None
#     return None if a == b else f"{path}: {a!r} != {b!r}"
#
#
# def oracle(
#     instances, published: dict, producer_source, *, module: str, symbols=None, hierarchy=None
# ) -> tuple[int, list]:
#   """Does:    compares every DEPENDENCY instance with the same template instantiated with the same
#              arguments from the PRODUCER'S SOURCE (the two-path oracle).
#     When:    templates/shadow.run_shadow, the EV_MONO_SHADOW measurement, which nothing in the
#              compiler calls.
#     Expects: instances: the substituted instance items. published: the published declarations by
#              bare name. producer_source: the driver's `(home, relative_path, name)` callback (it
#              parses, which `analyze/` may not), answering the declaration, None when the source is
#              not available, or a string saying why it could not be read. module: the module being
#              compiled. symbols, hierarchy: passed to substitute.instantiate.
#     Returns: (instances compared, differences), each difference `<instance>: <what>`.
#     Mutates: each twin's declaration gets the instance's `instantiated_from`; the instances are
#              untouched.
#     Fails:   skips a local instance, one whose template was not published, and one whose source is
#              not available.
#     Errors:  none of its own; substitute.instantiate's propagate.
#     """
#     from .substitute import instantiate
#
#     compared, out = 0, []
#     for inst in instances:
#         tid = getattr(inst.decl, "template_id", None) or ""
#         home, _, tname = tid.partition(":")
#         if home == module or tname not in published:
#             continue
#         rel = getattr(published[tname], "source_file", "") or ""
#         src_decl = producer_source(home, rel, tname)
#         if src_decl is None:
#             continue
#         if isinstance(src_decl, str):
#             out.append(f"{inst.name}: {src_decl}")
#             continue
#         args = tuple(getattr(inst.decl, "template_args", None) or ())
#         twin = instantiate(src_decl, args, module=module, hierarchy=hierarchy, symbols=symbols)
#         # The use that required the instance is the consumer's, not the publication's.
#         setattr(twin.decl, "instantiated_from", getattr(inst.decl, "instantiated_from", None))
#         compared += 1
#         d = ast_first_difference(inst.decl, twin.decl)
#         if d:
#             out.append(f"{inst.name}: {d}")
#     return compared, out


# ── diagnostic ownership ────────────────────────────────────────────────────
#
# "A consumer reports only what its own arguments cause." A finding inside a
# dependency instance either depends on the arguments or it does not. One that
# does not fires for ANY argument the qualifier admits — in particular for the
# template's archetype, the stand-in that admits exactly what the
# qualifier promises and nothing more. So: a dependency-instance finding whose
# code and template line also fire on that template's archetype instance is the
# PRODUCER's (its home build owns it); every other one is the consumer's.


def _site_key(finding: str) -> tuple:
    """Does:    reads a finding's (code, file basename, line) key: `E2079 OwnedListNode.ev:37:9` ->
             ("E2079", "OwnedListNode.ev", 37).
    When:    ownership.
    Expects: finding: a rendered finding string.
    Returns: the key; (finding, "", 0) when the string does not have that shape.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import os
    import re

    m = re.match(r"(\S+)\s+(\S+?):(\d+)", finding)
    if not m:
        return (finding, "", 0)
    return (m.group(1), os.path.basename(m.group(2)), int(m.group(3)))


def ownership(findings, archetype_findings, dependency_files: set) -> tuple[list, list]:
    """Does:    splits dependency-instance findings into the consumer's and the producer's: a
             finding in a dependency template's file whose code and line also fire on that
             template's archetype instance is the PRODUCER's (its home build owns it).
    When:    tests/test_templates_crossmodule.py; no caller in the compiler.
    Expects: findings: the rendered findings to split. archetype_findings: those fired on the
             archetype instances. dependency_files: the basenames of the dependency templates'
             source files.
    Returns: (the consumer's, the producer's); a finding outside `dependency_files` is the
             consumer's own code and always kept.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    on_archetype = {_site_key(f) for f in archetype_findings}
    mine, theirs = [], []
    for f in findings:
        key = _site_key(f)
        if key[1] in dependency_files and key in on_archetype:
            theirs.append(f)
        else:
            mine.append(f)
    return mine, theirs
