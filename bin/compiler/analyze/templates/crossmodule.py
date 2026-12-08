# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/crossmodule.py — a dependency's template, instantiated
# in the consumer (#76 §7, R18; plan Phase 5).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.crossmodule
#
# R18 (G7 settled as (c)): there is no IR-level substitution. A consumer
# instantiates a dependency's template from its PUBLISHED declaration — the whole
# verbatim declaration `.headers` now carries (D-b), read back into
# `program.published_templates` with its source path and lines — and the instance
# then goes the §6 way: SUBSTITUTE on the AST, run 2, `build_ir`. Identical to the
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
    """{bare name: published declaration} over every dependency. The first
    dependency to publish a name wins; a module may not shadow a kernel name
    (E9040), so two publishers of one name do not arise in a legal build."""
    out: dict = {}
    for dep in (dep_programs or {}).values():
        for decl in getattr(dep, "published_templates", None) or ():
            out.setdefault(decl.name, decl)
    return out


def unavailable(collected_uses, templates: dict, symbols) -> list:
    """(name, use) for each use of a DEPENDENCY's template that no publication
    serves: a generic class or interface the symbol tables know, declared in
    another module, with no declaration in `templates`. E9062."""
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
    """E9062 at each use `unavailable` found. Reported through `ces._ces`, so in
    shadow it lands in the shadow's collector and gates nothing; at the flip it is
    the build's own error."""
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
    """E9063 (§9.2): two instances of this module's closure whose file names are
    equal under case-folding. Refused before any backend writes a file — the
    emitters cannot diagnose. Reported at the SECOND instance's instantiation site.
    Through `ces._ces`, like E9062: in shadow it gates nothing."""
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
    """The `FOREIGN::name` names a declaration's bodies call."""
    return {
        mc.method
        for mc in _iter_method_calls(decl)
        if isinstance(mc.obj, VarRef) and mc.obj.name == "FOREIGN"
    }


def dependency_foreigns(program, instances, resolver) -> tuple[list, list]:
    """The `FOREIGN BIND`s the dependency instances call that the program does not
    already declare, resolved for each instance's HOME module — `.headers`, then
    `.evir` — by the driver's resolver. They are handed to AUGMENT, so the copy's
    symbol tables and `build_ir` index them like any declaration.
    Returns (declarations, (name, home) pairs nothing could resolve)."""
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


# ── the §6-vs-§7 oracle (§7.3, R13 as amended by R18) ───────────────────────
#
# Under (c) the consumer does not re-implement anything: it runs the §6 path over
# the PUBLISHED declaration. What can still differ is the publication itself — a
# declaration `.headers` rendered lossily, a line the `@source` restore got wrong,
# a body the headers parser read differently from the source parser. So the
# oracle instantiates the same template with the same arguments from the
# PRODUCER'S SOURCE and diffs the two instance declarations. Equal declarations
# take the same pipeline in the same context, so equality here is equality of
# everything downstream; a difference is located by its node path.


def ast_first_difference(a, b, path: str = "decl") -> str | None:
    """The first difference between two AST trees by `==`'s own rules (fields
    declared `compare=False` — spans, `nid`, metadata — are skipped), or None."""
    import dataclasses

    if type(a) is not type(b):
        return f"{path}: {type(a).__name__} != {type(b).__name__}"
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        for f in dataclasses.fields(a):
            # `source_file` is relative in a publication and absolute from a parse,
            # by design (D-b); the LINES, which do compare, are what it locates.
            if not f.compare or f.name == "source_file":
                continue
            d = ast_first_difference(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}")
            if d:
                return d
        return None
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = ast_first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, dict):
        if set(a) != set(b):
            return f"{path}: keys differ"
        for k in a:
            d = ast_first_difference(a[k], b[k], f"{path}[{k!r}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


def oracle(
    instances, published: dict, producer_source, *, module: str, symbols=None, hierarchy=None
) -> tuple[int, list]:
    """(instances compared, differences) for every DEPENDENCY instance.

    `producer_source(home, relative_path, name)` is the driver's (it parses, which
    `analyze/` may not): the declaration as the producer's source file declares
    it, None when that module's source is not available, or a string saying why
    it could not be read."""
    from .substitute import instantiate

    compared, out = 0, []
    for inst in instances:
        tid = getattr(inst.decl, "template_id", None) or ""
        home, _, tname = tid.partition(":")
        if home == module or tname not in published:
            continue
        rel = getattr(published[tname], "source_file", "") or ""
        src_decl = producer_source(home, rel, tname)
        if src_decl is None:
            continue
        if isinstance(src_decl, str):
            out.append(f"{inst.name}: {src_decl}")
            continue
        args = tuple(getattr(inst.decl, "template_args", None) or ())
        twin = instantiate(src_decl, args, module=module, hierarchy=hierarchy, symbols=symbols)
        # The use that required the instance is the consumer's, not the publication's.
        setattr(twin.decl, "instantiated_from", getattr(inst.decl, "instantiated_from", None))
        compared += 1
        d = ast_first_difference(inst.decl, twin.decl)
        if d:
            out.append(f"{inst.name}: {d}")
    return compared, out


# ── D-c: diagnostic ownership (§7.4) ────────────────────────────────────────
#
# "A consumer reports only what its own arguments cause." A finding inside a
# dependency instance either depends on the arguments or it does not. One that
# does not fires for ANY argument the qualifier admits — in particular for the
# template's archetype (§6.7), the stand-in that admits exactly what the
# qualifier promises and nothing more. So: a dependency-instance finding whose
# code and template line also fire on that template's archetype instance is the
# PRODUCER's (its home build owns it, R10); every other one is the consumer's.


def _site_key(finding: str) -> tuple:
    """`E2079 OwnedListNode.ev:37:9` → ("E2079", "OwnedListNode.ev", 37)."""
    import os
    import re

    m = re.match(r"(\S+)\s+(\S+?):(\d+)", finding)
    if not m:
        return (finding, "", 0)
    return (m.group(1), os.path.basename(m.group(2)), int(m.group(3)))


def ownership(findings, archetype_findings, dependency_files: set) -> tuple[list, list]:
    """(the consumer's, the producer's). `dependency_files` are the basenames of
    the dependency templates' source files; a finding elsewhere is the
    consumer's own code and always kept."""
    on_archetype = {_site_key(f) for f in archetype_findings}
    mine, theirs = [], []
    for f in findings:
        key = _site_key(f)
        if key[1] in dependency_files and key in on_archetype:
            theirs.append(f)
        else:
            mine.append(f)
    return mine, theirs
