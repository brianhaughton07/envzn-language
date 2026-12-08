# compiler/driver/headers_writer.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Writing `<Module>.headers` — the Envzn-syntax declaration file a dependent module reads in
place of the source. Moved out of module_driver.py in Phase 3 of 11 of the compiler stage restructure."""

from __future__ import annotations

from pathlib import Path
import re

from compiler.analyze.support import _typeref_to_str
from compiler.analyze.support import set_headers_own_ctx
from compiler.common.ast_nodes import Param
from compiler.common.ast_nodes import Program
from compiler.common.ast_nodes import TypeRef
from compiler.analyze.kernel_surface_names import _declared_type_names
from compiler.common.supertype_edges import (
    class_parent_ref,
    class_interface_refs,
    interface_parent_refs,
    render_edge,
)


def _constraint_atom_to_str(a) -> str:
    """One ConstraintAtom → qualifier syntax: a name with optional `(EXCEPT …)`."""
    s = a.name
    if a.except_members:
        s += " (EXCEPT " + ", ".join(a.except_members) + ")"
    return s


def _type_constraint_to_str(tc) -> str:
    """RHS of one `T IS <alternatives>` — the OR list joined by commas; a
    multi-atom conjunction renders as a parenthesized `(X AND Y …)` group."""
    parts: list[str] = []
    for conj in tc.alternatives:
        if len(conj.atoms) == 1:
            parts.append(_constraint_atom_to_str(conj.atoms[0]))
        else:
            parts.append("(" + " AND ".join(_constraint_atom_to_str(a) for a in conj.atoms) + ")")
    return ", ".join(parts)


def _method_generic_lines(m, indent: str = "    ") -> list[str]:
    """3C — the `TEMPLATE: GIVEN …:` preamble of a GENERIC METHOD, for `.headers`.
    Without it a consumer parses `METHOD parse(String) RETURNS (T | STATUS)` — a
    non-generic method returning an unknown type — so every `Codec.parse[T](…)`
    call site fires E2129 and the qualifier (E2114) is never enforced across the
    module boundary. Mirrors the class-qualifier round-trip of Bug #128."""
    q = getattr(m, "qualifier", None)
    if not getattr(m, "type_params", None) or q is None:
        return []
    return [indent + _qualifier_to_str(q)]


def _method_type_params(m) -> str:
    """`[T]` / `[K, V]` on a generic METHOD name — the post-name form (I.K.vi.f)."""
    tps = getattr(m, "type_params", None) or []
    return f"[{', '.join(tps)}]" if tps else ""


def _qualifier_to_str(q) -> str:
    """Reconstruct a templated class's `TEMPLATE: GIVEN …:` preamble line from
    its Qualifier AST so the qualifier round-trips through `.headers`. Bug #128:
    a consuming module must see kernel-collection qualifiers (`Array`'s
    `GIVEN TYPE T IS Cloneable, PRIMITIVE (EXCEPT boolean)`, etc.) to enforce
    E2114 on the element type — without this they arrive with `.qualifier=None`
    and the instantiation is never checked. Single-param form is
    `GIVEN TYPE T IS <alts>:`; multi-param is `GIVEN TYPES K, V; K IS …; V IS …:`."""
    if len(q.type_params) == 1:
        return (
            f"TEMPLATE: GIVEN TYPE {q.type_params[0]} IS "
            f"{_type_constraint_to_str(q.constraints[0])}:"
        )
    params = ", ".join(q.type_params)
    clauses = "; ".join(f"{tc.type_param} IS {_type_constraint_to_str(tc)}" for tc in q.constraints)
    return f"TEMPLATE: GIVEN TYPES {params}; {clauses}:"


def _ref_marker(t: TypeRef) -> str:
    """The `REFERENCE` / `MUTABLE REFERENCE` declaration marker carried by a
    FIELD's TypeRef, or "" — the field-side counterpart of the marker
    `_param_to_str` reconstructs from the Param flags.

    A field has no separate flag: `PRIVATE REFERENCE char32[] source` parks its
    marker on the TypeRef alone. `_typeref_to_str` renders the type EXPRESSION
    and deliberately not the declaration marker (params have rendered theirs at
    the declaration site since they were written, and it also feeds three FOREIGN
    diagnostic messages in cross_module_diagnostics.py, which want the bare
    type) — so with no field-side renderer the marker was simply dropped, and
    `StringView.ev`'s `PRIVATE REFERENCE char32[] source` reached every consumer
    as `PRIVATE char32[] source`.

    The reader was never the problem: hand a `.headers` a `REFERENCE` field and
    the parser sets `is_reference=True`. Only the writer was missing.

    THIRD instance of this drop, and the other two are recorded in
    `_typeref_to_str` itself — the `[,]` N-D form, then `fixed_dims`/`is_sso`
    (`PRIVATE char32[128+] data` published as `PRIVATE char32 data`, which made
    the kernel and a module build DISAGREE about DynamicString's relocatability).
    Same shape each time: an attribute of the declaration that no renderer on the
    path happens to ask about.

    Currently latent rather than live, which is why it survived: blittability
    tests `is_reference` FIRST and answers _OWNING, and all 18 published REFERENCE
    fields reference heap classes, which reach the same _OWNING answer down the
    "heap CLASS field" fallback. It goes live the moment one of those referents
    becomes a VALUE CLASS or STRUCT — the verdicts then diverge exactly the way
    DynamicString's did."""
    if getattr(t, "is_mutable_reference", False):
        return "MUTABLE REFERENCE "
    if getattr(t, "is_reference", False):
        return "REFERENCE "
    return ""


def _param_to_str(p: Param) -> str:
    """Serialize a Param back to Envzn declaration syntax.

    Reconstructs the three parameter modes (plain, REFERENCE, MUTABLE
    REFERENCE) so downstream modules loading the dep's `.headers` re-parse
    the declaration as written. An OWNING parameter is written plain — that is
    what plain means (param-modes Phase 2); `MOVE` is retired and the parser
    rejects it (E1164). The consumer re-derives ownership with its own
    `param_ownership` pass, which walks dependency declarations too, so
    cross-module consumption is still poisoned (`analyze/move_analysis.py`)."""
    if getattr(p, "is_mutable_reference", False):
        marker = "MUTABLE REFERENCE "
    elif getattr(p, "is_reference", False):
        marker = "REFERENCE "
    else:
        marker = ""
    ellipsis = "..." if p.variadic else ""
    return f"{marker}{_typeref_to_str(p.type)}{ellipsis} {p.name}"


_PARENT_GENERIC_RE = re.compile(r"^([^<]+)<(.+)>$")


def _format_type_params(type_params: list[str]) -> str:
    """Render a list of declared type-parameter names as `[T]` / `[K, V]`,
    or "" when empty. Headers always use the bracket form (modern canonical
    per DEMAGIC C1); the parser still accepts `OF T` as a synonym."""
    if not type_params:
        return ""
    return f"[{', '.join(type_params)}]"


def _format_parent(name: str | None) -> str:
    """Render a parent class / interface name for the .headers file.
    The parser stores parent bases in Envzn form with C++ angle
    brackets (`Foo<binary>`), so this only swaps `<...>` for the
    headers `[...]` bracket form. Bare names pass through unchanged."""
    if not name:
        return ""
    return _angles_to_brackets(name)


def _angles_to_brackets(name: str) -> str:
    """`Foo<Bar<T>>` -> `Foo[Bar[T]]` — EVERY level, not just the outermost.

    The `.headers` file is ENVZN source: it is re-read by the ordinary parser,
    so anything written into it must be spellable in Envzn. Angle brackets are
    the INTERNAL storage form only.

    This replaced a regex that matched one `Base<args>` and comma-split the
    tail, which handled a flat argument list and silently passed a NESTED one
    through with its angles intact. Once a type argument could itself be
    parameterised (2026-09-15), that wrote
    `Equatable[Dictionary<K, V, H>]` into the headers — not Envzn, and not
    re-parseable. The parse failure was then swallowed by the caller's
    `except Exception: pass`, so the kernel silently stopped being a dep
    program and every kernel type looked non-parametric to every module.
    A writer that emits what its own reader cannot read is the defect; one
    character-level swap has no level to forget.
    """
    return name.replace("<", "[").replace(">", "]")


def _format_returns(m) -> str:
    """Render the RETURNS clause for a MethodDecl/MethodSig in headers form.
    Three shapes:
      - void:                                   ""                (no RETURNS)
      - unnamed type (interface convention):    "RETURNS T"       or
                                                "RETURNS REFERENCE T"
      - named return (canonical method form):   "RETURNS (T name[, U name2, ...])"
    Returns the string starting with a leading space (for direct concat) or
    "" when there is no return."""
    rt = m.return_type
    if rt is None:
        return ""
    if rt.name == "void":
        return ""
    rname = m.return_name or ""
    # Bug #178: a `MUTABLE REFERENCE T` return must serialize its qualifier
    # too — not just `REFERENCE`. Dropping it (the old behaviour) made a
    # consumer see `mutableAt` / `lookupMutableReference` as a plain-value
    # pipe slot, so the `=@ $=` bind re-took the slot's address (`T**`).
    is_mut_ref = getattr(m, "returns_is_mutable_reference", False)
    is_ref = getattr(m, "returns_is_reference", False)
    ref_prefix = "MUTABLE REFERENCE " if is_mut_ref else "REFERENCE " if is_ref else ""
    if rname:
        # Phase 8 / pipe-XOR (2026-05-14): preserve the pipe-vs-comma
        # distinction in the .headers emission. Comma form means "all
        # slots populated on every return" (legacy multi-return);
        # pipe form (`|`) means "mutually-exclusive — exactly one slot
        # populated per call" (the pipe-XOR convention). Without this,
        # downstream modules see comma form and treat every multi-return
        # as non-pipe — IF/WHILE pipe-lowering doesn't fire, callers
        # break at the C++ `tuple as bool` boundary.
        is_pipe = getattr(m, "return_is_pipe", False)
        first = f"{ref_prefix}{_typeref_to_str(rt)} {rname}"
        extras = [f"{_typeref_to_str(e.type)} {e.name}" for e in (m.extra_returns or [])]
        if not extras:
            return f" RETURNS ({first})"
        if is_pipe:
            # Pipe-XOR: the success slots are comma-joined, and the one
            # `|` precedes the final STATUS slot (the parser guarantees
            # STATUS is the last slot). For a single success slot this
            # degenerates to `first | status`.
            success = [first] + extras[:-1]
            body = f"{', '.join(success)} | {extras[-1]}"
        else:
            # Comma multi-return — every slot populated on every return.
            body = ", ".join([first] + extras)
        return f" RETURNS ({body})"
    return f" RETURNS {ref_prefix}{_typeref_to_str(rt)}"


def _doc_lines(doc: str, indent: str = "") -> list[str]:
    """Render a doc-comment payload (newline-joined prose, possibly empty) as a
    list of `/// ...` lines at the given indent. Each source line gets its own
    `///` prefix, so multi-line @-tag prose round-trips faithfully. Empty
    payloads produce no lines."""
    if not doc:
        return []
    out: list[str] = []
    for raw in doc.split("\n"):
        if raw == "":
            out.append(f"{indent}///")
        else:
            out.append(f"{indent}/// {raw}")
    return out


# D-b (#76 §7.4, R18): the publication closure. A consumer re-lowers a
# dependency's template from its PUBLISHED declaration, so a template is written
# whole — verbatim source, from its `TEMPLATE:` line to its closing brace — with
# its source path as a doc tag the reader turns back into `source_file` and the
# original line numbers. Verbatim, not re-rendered: there is no second printer of
# Envzn to drift from the parser. A template's span holds no substrate
# `FOREIGN BIND` (those are file-scoped, outside the class).
SOURCE_TAG = "@source"


def _source_base(program) -> str | None:
    """The common ancestor of the module's source files — `normalize_spans`'s rule
    for the `.evir`, applied to `.headers`: a published path is MODULE-RELATIVE, so
    the artifact is the same bytes on every machine and leaks no home directory."""
    import os

    files = {
        d.source_file
        for d in list(program.classes) + list(program.interfaces)
        if getattr(d, "source_file", "") and os.path.isabs(d.source_file)
    }
    if not files:
        return None
    try:
        return os.path.commonpath([os.path.dirname(f) for f in files])
    except ValueError:
        return None


def _verbatim_template(decl, base: str | None = None) -> list[str] | None:
    """The template's own source lines, with its doc and `@source` tag, or None
    when it is not a template or its source cannot be read (then it is written
    signature-only, as before)."""
    # A NAMESPACE holding generic METHODS publishes whole too (§11): a consumer
    # instantiates `Mda.row[int64]` from the body, as it does a class template.
    # So does a PRIMITIVE holding them (`Opaque.wrap[T]`, Brian 2026-10-29): the
    # source re-parses as the PRIMITIVE it is, so the consumer knows its owner.
    generic_ns = (
        getattr(decl, "is_namespace", False) or getattr(decl, "is_primitive", False)
    ) and any(getattr(m, "type_params", None) for m in (getattr(decl, "methods", None) or ()))
    if not getattr(decl, "type_params", None) and not generic_ns:
        return None
    src = getattr(decl, "source_file", "") or ""
    qual = getattr(decl, "qualifier", None)
    start = getattr(qual, "line", 0) or getattr(decl, "line", 0)
    end = getattr(decl, "end_line", 0)
    if not src or not start or not end or end < start:
        return None
    try:
        text = Path(src).read_text().splitlines()
    except OSError:
        return None
    body = text[start - 1 : end]
    if not body or not body[-1].rstrip().endswith("}"):
        return None
    import os

    shown = os.path.relpath(src, base) if base and os.path.isabs(src) else src
    out = _doc_lines(getattr(decl, "doc_comment", ""))
    out.append(f"/// {SOURCE_TAG} {shown}:{start}")
    return out + body


def _restore_authored_types(node, seen=None) -> None:
    """Every retargeted `TypeRef` under `node`, back to its authored spelling
    (`origin` = template, arguments as written, namespace as written)."""
    import dataclasses
    from compiler.common.ast_nodes import TypeRef

    seen = seen if seen is not None else set()
    if node is None or isinstance(node, (str, bytes, int, float, bool)) or id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, (list, tuple)):
        for x in node:
            _restore_authored_types(x, seen)
        return
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return
    origin = node.origin if isinstance(node, TypeRef) else None
    if isinstance(node, TypeRef) and origin is not None:
        node.name, node.params = origin[0], list(origin[1])
        node.namespace = origin[2] if len(origin) > 2 else node.namespace
        node.origin = None
    for f in dataclasses.fields(node):
        _restore_authored_types(getattr(node, f.name, None), seen)
    # DEAD-CANDIDATE 2026-10-26 — see `_restore_edge_strings`.
    # _restore_edge_strings(node)


# DEAD-CANDIDATE 2026-10-26 — the writer renders EXTENDS / IMPLEMENTS from the edge
# REFS (Phase 8 of 11, step 6a), which `_restore_authored_types` has already put back
# to their authored spelling, so rebuilding the instance-named edge STRINGS is dead
# work. Remove after a clean full-suite run.
# def _restore_edge_strings(decl) -> None:
#     """RETARGET also renamed a declaration's edge STRINGS (`IMPLEMENTS
#     ENVZN:Equatable[m:Widget]`), which the writer prints as they are. Each one that
#     names an instance is re-rendered from its edge ref, restored just above."""
#     from compiler.common.template_names import is_instance_name
#     from compiler.analyze.templates.substitute import _edge_str
#     from compiler.common.ast_nodes import ClassDecl, InterfaceDecl
#     if isinstance(decl, ClassDecl):
#         refs = list(decl.implements_refs or ())
#         if refs and len(refs) == len(decl.implements or ()):
#             decl.implements = [_edge_str(r) if is_instance_name(s) else s
#                                for s, r in zip(decl.implements, refs)]
#         if decl.extends and is_instance_name(decl.extends) and decl.extends_ref is not None:
#             decl.extends = _edge_str(decl.extends_ref)
#     elif isinstance(decl, InterfaceDecl):
#         refs = list(decl.extends_refs or ())
#         if refs and len(refs) == len(decl.extends or ()):
#             decl.extends = [_edge_str(r) if is_instance_name(s) else s
#                             for s, r in zip(decl.extends, refs)]


def write_headers_file(
    program: Program, version: str, path: Path, module_name: str | None = None
) -> None:
    """Write a .headers file from a parsed Program: declarations, and — for a
    template — its full verbatim source (D-b, #76 §7.4).
    §17 Visibility: INTERNAL-marked enums/structs are module-private and omitted
    from .headers. An INTERNAL CLASS is published WITH its marker (D-b), so a
    consumer can resolve what a template body reaches and reject naming it (E2157).
    Bug #24: INTERNAL fields and methods inside otherwise-public classes ARE
    listed (with the INTERNAL marker preserved) so the cross-module analyzer
    check can reject accesses with a §17 diagnostic — the marker is the
    enforcement signal, not the absence of the line. Also emits `MODULE <name>`
    above `VERSION` when a module_name is supplied (§17 MODULE Declaration).
    Doc-comments captured by the parser as `///` runs are re-emitted verbatim
    above each declaration so consumers (and tooling) see the same prose the
    author wrote in the source `.ev` files."""
    # #76 Phase 6: a template INSTANCE is never published — consumers instantiate
    # from the template itself (§7) — and an archetype is analysis-only. Under
    # `EV_MONO_EMIT` the analyzed program carries both; the surface is the rest.
    import dataclasses as _dc

    if any(
        getattr(d, "template_id", None) or getattr(d, "is_archetype", False)
        for d in list(program.classes) + list(program.interfaces)
    ):
        import copy as _copy

        program = _dc.replace(
            program,
            classes=_copy.deepcopy(
                [
                    d
                    for d in program.classes
                    if not (getattr(d, "template_id", None) or getattr(d, "is_archetype", False))
                ]
            ),
            interfaces=_copy.deepcopy(
                [
                    d
                    for d in program.interfaces
                    if not (getattr(d, "template_id", None) or getattr(d, "is_archetype", False))
                ]
            ),
        )
        # RETARGET renamed every ground use to its instance; a header publishes
        # what the author wrote. The origin carries it.
        _restore_authored_types(program.classes)
        _restore_authored_types(program.interfaces)

    lines: list[str] = []
    source_base = _source_base(program)
    # Bug #301 — serialize this module's OWN type references fully-qualified
    # (`mda::TextColumn`) so a consumer that declares a same-named type still
    # resolves them to this module. NON-KERNEL only: kernel types are universally
    # in scope and unshadowable (E9040), so `String` / `ENVZN::String` name the
    # same symbol — no need to rewrite or emit a qualifier for them.
    set_headers_own_ctx(
        (module_name, frozenset(_declared_type_names(program)))
        if module_name and module_name != "ENVZN"
        else None
    )
    # Optional hand-written banner: if `<folder>/<module>.headers-template`
    # exists, its contents are prepended verbatim before MODULE/VERSION.
    # The template is pure prose (`//` / `/* */` only) — the headers parser
    # ignores comment lines, so the banner is invisible at parse time but
    # visible to anyone reading the file. Lets each module ship a curated
    # opening blurb that survives the auto-regeneration of the body. The
    # kernel uses this for its "ENVZN — Built-in types..." banner.
    template_stem = module_name or path.stem
    template_path = path.parent / f"{template_stem}.headers-template"
    if template_path.exists():
        template_text = template_path.read_text().rstrip()
        if template_text:
            lines.append(template_text)
            lines.append("")
    if module_name:
        lines.append(f"MODULE {module_name}")
    lines.append(f"VERSION {version}")
    lines.append("")
    for g in program.groups:
        lines.extend(_doc_lines(getattr(g, "doc_comment", "")))
        lines.append(f"GROUP {g.name} {{")
        lines.append("    " + ", ".join(g.qualified_members))  # as written: `mod::` kept
        lines.append("}")
        lines.append("")
    # V1 Part F piece 4: export CONVERSIONS blocks (declaration-only — operator
    # signatures, no bodies) so a consuming module's compiler can resolve its
    # `x AS T` / `x INTO T` use sites against the kernel's conversions.
    for conv in getattr(program, "conversions", None) or []:
        lines.extend(_doc_lines(getattr(conv, "doc_comment", "")))
        lines.append(f"CONVERSIONS {conv.name} {{")
        for op in conv.operators:
            lines.extend(_doc_lines(getattr(op, "doc_comment", ""), "    "))
            lines.append(
                f"    OPERATOR {op.kind} (FROM {_param_to_str(op.from_param)}){_format_returns(op)}"
            )
        lines.append("}")
        lines.append("")
    for e in program.enums:
        if getattr(e, "is_internal", False):
            continue
        raw = getattr(e, "raw_values", {})
        if raw:
            cases = " ".join(f"{c} = {raw[c]}" if c in raw else c for c in e.cases)
        else:
            cases = " ".join(e.cases)
        lines.extend(_doc_lines(getattr(e, "doc_comment", "")))
        lines.append(f"ENUM {e.name} {{ {cases} }}")
        lines.append("")
    for iface in program.interfaces:
        whole = _verbatim_template(iface, source_base)
        if whole is not None:
            lines.extend(whole)
            lines.append("")
            continue
        tparams = _format_type_params(getattr(iface, "type_params", []) or [])
        header = f"INTERFACE {iface.name}{tparams}"
        if interface_parent_refs(iface):
            # One or more parents, comma-separated — the same spelling the
            # source uses, so `parse_headers_file` round-trips through the
            # ordinary INTERFACE production with no headers-only branch.
            # Rendered from the edge refs (Phase 8 of 11, step 6a; E12).
            header += " EXTENDS " + ", ".join(
                _format_parent(render_edge(e)) for e in interface_parent_refs(iface)
            )
        # #342: persist a templated INTERFACE's qualifier exactly as Bug #128 does
        # a class's. Without it `Dictionary[K, V, H]` reached every consumer with
        # `.qualifier=None`, so `V IS (Cloneable AND Equatable[V])` was
        # unenforceable outside the kernel.
        if getattr(iface, "qualifier", None) is not None:
            lines.append(_qualifier_to_str(iface.qualifier))
        lines.extend(_doc_lines(getattr(iface, "doc_comment", "")))
        lines.append(f"{header} {{")
        for m in iface.methods:
            params = ", ".join(_param_to_str(p) for p in m.params)
            mod_prefix = "MODIFY " if getattr(m, "is_modify", False) else ""
            lines.extend(_doc_lines(getattr(m, "doc_comment", ""), "    "))
            lines.extend(_method_generic_lines(m))
            lines.append(
                f"    {mod_prefix}METHOD {m.name}{_method_type_params(m)}"
                f"({params}){_format_returns(m)}"
            )
        lines.append("}")
        lines.append("")
    for s in program.structs:
        if getattr(s, "is_internal", False):
            continue
        tparams = _format_type_params(getattr(s, "type_params", []) or [])
        lines.extend(_doc_lines(getattr(s, "doc_comment", "")))
        lines.append(f"STRUCT {s.name}{tparams} {{")
        # Bug #61: nested GROUP / ENUM declarations inside a STRUCT body
        # (e.g. `STRUCT STATUS { GROUP Kind { SUCCESS, PARTIAL_SUCCESS,
        # FAILURE } ; Kind kind }`). Emit them first so consumer-side
        # parsing sees the nested type before the field that uses it.
        for nd in getattr(s, "nested_decls", []) or []:
            from compiler.common.ast_nodes import GroupDecl as _G, EnumDecl as _E

            if isinstance(nd, _G):
                lines.append(f"    GROUP {nd.name} {{ {', '.join(nd.qualified_members)} }}")
            elif isinstance(nd, _E):
                raw = getattr(nd, "raw_values", {})
                if raw:
                    cases = " ".join(f"{c} = {raw[c]}" if c in raw else c for c in nd.cases)
                else:
                    cases = " ".join(nd.cases)
                lines.append(f"    ENUM {nd.name} {{ {cases} }}")
        for f in s.fields:
            lines.extend(_doc_lines(getattr(f, "doc_comment", ""), "    "))
            lines.append(f"    {_ref_marker(f.type)}{_typeref_to_str(f.type)} {f.name}")
        lines.append("}")
        lines.append("")
    # A UNION is kernel-internal storage (E6062), but it is the type of a field a
    # consumer's code reaches: a PRIMITIVE's generic member is instantiated in the
    # module that uses it (`opaque.unwrap[T]` reads `d.store`), so the consumer's
    # tables must know the union's arms, as they know a STRUCT's fields.
    for u in getattr(program, "unions", None) or []:
        lines.extend(_doc_lines(getattr(u, "doc_comment", "")))
        lines.append(f"UNION {u.name} {{")
        for f in u.fields:
            lines.append(f"    {_ref_marker(f.type)}{_typeref_to_str(f.type)} {f.name}")
        lines.append("}")
        lines.append("")
    for c in program.classes:
        # A CONVERSIONS host is a NAMESPACE class carrying operators, and it is
        # exported by the CONVERSIONS writer below (which emits the operators the
        # plain `NAMESPACE` form cannot). Emitting it here too wrote the host
        # TWICE into `.headers` — once `CONVERSIONS Name {`, once `NAMESPACE
        # Name {` — and the duplicate declaration broke the re-parse, so every
        # kernel type after it failed to resolve in consuming modules.
        if getattr(c, "operators", None):
            continue
        # D-b: an INTERNAL class is published WITH its marker, not omitted — a
        # template body reaches it (X16: `ThreadCondition` in `Channel`/`Future`),
        # and a consumer naming it is E2157, not an unresolved name.
        whole = _verbatim_template(c, source_base)
        if whole is not None:
            lines.extend(whole)
            lines.append("")
            continue
        mods = ["INTERNAL"] if c.is_internal else []
        if c.is_abstract:
            mods.append("ABSTRACT")
        if c.is_final:
            mods.append("FINAL")
        if getattr(c, "is_singleton", False):
            mods.append("SINGLETON")
        # ARC (2026-05-29): carry the SHARED-CLASS marker cross-module so a
        # consumer's E2117 referent check and shared-eligibility analysis can
        # see that an imported class is a monitor.
        if getattr(c, "is_shared", False):
            mods.append("SHARED")
        # Carry the IMMUTABLE marker cross-module (2026-11-23, I.K.i(c)): a consumer's
        # class may hold an imported IMMUTABLE class as a field (rule 3) or extend
        # one (rule 5), and both are judged from the dependency's declaration.
        if getattr(c, "is_immutable", False):
            mods.append("IMMUTABLE")
        # Carry the VALUE-CLASS marker cross-module (2026-06-24): a consumer must
        # re-derive value semantics (inline storage, bare `.`-access, value copy)
        # for an imported VALUE CLASS — without this the dependency parses as a
        # regular heap class and lowers it to `_ev_unique<T>`. Replaces the former
        # hardcoded DynamicString/DynamicByteBuffer name list.
        if getattr(c, "is_value_class", False):
            mods.append("VALUE")
        # Carry the HIDDEN marker cross-module (2026-09-16). Without it E1131 —
        # "a HIDDEN class name may only be a CREATE target" — was enforceable
        # ONLY inside the module that declares the class, because the use-site
        # pass builds its name set from `program.classes` and the exported
        # header said plain `CLASS`. That is precisely backwards: the declaring
        # module is the one place the author already knows the class is hidden,
        # and every CONSUMER — the population the rule exists to protect — was
        # free to name it as a type. Five kernel dictionaries are HIDDEN and
        # none of them was enforced outside the kernel.
        if getattr(c, "is_hidden", False):
            mods.append("HIDDEN")
        prefix = " ".join(mods) + " " if mods else ""
        tparams = _format_type_params(getattr(c, "type_params", []) or [])
        if getattr(c, "is_namespace", False):
            # A NAMESPACE exports as `NAMESPACE Name { ... }` (not SINGLETON
            # CLASS) so a consuming module re-parses it as a namespace and
            # lowers `Name->m()` to `Name::m()` rather than a singleton instance.
            header = ("INTERNAL " if c.is_internal else "") + f"NAMESPACE {c.name}"
        else:
            header = f"{prefix}CLASS {c.name}{tparams}"
        # The edges rendered from their refs (Phase 8 of 11, step 6a; E12).
        parent_ref = class_parent_ref(c)
        if parent_ref is not None:
            header += f" EXTENDS {_format_parent(render_edge(parent_ref))}"
        if class_interface_refs(c):
            header += " IMPLEMENTS " + ", ".join(
                _format_parent(render_edge(p)) for p in class_interface_refs(c)
            )
        # Bug #128: persist the templated class's qualifier so a consuming
        # module can enforce E2114 on the element type. Emitted immediately
        # above the class (the parser attaches the qualifier to the following
        # declaration); the decl owns the doc comment, so the preamble goes
        # ahead of the doc lines.
        if getattr(c, "qualifier", None) is not None:
            lines.append(_qualifier_to_str(c.qualifier))
        lines.extend(_doc_lines(getattr(c, "doc_comment", "")))
        lines.append(f"{header} {{")
        for f in c.fields:
            # Bug #24: INTERNAL members ARE listed in .headers (with the INTERNAL
            # marker preserved) so the cross-module analyzer check can reject
            # accesses with a §17 diagnostic. The marker tells consumers they
            # exist but are not accessible from outside the declaring module.
            field_mods = list(f.modifiers)
            # A CONSTANT stays a CONSTANT to a consumer: without the marker a
            # namespace's `CONSTANT String K` read as a plain field, and
            # `Fields.DATE_TIME_PATTERN` from another module lowered to a field read
            # (serde plan Phase 10).
            if getattr(f, "is_constant", False) and "CONSTANT" not in field_mods:
                field_mods.insert(0, "CONSTANT")
            if getattr(f, "is_internal", False):
                field_mods.insert(0, "INTERNAL")
            field_mods_str = " ".join(field_mods) + " " if field_mods else ""
            lines.extend(_doc_lines(getattr(f, "doc_comment", ""), "    "))
            if getattr(f, "is_foreign_bind", False):
                lines.append(f"    FOREIGN BIND CONSTANT {_typeref_to_str(f.type)} {f.name}")
                continue
            lines.append(
                f"    {field_mods_str}{_ref_marker(f.type)}{_typeref_to_str(f.type)} {f.name}"
            )
        if c.init:
            params = ", ".join(_param_to_str(p) for p in c.init.params)
            lines.extend(_doc_lines(getattr(c.init, "doc_comment", ""), "    "))
            lines.append(f"    INIT({params})")
        for ei in c.extra_inits:
            params = ", ".join(_param_to_str(p) for p in ei.params)
            lines.extend(_doc_lines(getattr(ei, "doc_comment", ""), "    "))
            lines.append(f"    INIT({params})")
        for m in c.methods:  # type: ignore[assignment]  # m reused (MethodDecl) vs iface MethodSig loop above
            # A PRIVATE method is NOT part of the published contract. `.headers`
            # exists so the compiler can validate a call against another module's
            # PUBLIC method signatures and PUBLIC data fields (and, as a bonus,
            # so a developer can read one for discovery). A method no consumer may
            # call satisfies neither purpose — it is implementation detail in an
            # artifact that ships through `public-sync.sh`.
            #
            # This is NOT the INTERNAL case. Bug #24 keeps INTERNAL members listed
            # WITH their marker precisely because the marker is the enforcement
            # signal: a consumer that touches one gets a §17 diagnostic naming the
            # visibility, which it could not get from an absent line. PRIVATE bought
            # no such thing — measured before removing it, a module called the kernel's
            # `PRIVATE METHOD String.matchesAt(...)` and it compiled, linked and RAN.
            # So the line was costing disclosure and buying no enforcement.
            #
            # Consequence, and it is the point: such a call now fails to resolve
            # instead of silently succeeding. Any site that was reaching into a
            # dependency's private surface has to stop.
            if getattr(m, "is_private", False):
                continue
            method_mods = []
            if getattr(m, "is_internal", False):
                method_mods.append("INTERNAL")
            if getattr(m, "is_protected", False):
                method_mods.append("PROTECTED")
            if getattr(m, "is_override", False):
                method_mods.append("OVERRIDE")
            if getattr(m, "is_final", False):
                method_mods.append("FINAL")
            if getattr(m, "is_modify", False):
                method_mods.append("MODIFY")
            # AUTO survives the seam (gh #488 census, 2026-10-25). Without it a
            # consumer read `AUTO METHOD clone() { }` as `METHOD clone()` returning
            # VOID, while the producer's sidecar keyed the synthesized clone as
            # returning the class — so the body was unreachable from every consumer.
            if getattr(m, "is_auto", False):
                method_mods.append("AUTO")
            mod_prefix = " ".join(method_mods) + " " if method_mods else ""
            params = ", ".join(_param_to_str(p) for p in m.params)
            lines.extend(_doc_lines(getattr(m, "doc_comment", ""), "    "))
            lines.extend(_method_generic_lines(m))
            lines.append(
                f"    {mod_prefix}METHOD {m.name}{_method_type_params(m)}"
                f"({params}){_format_returns(m)}"
            )
        lines.append("}")
        lines.append("")
    path.write_text("\n".join(lines))
    set_headers_own_ctx(None)
