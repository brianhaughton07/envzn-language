# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/hidden_class_diagnostics.py — HIDDEN class modifier (V1 #16)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.hidden_class_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A HIDDEN class is a concrete implementation that lives only behind an
#   interface (e.g. ChainedHashDictionary IMPLEMENTS Dictionary[K, V, H]).
#   Its name may appear *only* as the target of CREATE; every other type
#   position is a compile error. This makes "interface + named impls" a
#   first-class language pattern: callers write the interface type and
#   CREATE the impl, and the impl identifier never leaks into call sites.
#
#   Two passes, both gated to `language_version == "2.0"`:
#
#     diagnose_hidden_class_definitions(program)
#       — E1130: a HIDDEN class must IMPLEMENTS an interface or EXTENDS an
#         abstract class (else it is unreachable).
#
#     diagnose_hidden_class_usage(program)
#       — E1131: a HIDDEN class name used as a type — field, param, return
#         (incl. extra-return slots), local VarDecl, template qualifier
#         atom, or GROUP member — is rejected. `CreateExpr.class_name` is a
#         plain string compared against the class table, not a TypeRef, so
#         CREATE targets are naturally exempt (the usage walk only visits
#         declared TypeRefs, never expression bodies).
#
#   The hidden-name set is built from `program.classes` only. Cross-module
#   HIDDEN enforcement (a dep module naming another module's HIDDEN class)
#   is deferred until `.headers` carry the marker — V1 hidden impls are
#   kernel-internal and referenced only via CREATE inside their own module.
# ─────────────────────────────────────────────────────────────────────────────
"""HIDDEN class modifier enforcement (E1130 definition-site, E1131 use-site)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.analyze.control_flow_scope import declared_type_slots, index_for
from compiler.common.supertype_edges import class_parent_ref, class_interface_refs
# DEAD-CANDIDATE 2026-10-07 — used only by the retired statement walk below.
# from compiler.common.ast_nodes import VarDecl, IfStmt, MatchStmt

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


class _MemberSpan:
    """A position carrier for a GROUP member name (#15 spans).

    `GroupDecl.member_spans` records `(line, col)` per member rather than a
    node, and the reporter reads `at=` by `getattr` — so this carries the two
    numbers that exist and leaves the end at zero, which renders as a point.
    """

    __slots__ = ("line", "col", "end_line", "end_col")

    def __init__(self, line: int = 0, col: int = 0) -> None:
        self.line = line
        self.col = col
        self.end_line = 0
        self.end_col = 0


def _report(
    code: int, src: str, line: int, msg: str, *, at=None, detail: str | None = None
) -> None:
    """Route through CES when live; always raise ValueError so the
    pass-unit harness can pluck out the `E<code>` token.

    `at` is the node the diagnostic POINTS AT (#15 spans) — the reporter reads
    its range, so the render carries a column and a caret instead of the bare
    `file:line:0` point this helper produced for both its codes. `detail` is the
    per-site context printed beneath the location: every caller already built a
    precise message and then spent it only on the `ValueError`, so the user was
    shown the static catalog prose ALONE — no offending name, no context, no
    reason.

    Both default to None, so the E1130 definition-site caller is byte-identical
    to before. Only E1131 is migrated here.
    """
    if ces._ces:
        ces._ces.report_fatal(code, src, line, 0, detail=detail, at=at)
    raise ValueError(f"line {line}: E{code} — {msg}")


# ── Definition-site pass (E1130) ─────────────────────────────────────────────


def diagnose_hidden_class_definitions(program: "Program") -> None:
    """E1130 — every HIDDEN class must declare a non-empty IMPLEMENTS or
    EXTENDS. Gated to `language_version == "2.0"`."""
    src = getattr(program, "source_file", "") or ""
    for c in program.classes:
        if not getattr(c, "is_hidden", False):
            continue
        has_impl = bool(class_interface_refs(c))
        has_ext = class_parent_ref(c) is not None
        if not (has_impl or has_ext):
            c_src = getattr(c, "source_file", "") or src
            _report(
                1130,
                c_src,
                getattr(c, "line", 0),
                f"HIDDEN class {c.name!r} must IMPLEMENTS an interface or "
                f"EXTENDS an abstract class — a HIDDEN class is only "
                f"reachable through a parent type.",
            )


# ── Use-site pass (E1131) ────────────────────────────────────────────────────


def diagnose_hidden_class_usage(program: "Program", dep_programs=None, index=None) -> None:
    """E1131 — a HIDDEN class name may not appear as a type. Walks every
    declared TypeRef (fields, params, returns, locals), every template
    qualifier atom, and every GROUP member. Gated to `language_version ==
    "2.0"`. CREATE targets are exempt (not visited).

    The name set spans the DEPENDENCIES, not just this program (2026-09-16).
    Built from `program.classes` alone, the rule held only inside the module
    that declares the class — exactly backwards, since that is the one place
    the author already knows, while every consumer (the population HIDDEN
    exists to protect) could name the class as a type freely. Five kernel
    dictionaries are HIDDEN and not one of them was enforced outside the
    kernel. Pairs with driver/headers_writer.py's HIDDEN marker in the exported
    headers: without that the dep programs parse back as plain `CLASS` and
    this set is still empty for them.
    """
    hidden_names = {c.name for c in program.classes if getattr(c, "is_hidden", False)}
    for _dep in (dep_programs or {}).values():
        hidden_names.update(
            c.name for c in (getattr(_dep, "classes", []) or []) if getattr(c, "is_hidden", False)
        )
    if not hidden_names:
        return
    src = getattr(program, "source_file", "") or ""

    # Declared TypeRefs: fields, INIT/method signatures + bodies.
    # Every declaration-position TypeRef, read off the shared node index
    # (Phase 7 step 5) — the same slots the authoritative E2103 reads. The walk
    # this replaces followed fields, INIT/method signatures and a hand-picked
    # list of statement fields, so a HIDDEN name spelled in a RECOVER arm, a
    # MATCH `NONE`/`DEFAULT` body, a CONVERSIONS operator, CLEANUP, an interface
    # signature or a multi-assign slot was never seen.
    index = index_for(program, index, src)
    for entry, t, line in declared_type_slots(index):
        _check_type(t, line, entry.source_file or src, hidden_names, _slot_context(entry))

    for c in program.classes:
        _check_qualifier(
            getattr(c, "qualifier", None),
            getattr(c, "source_file", "") or src,
            hidden_names,
            f"qualifier of class {c.name}",
        )
    for iface in getattr(program, "interfaces", []) or []:
        _check_qualifier(
            getattr(iface, "qualifier", None),
            getattr(iface, "source_file", "") or src,
            hidden_names,
            f"qualifier of interface {iface.name}",
        )

    # GROUP members — concrete type names enumerated by a GROUP.
    for g in getattr(program, "groups", []) or []:
        _mspans = list(getattr(g, "member_spans", None) or [])
        for _i, member in enumerate(g.qualified_members):  # as written: a lookup key
            if member in hidden_names:
                why = (
                    f"HIDDEN class {member!r} may not be a member of GROUP "
                    f"{g.name!r} — a HIDDEN name appears only in CREATE."
                )
                # `GroupDecl.member_spans` is parallel to `members` BY INDEX
                # and holds each member NAME's own (line, col) — so the caret
                # sits on the offending member rather than on the GROUP header.
                # It is a `(line, col)` pair with no end, so this renders as a
                # point at the right column; the declaration is the fallback
                # when the list is absent (a headers-parsed or synthesised
                # GroupDecl carries none).
                _at: object = g
                _line = getattr(g, "line", 0)
                if _i < len(_mspans):
                    _ml, _mc = _mspans[_i]
                    _at = _MemberSpan(line=_ml, col=_mc)
                    _line = _ml
                _report(1131, getattr(g, "source_file", "") or src, _line, why, at=_at, detail=why)


def _slot_context(entry) -> str:
    """How E1131 names the declaration slot a HIDDEN name was written in."""
    node, decl = entry.node, entry.nearest_declaration
    owner = getattr(decl, "name", None) or type(decl).__name__.replace("Decl", "")
    if entry.kind == "FieldDecl":
        return f"field '.{node.name}' in {owner}"
    if entry.kind == "Param":
        holder = getattr(entry.parent, "name", None) or type(entry.parent).__name__
        if entry.field_name == "extra_returns":
            return f"return slot '{node.name}' of {owner}.{holder}"
        return f"param '{node.name}' of {owner}.{holder}"
    if entry.kind in ("VarDecl", "MultiAssignStmt"):
        return f"local in {owner}"
    return f"return type of {owner}.{getattr(node, 'name', None) or 'OPERATOR'}"


def _check_type(t, line: int, src: str, hidden_names: set, context: str) -> None:
    """Fire E1131 if `t` (or any nested type-arg) names a HIDDEN class."""
    if t is None:
        return
    name = getattr(t, "name", "")
    if name in hidden_names:
        why = (
            f"HIDDEN class {name!r} may not be used as a type ({context}). "
            f"Declare the interface it implements and CREATE the "
            f"implementation at the assignment site."
        )
        # #15 spans — point at the TYPE REFERENCE, not at the declaration that
        # contains it. `line` here rides the field / param / method one level
        # out, so a nested type-arg (`Array[ChainedHashDictionary[...]]`, which
        # this function recurses into) reported the OUTER line with no column.
        # The TypeRef carries its own full range.
        _report(1131, src, getattr(t, "line", 0) or line, why, at=t, detail=why)
    for p in getattr(t, "params", None) or []:
        _check_type(p, line, src, hidden_names, context)


def _check_qualifier(q, src: str, hidden_names: set, context: str) -> None:
    """Fire E1131 if any atom name in a template qualifier is HIDDEN."""
    if q is None:
        return
    for tc in getattr(q, "constraints", None) or []:
        for alt in getattr(tc, "alternatives", None) or []:
            for atom in getattr(alt, "atoms", None) or []:
                if getattr(atom, "name", "") in hidden_names:
                    why = (
                        f"HIDDEN class {atom.name!r} may not appear as a "
                        f"template qualifier atom ({context})."
                    )
                    # `ConstraintAtom` carries `line`/`col` but no end, so this
                    # renders as a POINT at the right column rather than a range
                    # — better than the column 0 it reported before, and as far
                    # as the node can currently take it. Giving the atom an
                    # extent means adding `end_line`/`end_col` to it and
                    # stamping them at its three construction sites.
                    _report(1131, src, getattr(atom, "line", 0), why, at=atom, detail=why)


# ── DEAD-CANDIDATE 2026-10-07 — the hand-rolled walker E1131 used before the node
# index (Phase 7 step 5): the per-class field/INIT/method loop and its statement walk.
# Replaced by `control_flow_scope.declared_type_slots`; remove after a clean full-suite run.
# for c in program.classes:
#     c_src = getattr(c, "source_file", "") or src
#     for f in (getattr(c, "fields", []) or []):
#         _check_type(f.type, getattr(f, "line", 0), c_src, hidden_names,
#                     f"field '.{f.name}' in class {c.name}")
#     all_inits = ([c.init] if c.init is not None else []) + list(
#         getattr(c, "extra_inits", []) or [])
#     for init in all_inits:
#         _walk_signature(init, c.name, "INIT", c_src, hidden_names)
#         _walk_body(init.body or [], c.name, c_src, hidden_names)
#     for m in c.methods:
#         _walk_signature(m, c.name, m.name, c_src, hidden_names)
#         _walk_body(m.body or [], c.name, c_src, hidden_names)
#
# # Template qualifier atoms (class + interface qualifiers).
#
# def _walk_signature(m, class_name: str, label: str, src: str,
#                     hidden_names: set) -> None:
#     for p in (getattr(m, "params", []) or []):
#         _check_type(p.type, getattr(p, "line", 0) or getattr(m, "line", 0),
#                     src, hidden_names,
#                     f"param '{p.name}' of {class_name}.{label}")
#     rt = getattr(m, "return_type", None)
#     if rt is not None:
#         _check_type(rt, getattr(m, "line", 0), src, hidden_names,
#                     f"return type of {class_name}.{label}")
#     for er in (getattr(m, "extra_returns", []) or []):
#         _check_type(er.type, getattr(m, "line", 0), src, hidden_names,
#                     f"return slot '{er.name}' of {class_name}.{label}")
#
#
# def _walk_body(stmts, class_name: str, src: str, hidden_names: set) -> None:
#     if not stmts:
#         return
#     for s in stmts:
#         _walk_stmt(s, class_name, src, hidden_names)
#
#
# def _walk_stmt(s, class_name: str, src: str, hidden_names: set) -> None:
#     if isinstance(s, VarDecl):
#         _check_type(s.type, getattr(s, "line", 0), src, hidden_names,
#                     f"local '{s.name}' in class {class_name}")
#     for attr in ("body", "then_body", "else_body", "stmts", "block",
#                  "try_body", "finally_body"):
#         v = getattr(s, attr, None)
#         if isinstance(v, list):
#             _walk_body(v, class_name, src, hidden_names)
#     if isinstance(s, IfStmt):
#         if s.if_clause is not None:
#             _walk_body(s.if_clause.body or [], class_name, src, hidden_names)
#         for ec in (s.elif_clauses or []):
#             _walk_body(ec.body or [], class_name, src, hidden_names)
#         if s.else_body:
#             _walk_body(s.else_body, class_name, src, hidden_names)
#     if isinstance(s, MatchStmt):
#         for arm in (getattr(s, "when_clauses", None) or []):
#             body = getattr(arm, "body", None)
#             if isinstance(body, list):
#                 _walk_body(body, class_name, src, hidden_names)
