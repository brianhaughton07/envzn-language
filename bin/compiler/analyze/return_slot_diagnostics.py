# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/return_slot_diagnostics.py — named-return-slot usage check
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.return_slot_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Warns (W2067) when a method declares a named return slot but never
#   references it in the body — typically because the body shadows the
#   slot with a same-named local (`V v, STATUS s := ...; RETURN (v, s)`),
#   leaving the slot's pre-decl as dead code in the emitted C++. The fix
#   is on the dev: drop the shadowing local OR rename the slot in the
#   RETURNS clause.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Codes fired: W2067 (info-level warning; compilation continues).
#
#   Per class, walks each non-AUTO, non-pipe-XOR method:
#     - Collect declared slot names: `return_name` + every
#       `extra_returns[*].name`.
#     - Walk the body recursively to build two sets — `referenced` (names
#       that appear as a VarRef read or as the LHS of an AssignStmt write
#       to an existing local) and `body_declared` (names introduced as a
#       NEW body-local via VarDecl or as a fresh slot in MultiAssignStmt).
#     - A slot is "really referenced" iff it appears in `referenced` AND
#       is NOT in `body_declared` (a body-local redeclaration shadows the
#       slot's pre-decl).
#     - Report W2067 for every declared slot that isn't really referenced.
#
#   Pipe-XOR methods (`return_is_pipe == True`) are skipped entirely —
#   leaving most slots unreferenced is the spec'd default-on-emit
#   behaviour for the pipe-failure side. AUTO methods are skipped — their
#   bodies are compiler-synthesised and don't touch user-declared slot
#   names.
#
#   The walker uses the dataclass-fields recursion fallback so it descends
#   into arbitrary AST node shapes without per-class case lists. Special
#   cases for `MultiAssignStmt` and `AssignStmt` correctly distinguish
#   declarations from reads.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_return_slots(program)                     — public entry
#   _check_method(class_name, m)                       — per-method check
#   _collect_names(body)                               — referenced / declared
# ─────────────────────────────────────────────────────────────────────────────
"""Return-slot usage diagnostics.

A method that declares a named return slot — `METHOD foo() RETURNS
(V value, STATUS status)` — names `value` and `status` as part of
the method's contract. The body MUST reference each declared slot
(read or write); the compiler will not silently emit an unused
declaration. This flags the developer pattern where a body
shadows the slots with locals (`V v, STATUS s := ...; RETURN (v, s)`)
and ignores the named slots entirely — that yields dead pre-decls in
the emitted C++ and obscures the contract. The fix is on the
developer: either use the slot name directly, or rename the slot in
the RETURNS clause to match the body's local.

Warns W2067; compilation continues. AUTO methods are skipped (their body is compiler-
synthesised and doesn't reference user-declared slot names).
"""

from __future__ import annotations

from dataclasses import fields as dc_fields, is_dataclass
from typing import TYPE_CHECKING

from compiler.common import template_names
from compiler.analyze.control_flow_scope import executable_bodies, index_for
from compiler.common import ces
from compiler.common.ast_nodes import AssignStmt, MultiAssignStmt, VarDecl, VarRef

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_return_slots(program: "Program", index=None) -> None:
    """Does:    warns, W2067, for each declared return slot a METHOD or CONVERSIONS operator body
             never really references. The single-return slot is `m.return_name` (when non-empty); a
             multi-return adds every `m.extra_returns[*].name`.
    When:    the analyzer pipeline's return-slot pass (pipeline_definition).
    Expects: program: the analyzed Program. index: the shared node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   skips AUTO methods (their body is compiler-synthesised and names no slot) and pipe-XOR
             methods (return_is_pipe), whose unreferenced slot is the spec'd default-on-emit
             behaviour, not a code smell. Reports nothing when no CES engine is active.
    Errors:  W2067 per unreferenced slot, a warning, naming the slot so two slots of one method read
             apart. Compilation continues; the message's docstring in common/diagnostic_messages.py
             gives the demotion rationale (pipe-XOR returns intentionally leave most slots
             unreferenced).
    """
    src = getattr(program, "source_file", "") or ""
    # METHODs and CONVERSIONS operators — the bodies with return slots; the
    # operators were never checked (Phase 7 of 11, step 12).
    index = index_for(program, index, src)
    for m, cls, _body in executable_bodies(index):
        if type(m).__name__ not in ("MethodDecl", "ConversionOp"):
            continue
        # Per-class source so module-mode warnings point at the actual .ev
        # file (the merged program.source_file is empty in module builds).
        c_src = getattr(cls, "source_file", "") or src
        if getattr(m, "is_auto", False):
            continue
        if getattr(m, "return_is_pipe", False):
            continue
        for class_name, method_name, slot_name, line in _check_method(cls.name, m):
            # Name the slot: a method with two unreferenced slots used to
            # print two identical warnings at the same line.
            if ces._ces:
                ces._ces.report_warning(
                    2067,
                    c_src,
                    line or 0,
                    0,
                    detail=f"slot `{slot_name}` of {template_names.shown(class_name)}.{method_name}",
                )


def _check_method(class_name: str, m) -> list[tuple[str, str, str, int]]:
    """Does:    lists the declared return slots of one body that are not really referenced in it.
    When:    diagnose_return_slots, once per METHOD or CONVERSIONS operator.
    Expects: class_name: the owning class's name. m: the MethodDecl or ConversionOp.
    Returns: one `(class_name, method_name, slot_name, line)` tuple per slot that the body never
             reads or single-assigns, or that a body-local of the same name shadows; `line` is the
             first body statement that has one, else 0, and an operator is named `OPERATOR <kind>`.
             Empty when no slot is declared.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    declared: list[str] = []
    primary = getattr(m, "return_name", "") or ""
    if primary:
        declared.append(primary)
    for p in getattr(m, "extra_returns", None) or []:
        slot = getattr(p, "name", "") or ""
        if slot:
            declared.append(slot)
    if not declared:
        return []
    body = getattr(m, "body", None) or []
    referenced, body_declared = _collect_names(body)
    line = 0
    for stmt in body:
        ln = getattr(stmt, "line", 0)
        if ln:
            line = ln
            break
    # A slot is "really referenced" iff (a) it appears as a read or
    # single-assign write in the body AND (b) the body does not
    # redeclare a local with the same name (which would shadow the
    # slot's pre-decl, leaving the slot dead).
    # A CONVERSIONS operator has no name; it is named by its kind.
    name = getattr(m, "name", None) or f"OPERATOR {getattr(m, 'kind', '')}".strip()
    return [
        (class_name, name, slot, line)
        for slot in declared
        if slot not in referenced or slot in body_declared
    ]


def _collect_names(body) -> tuple[set[str], set[str]]:
    """Does:    walks a method body for the names it references and the names it declares as new
             locals.
    When:    _check_method.
    Expects: body: the method's statement list.
    Returns: `(referenced, body_declared)`. `referenced`: every name that appears as a `VarRef`
             (read), as the LHS of an `AssignStmt` (a single-assign write to an existing local), or
             as a pre-declared name of a `MultiAssignStmt`. `body_declared`: every name introduced
             as a NEW body-local by a `VarDecl` or `MultiAssignStmt`, which shadows any same-named
             return slot.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A slot is "really referenced" iff it is in `referenced` AND not
    in `body_declared` — declaring a body-local with the slot's name
    shadows the slot's pre-decl, leaving the slot dead.
    """
    referenced: set[str] = set()
    body_declared: set[str] = set()

    def visit(node) -> None:
        """Does:    records the names one node and its children reference or declare.
        When:    _collect_names, on each body statement, and recursively on itself.
        Expects: node: an AST node, a list or tuple of them, a scalar, or None.
        Returns: nothing.
        Mutates: the enclosing `referenced` and `body_declared` sets.
        Fails:   does nothing for None, a scalar, or a value that is not a dataclass.
        Errors:  never.
        """
        if isinstance(node, VarRef):
            referenced.add(node.name)
            return
        if isinstance(node, AssignStmt):
            referenced.add(node.name)
            visit(node.expr)
            visit(node.chain)
            return
        if isinstance(node, VarDecl):
            body_declared.add(node.name)
            visit(node.type)
            for f in dc_fields(node):
                if f.name not in ("name", "type"):
                    visit(getattr(node, f.name))
            return
        if isinstance(node, MultiAssignStmt):
            # `first_is_existing=True` → first_name is pre-declared (slot
            # or prior local), so it's a reference, not a new declaration.
            # Extras with no per-slot types are pre-declared too (existing
            # same-type form per parse_vardecl docs).
            if getattr(node, "first_is_existing", False):
                referenced.add(node.first_name)
            else:
                body_declared.add(node.first_name)
            extra_types = getattr(node, "extra_types", None) or []
            for i, extra in enumerate(node.extra_names):
                if i < len(extra_types):
                    body_declared.add(extra)
                else:
                    referenced.add(extra)
            visit(node.first_type)
            visit(node.rhs)
            for f in dc_fields(node):
                if f.name not in ("first_name", "extra_names", "first_type", "rhs"):
                    visit(getattr(node, f.name))
            return
        if node is None or isinstance(node, (str, int, float, bool)):
            return
        if isinstance(node, (list, tuple)):
            for item in node:
                visit(item)
            return
        if is_dataclass(node):
            for f in dc_fields(node):
                visit(getattr(node, f.name))

    for stmt in body:
        visit(stmt)
    return referenced, body_declared
