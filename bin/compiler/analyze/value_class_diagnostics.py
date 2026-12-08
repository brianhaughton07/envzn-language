# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/value_class_diagnostics.py — VALUE CLASS structural diagnostics
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.value_class_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A `VALUE CLASS` (the third type-kind, 2026-06-24) is a value-semantics class:
#   methods + generics + IMPLEMENTS, but value identity + inline storage. Like a
#   STRUCT/primitive it is an *inheritance leaf* — value layout has no vtable and
#   no base-slicing model — so it may neither `EXTENDS` nor be extended. The
#   parser already rejects combining `VALUE` with `ABSTRACT`/`SINGLETON` and
#   requires it on a `CLASS`; this pass enforces the inheritance-leaf rule (E1132).
#   `IMPLEMENTS` is allowed (verified by the normal interface-conformance pass).
#
#   Mirrors singleton_diagnostics.py; wired into the analyzer pipeline next to it.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.value_class_diagnostics — VALUE CLASS inheritance-leaf rule (E1132)."""

from __future__ import annotations

from compiler.analyze.control_flow_scope import index_for, owned

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common.supertype_edges import class_parent_ref, qualified_edge_name, render_edge

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _owning_interface_hold_of_value(program, st, interface_names, index) -> bool:
    """`Equatable[Vec3] e := v` — an OWNING interface-typed local bound from any
    expression whose type is a VALUE CLASS, not only a CREATE of one (I.K (c)).
    A borrow (`REFERENCE Equatable[Vec3] b =@ v`) reaches the value's own methods
    through its tag and stays legal; an owning hold would box it, which is V2."""
    written = st.type
    if (
        written is None
        or getattr(written, "name", None) not in interface_names
        or st.op == "=@"
        or getattr(written, "is_reference", False)
        or getattr(written, "is_mutable_reference", False)
        or getattr(written, "is_array", False)
        or getattr(written, "fixed_dims", None)
        or st.init is None
    ):
        return False
    from compiler.analyze.resolve_names import resolved_of, resolved_table, table_key
    from compiler.common.type_reading import _unreferenced, is_array_like

    held = _unreferenced(resolved_of(resolved_table(program, index), st.init))
    tables = getattr(program, "symbols", None)
    if held is None or tables is None or is_array_like(held):
        return False
    key = table_key(held, tables)
    decl = tables.lookup_class(key) if key is not None else None
    return bool(decl is not None and getattr(decl, "is_value_class", False))


def diagnose_value_class(program: "Program", src: str = "", index=None) -> None:
    """Enforce the VALUE CLASS structural rules: the inheritance-leaf rule (E1132 —
    a value class may not `EXTENDS` nor be extended), and the V1 no-boxing rule
    (E1133 — a value class may not be stored behind a polymorphic interface-typed
    handle; existential boxing is V2). `IMPLEMENTS` for generic constraints is
    allowed and verified by the normal conformance pass."""
    classes = getattr(program, "classes", []) or []
    by_name = {c.name: c for c in classes}
    value_class_names = {c.name for c in classes if getattr(c, "is_value_class", False)}
    # Interfaces incl. kernel/dep interfaces (Cloneable, Equatable, …) live in the
    # symbol table, not just the local program.interfaces list.
    _tables = getattr(program, "symbols", None)
    interface_names = (
        set(_tables.interfaces.keys())
        if _tables is not None and getattr(_tables, "interfaces", None) is not None
        else {i.name for i in (getattr(program, "interfaces", []) or [])}
    )
    # The module being compiled. A merged module program carries no
    # `module_name` of its own; its symbol tables record it.
    this_module = (
        (_tables.current_module if _tables is not None else "") or program.module_name
    ) or None

    # E1133 — `<interface> x := CREATE <valueClass>()` boxes a value type behind an
    # interface handle. Walk each class's INIT + method bodies for the pattern.
    if value_class_names and interface_names:
        from compiler.common.ast_nodes import CreateExpr

        # Every local in every executable body, read off the shared node index
        # (Phase 7 step 5). `_iter_stmts` named its block fields and missed IF
        # arms, RECOVER and MATCH arms, CONVERSIONS operators and CLEANUP.
        node_index = index_for(program, index, src)
        for st_entry, _owner, _cls in owned(node_index, "VarDecl"):
            st = st_entry.node
            init = st.init  # narrow below so mypy types `init`
            if (
                st.type is not None
                and getattr(st.type, "name", None) in interface_names
                and isinstance(init, CreateExpr)
                and init.class_name in value_class_names
                # `value_class_names` holds THIS module's classes, so a target
                # qualified by this module's own name is one of them (the
                # qualifier is stored apart, Phase 8 step 4); another
                # module's same-named class is not.
                and init.class_namespace in (None, this_module)
            ) or _owning_interface_hold_of_value(program, st, interface_names, node_index):
                if ces._ces:
                    ces._ces.report_fatal(
                        1133, st_entry.source_file or src, getattr(st, "line", 0), 0, at=st
                    )
                raise ValueError(
                    f"`{st.type.name} {getattr(st, 'name', '?')}` holds a VALUE CLASS "
                    f"behind an interface handle — not supported in V1. "
                    f"See ENVZN_CONSTITUTION.md §VALUE CLASS."
                )

    for cls in classes:
        is_value = getattr(cls, "is_value_class", False)
        # Part 1: a VALUE CLASS declaring EXTENDS.
        parent_ref = class_parent_ref(cls)
        if is_value and parent_ref is not None:
            if ces._ces:
                ces._ces.report_fatal(
                    1132, src, getattr(cls, "line", 0), 0, situation="declares_extends", at=cls
                )
            raise ValueError(
                f"VALUE CLASS `{cls.name}` declares `EXTENDS {render_edge(parent_ref)}`, but a "
                f"value class is a leaf of the inheritance tree — it may neither "
                f"inherit nor be inherited. See ENVZN_CONSTITUTION.md §VALUE CLASS."
            )
        # Part 2: any class EXTENDS-ing a VALUE CLASS.
        if parent_ref is not None:
            bare = qualified_edge_name(parent_ref)  # M1: an instance stays whole
            # A parent another module declares is judged too, through the tables.
            parent = by_name.get(bare) or _tables_parent(program, cls)
            if parent is not None and getattr(parent, "is_value_class", False):
                if ces._ces:
                    ces._ces.report_fatal(
                        1132, src, getattr(cls, "line", 0), 0, situation="is_extended", at=cls
                    )
                raise ValueError(
                    f"Class `{cls.name}` declares `EXTENDS {render_edge(parent_ref)}`, but "
                    f"`{bare}` is a VALUE CLASS — value classes are inheritance "
                    f"leaves and may not be inherited. "
                    f"See ENVZN_CONSTITUTION.md §VALUE CLASS."
                )
        # The positive branch (Phase 9 of 11, step 4): no parent, or one this module
        # declares and that is no VALUE CLASS (the leaf case raised above).
        if (
            parent_ref is None
            or by_name.get(qualified_edge_name(parent_ref)) is not None
            or _foreign_parent_is_not(program, cls, "is_value_class")
        ):
            _ledger = getattr(program, "verdict_ledger", None)
            if _ledger is not None and _ledger.has_entry(cls):
                from compiler.analyze.acceptance.obligations import VALUE_CLASS_NOT_INHERITED
                from compiler.analyze.acceptance.proof import vouch

                vouch(program, cls, VALUE_CLASS_NOT_INHERITED, "value_class")


# ── DEAD-CANDIDATE 2026-10-07 — the hand-rolled walker E1133 used before the node index
# (Phase 7 step 5). Replaced by `control_flow_scope.owned`; remove after a clean full-suite run.
# def _iter_stmts(stmts):
#     """Yield every statement in a body, recursing into the common block-bearing
#     attributes so a boxing attempt inside an IF/WHILE/loop/MATCH/TRY is caught."""
#     for s in stmts or []:
#         yield s
#         for attr in ("body", "then_body", "else_body", "finally_body",
#                      "try_body", "do_body", "arms", "cases", "catches"):
#             sub = getattr(s, attr, None)
#             if isinstance(sub, list):
#                 # An arm/case/catch may itself be a node with a `.body`.
#                 if sub and not isinstance(sub[0], str) and hasattr(sub[0], "__dict__") \
#                         and not hasattr(sub[0], "type"):
#                     for arm in sub:
#                         yield from _iter_stmts(getattr(arm, "body", None))
#                 else:
#                     yield from _iter_stmts(sub)
#
# for cls in classes:
#     bodies = [ii.body for ii in
#               (([cls.init] if cls.init is not None else []) + list(getattr(cls, "extra_inits", []) or []))
#               if ii is not None]
#     bodies += [m.body for m in (getattr(cls, "methods", []) or []) if getattr(m, "body", None)]
#     for body in bodies:
#         for st in _iter_stmts(body):
#             if not isinstance(st, VarDecl):
#                 continue


def _tables_parent(program, cls):
    """The class `cls` EXTENDS, found through the symbol tables (any module)."""
    from compiler.common.supertype_edges import parent_declaration

    tables = getattr(program, "symbols", None)
    return parent_declaration(cls, tables) if tables is not None else None


def _foreign_parent_is_not(program, cls, flag: str) -> bool:
    """A parent another module declares, found through the symbol tables, that is not
    `is_value_class` — the positive branch for a parent this module does not hold."""
    parent = _tables_parent(program, cls)
    return parent is not None and not getattr(parent, flag, False)
