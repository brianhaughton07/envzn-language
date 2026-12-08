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
#   A `VALUE CLASS` (the third type-kind) is a value-semantics class:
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
    """Does:    tests whether a local is an OWNING interface-typed hold of a VALUE CLASS value
             (`Equatable[Vec3] e := v`), from any expression, not only a CREATE (I.K (c)).
    When:    diagnose_value_class, for each local in an executable body (E1133).
    Expects: program: the analyzed Program, with `symbols`. st: a VarDecl. interface_names: the
             known interface names. index: the node index.
    Returns: True when the written type is a plain interface type and the initializer's resolved
             type is a VALUE CLASS; False for a borrow (`=@`, REFERENCE), an array, a fixed array,
             no initializer, an unresolved or array-like value, or no symbol tables.
    Mutates: nothing.
    Fails:   returns False whenever the value's class cannot be found.
    Errors:  never.

    A borrow (`REFERENCE Equatable[Vec3] b =@ v`) reaches the value's own methods through its tag
    and stays legal; an owning hold would box it, which is V2.
    """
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
    """Does:    enforces the VALUE CLASS structural rules: the inheritance-leaf rule (a value class
             may not EXTENDS nor be extended) and the V1 no-boxing rule (a value class may not be
             held behind a polymorphic interface-typed handle; existential boxing is V2), then
             vouches VALUE_CLASS_NOT_INHERITED for each class that passes.
    When:    the analyzer pipeline, through the pass pipeline_definition registers with
             ctx.node_index; tests/test_object_shape_proofs.py.
    Expects: program: the analyzed Program. src: the source path. index: the node index, or None to
             build one through index_for.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch, for a class with no parent or a parent
             that is no VALUE CLASS.
    Fails:   the boxing check is skipped when the module has no VALUE CLASS or no interface is
             known; vouching does nothing when no ledger is open or the class has no entry.
    Errors:  E1133 for the first interface-typed local holding a VALUE CLASS; E1132 (situation
             `declares_extends`) for a VALUE CLASS with EXTENDS; E1132 (situation `is_extended`) for
             a class whose parent is a VALUE CLASS, this module's or another's. Each is fatal, so
             the build fails; with no CES engine each is a ValueError instead.

    `IMPLEMENTS` for generic constraints is allowed and verified by the normal conformance pass.
    """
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

        # Every local in every executable body, read off the shared node index,
        # so IF arms, RECOVER and MATCH arms, CONVERSIONS operators and CLEANUP
        # are all reached.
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
                # qualifier is stored apart); another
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
        # The positive branch: no parent, or one this module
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


def _tables_parent(program, cls):
    """Does:    finds the class `cls` EXTENDS through the symbol tables, in any module.
    When:    diagnose_value_class, when the parent is not one of this program's classes;
             _foreign_parent_is_not.
    Expects: program: the analyzed Program. cls: a ClassDecl.
    Returns: the parent's declaration, or None when there are no symbol tables or no parent is
             found.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    from compiler.common.supertype_edges import parent_declaration

    tables = getattr(program, "symbols", None)
    return parent_declaration(cls, tables) if tables is not None else None


def _foreign_parent_is_not(program, cls, flag: str) -> bool:
    """Does:    tests whether `cls` has a parent, found through the symbol tables, that does not
             carry `flag`: the positive branch for a parent this module does not hold.
    When:    diagnose_value_class's vouching step, with flag `is_value_class`.
    Expects: program: the analyzed Program. cls: a ClassDecl. flag: the attribute to test.
    Returns: True when a parent is found and its `flag` is false; False otherwise.
    Mutates: nothing.
    Fails:   returns False when no parent is found.
    Errors:  never.
    """
    parent = _tables_parent(program, cls)
    return parent is not None and not getattr(parent, flag, False)
