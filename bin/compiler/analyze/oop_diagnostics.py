# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/oop_diagnostics.py — class-table OOP correctness checks
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.oop_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   CES gate cohort C2 — analyzer-side OOP rules that need the symbol
#   tables built by `compiler.analyze.symbols`. Each check reports a fatal
#   CES error; with no CES engine it raises `ValueError(f"... E{code} ...")`
#   so `tests/harness.py` can extract the code via `_CODE_RE` for pass-unit
#   testing.
#
# ── Codes wired ──────────────────────────────────────────────────────────────
#   E6007  Cannot extend a FINAL CLASS.
#          Fires at every ClassDecl whose `extends` resolves to a class
#          marked `is_final=True` in `program.symbols.classes`.
#   E6011  Subclass INIT must call SUPER() before any other statements.
#          Fires at every ClassDecl with an `extends` whose parent
#          (resolved via `symbols.classes`) has an INIT that takes
#          one or more parameters, AND whose own INIT body's first
#          statement is not a `SuperInitStmt`. Kernel base classes
#          (e.g. `Error` — no auto-init args) are skipped because the
#          parent class table records `init=None` or zero-param INIT.
#   E6029  Cannot instantiate an ABSTRACT CLASS — only concrete
#          subclasses can be created. Fires at every `CreateExpr`
#          whose `class_name` resolves to a class marked
#          `is_abstract=True` in `program.symbols.classes`.
#   E6020  Class declares IMPLEMENTS but does not implement all
#          interface methods. Fires at every ClassDecl whose
#          `implements` lists an interface (resolved via
#          `symbols.interfaces`) whose method names are not all
#          present in the class's own `methods` list. Built-in
#          marker interfaces (`Cloneable`, `Hashable`, `Equatable`,
#          `Comparable`, `TaskStarter`) are gated by their
#          dedicated cascades and skipped here.
#   E6035  INTERFACE may only EXTENDS another INTERFACE — not a
#          CLASS or GROUP. Fires at every InterfaceDecl whose
#          `extends` resolves to a name that's in
#          `symbols.classes` or `symbols.groups` rather than
#          `symbols.interfaces`.
#   E6006  Abstract method not implemented in concrete subclass.
#          Fires at every concrete (non-abstract) ClassDecl whose
#          inherited ABSTRACT methods (walking the EXTENDS chain
#          through `symbols.classes`) are not all overridden in
#          the subclass's own `methods` list.
#   E6003  STRUCT fields must be primitive / String / enum — object
#          (class) types are not allowed. Fires at every StructDecl
#          whose fields reference a name in `symbols.classes`
#          (class) or `symbols.interfaces` (interface). Recursive
#          STRUCT-of-STRUCT is allowed.
#   E6026  Class field name conflicts with an inherited field name.
#          Fires when a subclass declares a field whose name appears
#          on any ancestor in the EXTENDS chain (resolved via
#          `symbols.classes`). The clash makes member access
#          ambiguous between own and inherited storage.
#
#   Also wired (see `diagnose_oop`'s Errors line): E7010, E6092 (IMPLEMENTS
#   type arguments), E6094 / E6097 / E6099 / E6105 (a slot's MODIFY mode,
#   param modes and access), E2170 (operator operand by REFERENCE), E6073 /
#   E6074 / E6075 (ABSTRACT placement), E6022 + warning W7020 (OVERRIDE
#   keyword), E6091 (interface EXTENDS conflicts) and E6070 (CREATE).
#
# ── Detection-site layout ────────────────────────────────────────────────────
#   `diagnose_oop(program)` is the single public entry. It walks
#   every ClassDecl, InterfaceDecl and StructDecl for the class-table
#   rules, and every CREATE read off the shared node index
#   for E6029 / E6070. `program.symbols.classes` is required — when missing,
#   the pass is a no-op (single-file harness mode without a symbol
#   pass attached).
#
#   Per-class recovery: each class walk is wrapped
#   in try/except RecoverableError so one bad class doesn't hide
#   errors in sibling classes. The diagnostic was already printed at
#   its origin; we continue silently.
# ─────────────────────────────────────────────────────────────────────────────
"""OOP class-table diagnostics (E6007 / E6011 / E6029 and the rest listed above).

CES gate cohort C2. Consumes `program.symbols.classes` (built by
`compiler.analyze.symbols.build_symbol_tables`) and walks `program.classes`
to fire class-shape correctness checks.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, NamedTuple

from compiler.common import ces
from compiler.common import template_names
from compiler.analyze.templates import uses as template_uses
from compiler.common import primitives
from compiler.analyze.control_flow_scope import index_for
from compiler.analyze.type_hierarchy import build_type_hierarchy
from compiler.common.ast_nodes import (
    SuperInitStmt,
    CreateExpr,
    TypeRef,
)
from compiler.common.supertype_edges import (
    class_parent_ref,
    class_interface_refs,
    interface_names,
    qualified_edge_name,
    parent_refs,
    render_edge,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program, ClassDecl


def diagnose_oop(program: "Program", index=None) -> None:
    """Does:    runs the cohort C2 OOP class-table diagnostics: per class, the EXTENDS, IMPLEMENTS,
             slot, operator, abstract-class, field and OVERRIDE rules; per interface, its EXTENDS
             rules; per STRUCT, its field types; and per CREATE or PANIC, whether its class can be
             built.
    When:    the analyzer pipeline's OOP pass (pipeline_definition);
             tests/test_cohort_c2_oop_class_table.py and other tests.
    Expects: program: the analyzed Program, with its symbol tables. index: the shared node index, or
             None to build one.
    Returns: nothing.
    Mutates: records the positive-branch proofs: OPERATOR_OPERAND_BY_REFERENCE, the slot rules
             (_vouch_slot_rules), EXTENDS_INTERFACES_ONLY and STRUCT_FIELDS_PLAIN.
    Fails:   does nothing when the symbol tables are missing, or hold neither a class nor an
             interface. A RecoverableError from one class, interface or STRUCT is caught so a bad
             one does not hide errors in its siblings; a CREATE's error stops
             only the rest of its body.
    Errors:  none of its own; the fatal diagnostics of each check (E6007, E6011, E6020, E7010,
             E6092, E6094, E6099, E6105, E6097, E2170, E6073, E6074, E6075, E6006, E6026, E6022,
             E6035, E6091, E6003, E6029, E6070) and the W7020 warning propagate. With no CES engine,
             the first raises ValueError.
    """
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    classes_by_name = tables.classes
    interfaces_by_name = getattr(tables, "interfaces", {}) or {}
    groups_by_name = getattr(tables, "groups", {}) or {}
    h = tables.hierarchy or build_type_hierarchy(tables)  # the owned type hierarchy
    if not classes_by_name and not interfaces_by_name:
        return
    from compiler.common.ces import RecoverableError

    for c in program.classes:
        try:
            _check_extends_final(c, h)
            _check_subclass_super(c, h, classes_by_name)
            _check_implements_completeness(c, interfaces_by_name, classes_by_name)
            _check_modify_mode_matches(
                c, interfaces_by_name, classes_by_name, h
            )  # E6094 — MODIFY mode must match the slot
            _check_access_matches(
                c, interfaces_by_name, classes_by_name, h
            )  # E6099 / E6105 — a slot's access is not narrowed
            _check_param_modes_match(
                c, interfaces_by_name, classes_by_name, h
            )  # E6097 — param modes must match the slot
            _check_operator_operand_reference(
                c, interfaces_by_name, classes_by_name
            )  # E2170 — handle-class operator reads by REFERENCE
            _vouch_operator_operands(program, c)
            _check_abstract_class_has_abstract_method(
                c
            )  # E6073 — ABSTRACT CLASS needs >=1 ABSTRACT METHOD
            _check_abstract_method_placement(c)  # E6074 — ABSTRACT METHOD only in an ABSTRACT CLASS
            _check_abstract_not_generic(c)  # E6075 — no generic ABSTRACT CLASS
            # E6006 — a concrete subclass must implement every inherited
            # ABSTRACT METHOD. Live since the `ABSTRACT METHOD` decl form
            # landed (parser sets MethodDecl.is_abstract).
            _check_abstract_methods_implemented(c, classes_by_name, h)
            _check_duplicate_inherited_field(c, classes_by_name, h)
            # E7020 (warn) + E6022 (error) — the OVERRIDE-keyword contract.
            _check_override_keyword_hygiene(c, classes_by_name, interfaces_by_name, h)
            _vouch_slot_rules(program, c, interfaces_by_name, h)
        except RecoverableError:
            pass
    # E6035 — interface extends a non-interface.
    for i in getattr(program, "interfaces", []) or []:
        try:
            if _check_interface_extends(i, classes_by_name, interfaces_by_name, groups_by_name):
                _vouch_extends_interfaces(program, i)
        except RecoverableError:
            pass
    # E6003 — STRUCT fields must be primitive / String / enum. A STRUCT nested in a
    # class (`nested_decls`) is a STRUCT too.
    nested = [
        d
        for c in program.classes
        for d in (getattr(c, "nested_decls", None) or [])
        if type(d).__name__ == "StructDecl"
    ]
    for s in [*(getattr(program, "structs", []) or []), *nested]:
        try:
            _check_struct_field_types(s, classes_by_name, interfaces_by_name)
            _vouch_struct_plain(program, s)
        except RecoverableError:
            pass
    # E6029 / E6070 — every CREATE in the program, read off the shared node
    # index. A walk through a list of statement and expression fields would
    # visit only METHOD and INIT bodies, so a CREATE in
    # a CONVERSIONS operator, CLEANUP, a lambda, a VALUE MATCH arm or most
    # expression positions was never asked whether its class can be built. One
    # report per body, as before: a fatal stops the rest of that body.
    stopped: list = []
    # A PANIC builds its error as a CREATE does, so its class is asked the same question.
    node_index = index_for(program, index, getattr(program, "source_file", "") or "")
    for entry in [*node_index.nodes_of_kind("CreateExpr"), *node_index.nodes_of_kind("PanicStmt")]:
        holder = entry.nearest_declaration
        if any(h is holder for h in stopped):
            continue
        try:
            _check_create_abstract(
                entry.node, classes_by_name, entry.source_file, tables.current_module
            )
        except RecoverableError:
            stopped.append(holder)


# ── E6007 — extend FINAL ─────────────────────────────────────────────


def _check_extends_final(c: "ClassDecl", h) -> None:
    """Does:    rejects `EXTENDS Parent` where Parent is marked FINAL: final classes are leaf-only
             by design.
    When:    diagnose_oop, per class.
    Expects: c: the ClassDecl. h: the type hierarchy.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a class with no parent, a primitive or its backing value class
             (`Number`, `Complex`, `Decimal128`: E6089's, the more specific diagnosis),
             or a parent the hierarchy cannot resolve (cross-module).
    Errors:  E6007 at the parent name, fatal, so the build fails. With no CES engine, a ValueError.
    """
    parent_ref = class_parent_ref(c)
    if parent_ref is None:
        return
    # A PRIMITIVE or its backing value class is E6089's, not this check's.
    # `String`, `Number`, `Complex` and `Decimal128` are all declared FINAL in
    # the kernel, so this fired first and said "cannot extend a FINAL CLASS" —
    # true, but it names the wrong property: the base is not merely final, it
    # is not a class the developer may name at all. The specific diagnosis
    # wins.
    if primitives.is_builtin_type_name(qualified_edge_name(parent_ref)) or qualified_edge_name(
        parent_ref
    ) in ("Number", "Complex", "Decimal128"):
        return
    parent = h.parent_class_decl(c.name)
    if parent is None:
        return  # cross-module / unresolved — skip
    if not getattr(parent, "is_final", False):
        return
    if ces._ces:
        # SPANS PROTOCOL: the subject is the PARENT NAME, and
        # `ClassDecl.extends_ref` carries its token span.
        # Reported `line, 0` with no node before that, so the caret was absent
        # and the column wrong; the ClassDecl's own span is no better, since it
        # covers the entire class body.
        _at = parent_ref
        ces._ces.report_fatal(
            6007,
            (getattr(_at, "source_file", "") if _at is not None else "")
            or getattr(c, "source_file", "")
            or "",
            (getattr(_at, "line", 0) if _at is not None else 0) or getattr(c, "line", 0) or 0,
            (getattr(_at, "col", 0) or 0) if _at is not None else 0,
            detail=f"`{_render_supertype(parent_ref)}` is declared FINAL — a FINAL class is "
            f"leaf-only and cannot be extended",
            at=_at,
        )
    raise ValueError(
        f"[E6007] Class `{c.name}` cannot extend "
        f"`{_render_supertype(parent_ref)}` — "
        f"`{_render_supertype(parent_ref)}` is declared FINAL."
    )


# ── E6011 — subclass INIT missing SUPER ──────────────────────────────


def _check_subclass_super(c: "ClassDecl", h, classes_by_name=None) -> None:
    """Does:    requires every INIT of a subclass to begin with `SUPER(...)` when every INIT of its
             parent class takes arguments.
    When:    diagnose_oop, per class.
    Expects: c: the ClassDecl. h: the type hierarchy. classes_by_name: the symbol tables' classes,
             for a parent in another module, or None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a class with no parent, a parent that does not resolve (silence on
             uncertainty), or a parent with no INIT or with one INIT taking no argument: the
             implicit call is then `SUPER()` (I.K.v(b)).
    Errors:  E6011 at the first INIT that does not begin with SUPER, fatal, so the build fails. With
             no CES engine, a ValueError.

    Kernel base classes with implicit / zero-parameter INITs (e.g. `Error` with the no-arg default)
    are skipped automatically, and omitting SUPER is the canonical pattern (memory:
    `feedback_no_copy_constructors`, `bin/tests/test_passes.py` Error-subclass tests).
    """
    parent_ref = class_parent_ref(c)
    if parent_ref is None:
        return
    parent = h.parent_class_decl(c.name)
    if parent is None:
        # A parent in another module: without this lookup it would be skipped,
        # leaving clang's missing default constructor as the only check.
        # The dependency's class is in the symbol table, as SUPER's resolution
        # finds it (`_resolve_super_init`).
        table = classes_by_name or {}
        ns = getattr(parent_ref, "namespace", None)
        parent = (
            table.declared_by(parent_ref.name, ns) if ns and hasattr(table, "declared_by") else None
        ) or table.get(parent_ref.name)
        if parent is None:
            return  # unresolvable — silence on uncertainty
    # SUPER may be left out only when SOME parent INIT takes no argument (or
    # there is none): the implicit call is `SUPER()` (I.K.v(b)). Every INIT
    # counts, not only the first one declared.
    parent_inits = [
        i
        for i in (
            [getattr(parent, "init", None)] + list(getattr(parent, "extra_inits", None) or [])
        )
        if i is not None
    ]
    if not parent_inits or any(not (getattr(i, "params", None) or []) for i in parent_inits):
        return
    parent_params = getattr(parent_inits[0], "params", []) or []
    # Walk every INIT of this subclass; each must call SUPER first.
    all_inits = []
    if c.init is not None:
        all_inits.append(c.init)
    all_inits.extend(getattr(c, "extra_inits", []) or [])
    for ii in all_inits:
        body = getattr(ii, "body", None) or []
        first = body[0] if body else None
        if isinstance(first, SuperInitStmt):
            continue
        if ces._ces:
            ces._ces.report_fatal(
                6011,
                getattr(c, "source_file", "") or "",
                getattr(ii, "line", 0) or 0,
                getattr(ii, "col", 0) or 0,
                detail=f"every INIT of `{_render_supertype(parent_ref)}` takes "
                f"arguments, so `{c.name}`'s INIT must begin with SUPER(...)",
                at=ii,
            )
        raise ValueError(
            f"[E6011] Subclass `{c.name}` INIT must call "
            f"`SUPER(...)` as its first statement — parent class "
            f"`{_render_supertype(parent_ref)}` declares an INIT with "
            f"{len(parent_params)} parameter(s)."
        )


# ── E6020 — IMPLEMENTS missing methods ───────────────────────────────


def _split_supertype(raw: str) -> tuple[str, list[str]]:
    """Does:    splits a fused supertype spelling into its head and top-level arguments:
             `Comparable<DateTime>` / `Comparable[T]` / `Comparable OF K` -> `("Comparable",
             ["DateTime"])`.
    When:    _ref_from_fused only: the fallback for a decl that carries the fused
             string but no edge `TypeRef`s.
    Expects: raw: the fused spelling, or None.
    Returns: `(head, arguments)`; the stripped input and no arguments when it does not match the
             pattern.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The parser normalises the `OF` form into the angle form
    (`decl_method.py:_consume_parent_generic_args`), so the angle branch is the live one — the other
    two are accepted because this string is also read back from `ENVZN.headers`, which writes the
    bracket form (`INTERFACE Comparable[T]`).
    """
    raw = (raw or "").strip()
    m = re.match(r"^([A-Za-z_][\w:]*)\s*(?:<(.*)>|\[(.*)\]|\s+OF\s+(.*))?$", raw)
    if not m:
        return raw, []
    tail = m.group(2) or m.group(3) or m.group(4) or ""
    return m.group(1), _split_top_level(tail)


def _split_top_level(tail: str) -> list:
    """Does:    splits a type-argument list on TOP-LEVEL commas only.
    When:    _split_supertype.
    Expects: tail: the text between a supertype's brackets.
    Returns: the arguments, stripped; empties dropped.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A type argument may itself be parameterised
    (`Equatable<Dictionary<K, V, H>>`), so a plain `tail.split(",")` tears the
    nested list apart — it returns `['Dictionary<K', 'V', 'H>']`, three
    arguments where there is one, and the substitution then compared a method
    parameter against the fragment `Dictionary<K`.
    """
    out: list = []
    depth = 0
    cur: list = []
    for ch in tail:
        if ch in "<[":
            depth += 1
        elif ch in ">]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    last = "".join(cur).strip()
    if last:
        out.append(last)
    return [a for a in out if a]


def _ref_from_fused(raw: str) -> TypeRef:
    """Does:    builds the `TypeRef` tree the parser builds for a fused supertype spelling
             (`Comparable<Node<K, V>>`): `name` the head, `params` the arguments, nested.
    When:    _render_supertype, for a string; recursively on itself.
    Expects: raw: the fused spelling.
    Returns: the TypeRef. The head keeps a `mod::` qualifier in `name`, as the parser's edge refs
             do, so `_head` reads both the same way.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    FALLBACK ONLY: a decl built outside `parse_class` / `parse_interface` (synthesis, tests) has the
    string and no refs.
    """
    base, args = _split_supertype(raw)
    return TypeRef(base, params=[_ref_from_fused(a) for a in args])


def _supertype_refs(decl, which: str) -> list:
    """Does:    lists the IMPLEMENTS (`which="implements"`) or EXTENDS (any other value) edges of a
             class or interface as `TypeRef`s, in declaration order.
    When:    throughout this module; tests/test_implements_args_preserved.py and
             tests/test_instance_names_in_checks.py.
    Expects: decl: a ClassDecl or InterfaceDecl. which: "implements" or "extends".
    Returns: the edge refs, read through compiler/common/supertype_edges.py.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; supertype_edges raises on a declaration whose refs are missing rather
             than rebuilding them from the fused strings.

    The parser keeps every argument, nested, in the edge ref's `params`, so this is the one
    place a check learns what an edge names. An edge RETARGET pointed at an INSTANCE
    (`ENVZN:Comparable[m:Widget]`) is a ground type whose whole symbol is its name: its ref has no
    arguments left to bind, and every table keys it by that symbol.
    """
    return class_interface_refs(decl) if which == "implements" else parent_refs(decl)


def _head(ref) -> str:
    """Does:    gives an edge ref's head as the checks key on it: `mod::Name` when the ref was
             qualified, else the bare name.
    When:    throughout this module; tests/test_instance_names_in_checks.py.
    Expects: ref: an edge or argument TypeRef.
    Returns: the head. The parser puts an ARGUMENT's qualifier in `namespace` and leaves a HEAD's in
             `name`; this reads either, and reproduces exactly the base string `_split_supertype`
             returned.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ns = getattr(ref, "namespace", None)
    name = getattr(ref, "name", "") or ""
    return f"{ns}::{name}" if ns else name


def _declared(table, ref):
    """Does:    finds the declaration an edge ref names in a symbol table of one kind: a qualified
             ref is that module's declaration, an unqualified one the bare, local-first entry; never
             a joined-key lookup.
    When:    throughout this module, and _check_create_abstract for a CREATE target.
    Expects: table: the classes or interfaces table. ref: a TypeRef or _CreateTarget, or None.
    Returns: the declaration.
    Mutates: nothing.
    Fails:   returns None for None and for a name the table does not hold.
    Errors:  never.
    """
    if ref is None:
        return None
    namespace = getattr(ref, "namespace", None)
    if namespace and hasattr(table, "declared_by"):
        return table.declared_by(ref.name, namespace)
    return table.get(getattr(ref, "name", "") or "")


def _is_kernel_root_error(target, classes_by_name) -> bool:
    """Does:    tests whether a class is the kernel's `ENVZN::Error`, the root of the error
             hierarchy.
    When:    _check_create_abstract.
    Expects: target: a class declaration. classes_by_name: the classes table.
    Returns: True only for the kernel's own `Error`.
    Mutates: nothing.
    Fails:   returns False when the table cannot look up by module.
    Errors:  never.
    """
    if getattr(target, "name", "") != "Error":
        return False
    if not hasattr(classes_by_name, "declared_by"):
        return False
    return classes_by_name.declared_by("Error", "ENVZN") is target


class _CreateTarget(NamedTuple):
    """A CREATE target's name and qualifier, in the shape `_declared` reads."""

    name: str
    namespace: "str | None"


def _render_ref(ref) -> str:
    """Does:    renders a supertype `TypeRef` in ENVZN spelling, nested arguments included:
             `Comparable[Node[K, V]]`, never `Comparable[Node<K, V>]`.
    When:    _render_supertype and _check_one_interface_parent;
             tests/test_implements_args_preserved.py.
    Expects: ref: an edge TypeRef.
    Returns: the text (supertype_edges.render_edge with square brackets).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return render_edge(ref, brackets="[]")


def _render_supertype(raw) -> str:
    """Does:    renders a supertype as ENVZN SPELLS IT, `Comparable[Widget]`, never
             `Comparable<Widget>`: every user-facing mention of a supertype goes through here.
    When:    the messages of _check_extends_final, _check_subclass_super,
             _check_implements_completeness and _check_parametric_type_args;
             tests/test_implements_args_preserved.py.
    Expects: raw: an edge TypeRef, or a fused string.
    Returns: the text. Bare names pass through untouched; the `OF` spelling normalises to the
             bracket form, because one canonical rendering beats echoing whichever of the two the
             developer happened to type. Nested arguments render the same way.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The parser's NORMALISED supertype strings use ANGLE brackets: `_consume_parent_generic_args`
    rewrites both `Comparable[Widget]` and `Comparable OF Widget` into `Comparable<Widget>`
    for the benefit of the C++ emitter, which is the only consumer that wants
    them. A diagnostic is the other kind of consumer entirely — it quotes the
    string back at the developer, who then reads C++ syntax for a language that
    has none of it and cannot paste the suggestion into their source.
    """
    return _render_ref(_ref_from_fused(raw) if isinstance(raw, str) else raw)


def _tn(t) -> str:
    """Does:    reads a TypeRef's name.
    When:    throughout this module, comparing signatures; tests/test_templates_m2.py.
    Expects: t: a TypeRef, or None.
    Returns: its name; "" for None or a missing name. Never raises on a missing slot.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return getattr(t, "name", "") or "" if t is not None else ""


def _same_type(want: str, got: str) -> bool:
    """Does:    tests whether two type names are one type as conformance compares them: the same
             name, or one use spelled two ways.
    When:    _fulfils; tests/test_templates_m2.py.
    Expects: want: the slot's type name. got: the method's.
    Returns: True for equal names, or for a generic spelling (`ReferenceIterator`, the interface's
             own `ReferenceIterator OF K`) against the instance RETARGET named
             (`ENVZN:ReferenceIterator[ENVZN:BinaryWord]`) with the same head; False for two
             different instances, or two different authored names.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if want == got:
        return True
    if template_names.is_instance_name(want) == template_names.is_instance_name(got):
        return False
    return template_uses.head(want) == template_uses.head(got)


def _iface_contract(
    iface, interfaces_by_name: dict, mapping: dict | None = None, seen=None
) -> list:
    """Does:    lists every method an interface obliges, INCLUDING those inherited through its
             EXTENDS chain, each with the type-parameter mapping of its own branch.
    When:    _check_implements_completeness, _check_interface_extends_conflicts,
             _check_modify_mode_matches, _check_access_matches and _check_param_modes_match.
    Expects: iface: the InterfaceDecl, or None. interfaces_by_name: the interfaces table. mapping:
             the interface's type parameters -> the arguments bound so far, or None. seen: the
             interface names already walked, or None.
    Returns: `(owner, sig, mapping)` per method signature, the interface's own first; empty for None
             or an interface already walked.
    Mutates: seen.
    Fails:   a parent that does not resolve contributes nothing.
    Errors:  never.

    THE MAPPING IS PER BRANCH, and that is the whole point of the third element.
    A type parameter can be bound at any hop, not only at the class's own
    IMPLEMENTS clause:

        CLASS ChainedHashDictionary[K, V, H] IMPLEMENTS Dictionary[K, V, H]
        INTERFACE Dictionary[K, V, H] EXTENDS ..., Equatable[Dictionary], ...
        INTERFACE Equatable[T] { METHOD equals(T other) RETURNS boolean }

    `Equatable`'s `T` is bound to `Dictionary` by DICTIONARY's EXTENDS clause,
    not by the class's IMPLEMENTS clause. Applying one flat mapping built from
    IMPLEMENTS alone left `T` unbound, so the check demanded a method taking a
    literal `T` and reported `expected (T) RETURNS boolean` against correct
    kernel code (ChainedHashDictionary).

    `build_ir/indexers.py::_iface_chain_with_subst` carries the same per-branch
    map for the emitter's override set; this is the analyze-side equivalent, and
    the two should be read together.
    """
    seen = seen if seen is not None else set()
    mapping = dict(mapping or {})
    if iface is None or iface.name in seen:
        return []
    seen.add(iface.name)
    out = [(iface, sig, mapping) for sig in (getattr(iface, "methods", None) or [])]
    # EVERY parent, not the first (I.K.ii(a)). `seen` makes the
    # diamond collapse to one visit, which is the locked rule: a contract
    # reached two ways is one contract, never a conflict.
    for parent in _supertype_refs(iface, "extends"):
        pi = _declared(interfaces_by_name, parent)
        if pi is None:
            continue
        # Resolve this hop's arguments THROUGH the incoming map before binding
        # them to the parent's own parameters: in `Foo[K] EXTENDS Bar[K]`, the
        # `K` handed to Bar is whatever K already means here, not the literal.
        # BARE HEADS on both sides. A method parameter's `TypeRef.name` is the
        # bare head (`Dictionary[K,V,H] other` -> "Dictionary"; the arguments
        # live in `.params`), so a substitution that kept the tail compared
        # `Dictionary<K, V, H>` against `Dictionary` and reported a mismatch on
        # correct code. Substitution answers WHICH TYPE, not with which
        # arguments — the arity is the declaration's business.
        resolved = [mapping.get(_head(a), _head(a)) for a in parent.params]
        child_map = dict(zip(list(getattr(pi, "type_params", None) or []), resolved))
        out += _iface_contract(pi, interfaces_by_name, child_map, seen)
    return out


def _class_method_index(c, classes_by_name: dict, seen=None) -> dict:
    """Does:    indexes a class's methods by name, walking the EXTENDS chain.
    When:    _check_implements_completeness and _check_abstract_methods_implemented.
    Expects: c: the ClassDecl, or None. classes_by_name: the classes table. seen: the class names
             already walked, or None.
    Returns: name -> [MethodDecl], the class's own before its ancestors'; empty for None or a class
             already walked.
    Mutates: seen.
    Fails:   never.
    Errors:  never.

    A LIST per name, not a single method: `String` declares `hash()` AND
    `hash(uint64 seed)`, and a dict keyed by name alone picks whichever came
    last — which is how a correct class reads as a contract violation.
    """
    seen = seen if seen is not None else set()
    out: dict = {}
    if c is None or c.name in seen:
        return out
    seen.add(c.name)
    for m in getattr(c, "methods", None) or []:
        out.setdefault(m.name, []).append(m)
    for parent in _supertype_refs(c, "extends"):
        inherited = _class_method_index(_declared(classes_by_name, parent), classes_by_name, seen)
        for k, v in inherited.items():
            out.setdefault(k, []).extend(v)
    return out


def _assignable_to(
    src: str, dst: str, classes_by_name: dict, interfaces_by_name: dict, seen=None, source_ref=None
) -> bool:
    """Does:    tests whether a value of one type is acceptable where another is declared, by
             walking the source's IMPLEMENTS and EXTENDS edges. This is what makes COVARIANT RETURN
             legal.
    When:    _fulfils, comparing return types; recursively on itself.
    Expects: src: the type spelling compared against `dst`. dst: the declared type. classes_by_name,
             interfaces_by_name: the tables. seen: the spellings already walked, or None.
             source_ref: the edge ref the walk reached `src` through, read so a qualified parent
             resolves in its own module, or None.
    Returns: True when either name is empty, they are equal, or some supertype of `src` is
             assignable.
    Mutates: seen.
    Fails:   returns False for a cycle and when no supertype reaches `dst`.
    Errors:  never.

    The kernel depends on it throughout: `INTERFACE Cloneable { METHOD clone() RETURNS Cloneable }`,
    and all ~30 kernel implementers return their OWN type. Requiring the declared return name
    verbatim would reject every one of them.
    """
    if not src or not dst or src == dst:
        return True
    seen = seen if seen is not None else set()
    if src in seen:
        return False
    seen.add(src)
    sup: list = []
    cls = (
        _declared(classes_by_name, source_ref)
        if source_ref is not None
        else classes_by_name.get(src)
    )
    if cls is not None:
        sup += _supertype_refs(cls, "implements") + _supertype_refs(cls, "extends")
    iface = (
        _declared(interfaces_by_name, source_ref)
        if source_ref is not None
        else interfaces_by_name.get(src)
    )
    if iface is not None:
        sup += _supertype_refs(iface, "extends")
    return any(
        _assignable_to(_head(s), dst, classes_by_name, interfaces_by_name, seen, source_ref=s)
        for s in sup
    )


def _fulfils(m, sig, mapping: dict, classes_by_name: dict, interfaces_by_name: dict) -> bool:
    """Does:    tests whether a class method satisfies an interface or abstract slot: the same
             parameter types and a return type that is the declared one or assignable to it.
    When:    _check_implements_completeness and _check_abstract_methods_implemented;
             tests/test_templates_m2.py.
    Expects: m: the MethodDecl. sig: the slot's signature. mapping: the slot owner's type parameters
             -> the arguments the class supplied (`IMPLEMENTS Equatable OF String` turns `equals(T
             other)` into `equals(String other)` before anything is compared). classes_by_name,
             interfaces_by_name: the tables.
    Returns: True for an AUTO method, or a match; True when either return type is missing.
    Mutates: nothing.
    Fails:   returns False on a parameter count or type mismatch, or a return that is not
             assignable.
    Errors:  never.
    """
    if getattr(m, "is_auto", False):
        # AUTO synthesises the body from the contract, so it cannot disagree
        # with it; `clone_diagnostics.py` owns what AUTO may be applied to.
        return True
    want_p = [mapping.get(_tn(p.type), _tn(p.type)) for p in (sig.params or [])]
    got_p = [_tn(p.type) for p in (getattr(m, "params", None) or [])]
    if len(want_p) != len(got_p) or not all(map(_same_type, want_p, got_p)):
        return False
    want_r = mapping.get(_tn(sig.return_type), _tn(sig.return_type))
    got_r = _tn(getattr(m, "return_type", None))
    if not want_r or not got_r or _same_type(want_r, got_r):
        return True
    return _assignable_to(got_r, want_r, classes_by_name, interfaces_by_name)


def _check_implements_completeness(
    c: "ClassDecl", interfaces_by_name: dict, classes_by_name: dict
) -> None:
    """Does:    requires every interface a class IMPLEMENTS to be met in full: each declared method
             present (E6020), and some overload of it matching the declared signature once the
             interface's type parameters are substituted (E7010). Also checks each edge's type
             arguments (E6092).
    When:    diagnose_oop, per class.
    Expects: c: the ClassDecl. interfaces_by_name, classes_by_name: the tables.
    Returns: nothing.
    Mutates: nothing.
    Fails:   skips an interface that does not resolve (cross-module, owned elsewhere).
    Errors:  E6020, E7010, and E6092 from _check_parametric_type_args, each fatal, so the build
             fails. With no CES engine, a ValueError.

    A PARAMETRIC interface named with no type argument lands on E7010 rather
    than a code of its own: with nothing to substitute, `T` stays unbound and
    no concrete method can match it. The `detail` line says so in those words,
    so the reader is not left to infer it from a type variable in the message.
    (A dedicated code was considered and not taken: with no type argument the
    interface's methods genuinely ARE incompatible with anything the class can
    declare, which is what E7010 says. Virgin codes do exist in this band —
    6090-6097 — so if the arity case is worth separating later, the number is
    there; the reason for one code is that the two conditions have one cause.)
    """
    have = _class_method_index(c, classes_by_name)
    refs = list(getattr(c, "implements_refs", None) or [])
    src = getattr(c, "source_file", "") or ""
    for idx, raw in enumerate(_supertype_refs(c, "implements")):
        base, args = _head(raw), list(raw.params or [])
        iface = _declared(interfaces_by_name, raw)
        if iface is None:
            continue  # cross-module / unresolved — owned elsewhere
        # `implements_refs` is parallel to `implements` by index and
        # carries the supertype name's own range, so the caret sits on the
        # interface the class failed to honour rather than on the class head.
        at = refs[idx] if idx < len(refs) else None
        line = getattr(at, "line", 0) or getattr(c, "line", 0) or 0
        _check_parametric_type_args(c, raw, at, classes_by_name, interfaces_by_name)
        tparams = list(getattr(iface, "type_params", None) or [])
        mapping = dict(zip(tparams, [_head(a) for a in args]))
        unbound = bool(tparams) and len(args) != len(tparams)
        for owner, sig, hop_map in _iface_contract(iface, interfaces_by_name, mapping):
            cands = have.get(sig.name) or []
            if not cands:
                if ces._ces:
                    ces._ces.report_fatal(
                        6020,
                        src,
                        line,
                        0,
                        at=at,
                        detail=f"class {c.name!r} declares "
                        f"`IMPLEMENTS {_render_supertype(raw)}` but "
                        f"never implements {sig.name!r}, declared by "
                        f"interface {owner.name!r}",
                    )
                raise ValueError(
                    f"[E6020] Class `{c.name}` declares "
                    f"`IMPLEMENTS {base}` but does not implement "
                    f"method `{sig.name}` from that interface."
                )
            if unbound:
                if ces._ces:
                    ces._ces.report_fatal(
                        7010,
                        src,
                        line,
                        0,
                        at=at,
                        detail=f"interface {base!r} declares "
                        f"{len(tparams)} type parameter(s) "
                        f"({', '.join(tparams)}) and "
                        f"`IMPLEMENTS {_render_supertype(raw)}` "
                        f"supplies {len(args)}, so the signature of "
                        f"{sig.name!r} stays unbound — write "
                        f"`IMPLEMENTS {base}[{c.name}]` to compare "
                        f"{c.name} against itself, or name the "
                        f"intended type in the brackets",
                    )
                raise ValueError(
                    f"[E7010] Class `{c.name}` implements parametric interface "
                    f"`{base}` without its type argument(s)."
                )
            if any(_fulfils(m, sig, hop_map, classes_by_name, interfaces_by_name) for m in cands):
                continue
            want = ", ".join(hop_map.get(_tn(p.type), _tn(p.type)) for p in (sig.params or []))
            want_r = hop_map.get(_tn(sig.return_type), _tn(sig.return_type))
            got = " | ".join(
                "("
                + ", ".join(_tn(p.type) for p in (getattr(m, "params", None) or []))
                + ") RETURNS "
                + (_tn(getattr(m, "return_type", None)) or "<none>")
                for m in cands
            )
            if ces._ces:
                ces._ces.report_fatal(
                    7010,
                    src,
                    line,
                    0,
                    at=at,
                    detail=f"{c.name}.{sig.name} does not match interface "
                    f"{owner.name!r}: expected ({want}) RETURNS {want_r}, "
                    f"found {got}",
                )
            raise ValueError(
                f"[E7010] Class `{c.name}` method `{sig.name}` does not match "
                f"the signature declared by interface `{owner.name}`."
            )


# ── E6035 — INTERFACE extends non-interface ──────────────────────────


def _vouch_extends_interfaces(program, i) -> None:
    """Does:    records EXTENDS_INTERFACES_ONLY on an interface.
    When:    diagnose_oop, for an interface whose every parent resolved to an interface.
    Expects: program: the analyzed Program. i: the InterfaceDecl.
    Returns: nothing.
    Mutates: the program's proofs.
    Fails:   does nothing when there is no verdict ledger or it does not owe the claim.
    Errors:  never.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(i)
        or not ledger.entry_of(i).owes("EXTENDS_INTERFACES_ONLY")
    ):
        return
    from compiler.analyze.acceptance.obligations import EXTENDS_INTERFACES_ONLY
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, i, EXTENDS_INTERFACES_ONLY, "oop")


def _check_interface_extends(
    i, classes_by_name: dict, interfaces_by_name: dict, groups_by_name: dict
) -> bool:
    """Does:    checks an interface's EXTENDS list: each parent must be an INTERFACE, not a CLASS or
             GROUP (E6035), named with its type arguments (E6092); and no two parents may declare
             one method incompatibly (E6091).
    When:    diagnose_oop, per interface.
    Expects: i: the InterfaceDecl. classes_by_name, interfaces_by_name, groups_by_name: the tables.
    Returns: True when every parent resolved to an interface.
    Mutates: nothing.
    Fails:   returns False when a parent does not resolve (cross-module / unresolved parents pass
             through, with no symbol-table entry to disambiguate).
    Errors:  none of its own; E6035, E6092 and E6091 from the checks it calls propagate.
    """
    # EVERY parent is checked independently (I.K.ii(a)) — one bad
    # name among three must not be masked by two good ones.
    _refs_i = list(getattr(i, "extends_refs", None) or [])
    every_parent_an_interface = True
    for _idx, parent in enumerate(_supertype_refs(i, "extends")):
        every_parent_an_interface &= _check_one_interface_parent(
            i, _idx, parent, classes_by_name, interfaces_by_name, groups_by_name
        )
        _check_parametric_type_args(
            i,
            parent,
            _refs_i[_idx] if _idx < len(_refs_i) else None,
            classes_by_name,
            interfaces_by_name,
        )
    _check_interface_extends_conflicts(i, interfaces_by_name)
    # The positive branch: every parent (none, or each) is an INTERFACE named with
    # its arguments — an unresolved parent passes through, and is not proven.
    return every_parent_an_interface


def _sig_key(sig, mapping: dict) -> tuple:
    """Does:    keys a signature by the part a CALL SITE has to resolve on: the method name and its
             parameter types.
    When:    _check_interface_extends_conflicts.
    Expects: sig: a method signature. mapping: the owner's type parameters -> their arguments.
    Returns: `(name, parameter types)`, substituted.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    NOT the return type — two methods differing only in return are exactly the pair no call can
    choose between, which is why the return is compared separately as the conflict.
    """
    return (
        sig.name,
        tuple(mapping.get(_tn(p.type), _tn(p.type)) for p in (getattr(sig, "params", None) or [])),
    )


def _check_parametric_type_args(
    owner, raw: TypeRef, at, classes_by_name: dict, interfaces_by_name: dict
) -> None:
    """Does:    enforces E6092, the ARGUMENT half: a type argument that is itself a parametric head
             must carry its own arguments, at every depth.
    When:    _check_implements_completeness and _check_interface_extends, per edge; recursively on
             itself for an applied argument.
    Expects: owner: the class or interface. raw: the edge TypeRef whose arguments are checked. at:
             the edge's written ref, the location, or None. classes_by_name, interfaces_by_name: the
             tables.
    Returns: nothing.
    Mutates: nothing.
    Fails:   an argument that is not parametric, or does not resolve, passes.
    Errors:  E6092, fatal, so the build fails, naming the IMMEDIATE enclosing argument. With no CES
             engine, a ValueError.

    `_check_one_interface_parent` and `_check_implements_completeness` check
    that the interface BEING NAMED is fully applied. Neither looked at what was
    passed TO it, so `IMPLEMENTS Comparable OF CollisionNode` — where
    `CollisionNode` is itself `[K, V, HASH]` — passed every analyzer check and
    emitted `Comparable<CollisionNode>`: a template used without arguments,
    which clang rejects inside a kernel header. Same rule, other half.

    AT EVERY DEPTH. An argument that was itself applied
    used to be skipped as "already applied", and its own arguments were never
    looked at — so `IMPLEMENTS Comparable OF Box[CollisionNode]` passed, one
    level below the case above, with the same clang-rejected template at the
    end. The edge ref carries the argument list as a tree, so the rule descends.
    """
    for arg in raw.params or []:
        a_base, a_args = _head(arg), arg.params
        if a_args:
            _check_parametric_type_args(owner, arg, at, classes_by_name, interfaces_by_name)
            continue  # applied — its own arguments checked above
        decl = _declared(classes_by_name, arg) or _declared(interfaces_by_name, arg)
        tp = list(getattr(decl, "type_params", None) or []) if decl else []
        if not tp:
            continue  # not parametric — a bare name is right
        if ces._ces:
            ces._ces.report_fatal(
                6092,
                getattr(owner, "source_file", "") or "",
                getattr(at, "line", 0) or getattr(owner, "line", 0) or 0,
                0,
                at=at,
                detail=f"{owner.name!r} names {a_base!r} as a type argument of "
                f"{_render_supertype(raw)}, but {a_base!r} declares "
                f"{len(tp)} type parameter(s) ({', '.join(tp)}) — write "
                f"`{a_base}[{', '.join(tp)}]`",
            )
        raise ValueError(
            f"[E6092] {owner.name}: type argument `{a_base}` is parametric and "
            f"must be named with its type argument(s)."
        )


def _check_interface_extends_conflicts(i, interfaces_by_name: dict) -> None:
    """Does:    rejects an interface whose extended interfaces declare the same method incompatibly
             (E6091): same name, same parameter types, and a return type or `MODIFY` mode that
             disagrees.
    When:    _check_interface_extends.
    Expects: i: the InterfaceDecl. interfaces_by_name: the interfaces table.
    Returns: nothing.
    Mutates: nothing.
    Fails:   the child's own declarations override by design; a diamond (one contract by two paths),
             overloads (different parameter types), and `clone()` (the auto-narrowed covariant clone
             of I.K.ix(e)) are not conflicts.
    Errors:  E6091 at the first EXTENDS ref, fatal, so the build fails. With no CES engine, a
             ValueError.

    The locked rule. No call site can choose between two such methods, so the child
    interface cannot be honoured by any class.
    """
    contract = _iface_contract(i, interfaces_by_name)
    by_key: dict = {}
    for owner, sig, mapping in contract:
        if owner is i:
            continue  # the child's own declarations override, by design
        # Key on the SUBSTITUTED signature: `Equatable[Dictionary]` and
        # `Equatable[String]` reached by two branches are different contracts,
        # and keying on the unsubstituted `T` would collapse them into one.
        key = _sig_key(sig, mapping)
        prior = by_key.get(key)
        if prior is None:
            by_key[key] = (owner, sig)
            continue
        p_owner, p_sig = prior
        if p_owner.name == owner.name:
            continue
        if sig.name == "clone":
            continue  # see the auto-narrowing note above
        same_ret = _tn(getattr(sig, "return_type", None)) == _tn(
            getattr(p_sig, "return_type", None)
        )
        same_mod = bool(getattr(sig, "is_modify", False)) == bool(
            getattr(p_sig, "is_modify", False)
        )
        if same_ret and same_mod:
            continue  # the diamond — one contract, two paths
        _refs = list(getattr(i, "extends_refs", None) or [])
        at = _refs[0] if _refs else None
        if ces._ces:
            ces._ces.report_fatal(
                6091,
                getattr(i, "source_file", "") or "",
                getattr(at, "line", 0) or getattr(i, "line", 0) or 0,
                0,
                at=at,
                detail=f"interface {i.name!r} extends both {p_owner.name!r} and "
                f"{owner.name!r}, which declare {sig.name!r} with the same "
                f"parameters and different results: "
                f"{p_owner.name}.{sig.name} RETURNS "
                f"{_tn(getattr(p_sig, 'return_type', None)) or '<none>'} vs "
                f"{owner.name}.{sig.name} RETURNS "
                f"{_tn(getattr(sig, 'return_type', None)) or '<none>'} — no "
                f"call site could choose between them",
            )
        raise ValueError(
            f"[E6091] Interface `{i.name}` extends `{p_owner.name}` and "
            f"`{owner.name}`, which declare `{sig.name}` incompatibly."
        )


def _check_one_interface_parent(
    i,
    idx: int,
    parent: TypeRef,
    classes_by_name: dict,
    interfaces_by_name: dict,
    groups_by_name: dict,
) -> bool:
    """Does:    judges one parent of an interface's EXTENDS: an interface named with its type
             arguments, or not a CLASS or GROUP.
    When:    _check_interface_extends, per parent.
    Expects: i: the InterfaceDecl. idx: the parent's position, to find its written ref. parent: the
             parent's TypeRef. classes_by_name, interfaces_by_name, groups_by_name: the tables,
             looked up by bare name.
    Returns: True for an interface parent.
    Mutates: nothing.
    Fails:   returns False for a parent that does not resolve: passed through, not proven.
    Errors:  E6092 for a parametric interface named bare; E6035 for a CLASS or GROUP. Each is fatal,
             so the build fails; with no CES engine, a ValueError.
    """
    # The edge ref's head, namespace prefix stripped (`std::I` → `I`); its
    # arguments are `parent.params`, never a suffix to cut off.
    base = parent.name
    if base in interfaces_by_name:
        # E6092 — a parent that declares type parameters must be named with
        # them. `INTERFACE Dictionary EXTENDS Equatable` leaves Equatable's `T`
        # unbound for every consumer that has to check the contract.
        _pi = interfaces_by_name[base]
        _tp = list(getattr(_pi, "type_params", None) or [])
        if _tp and not parent.params:
            _refs = list(getattr(i, "extends_refs", None) or [])
            _at = _refs[idx] if idx < len(_refs) else None
            if ces._ces:
                ces._ces.report_fatal(
                    6092,
                    getattr(i, "source_file", "") or "",
                    getattr(_at, "line", 0) or getattr(i, "line", 0) or 0,
                    0,
                    at=_at,
                    detail=f"interface {i.name!r} extends {base!r} bare, but "
                    f"{base!r} declares {len(_tp)} type parameter(s) "
                    f"({', '.join(_tp)}) — write "
                    f"`EXTENDS {base}[{', '.join(_tp)}]`",
                )
            raise ValueError(
                f"[E6092] Interface `{i.name}` names parametric interface "
                f"`{base}` without its type argument(s)."
            )
        return True  # legitimate parent
    if base in classes_by_name or base in groups_by_name:
        # `extends_refs` is parallel to `extends` BY INDEX, so the
        # caret lands on the one bad parent among several.
        _refs = list(getattr(i, "extends_refs", None) or [])
        _at = _refs[idx] if idx < len(_refs) else None
        if ces._ces:
            ces._ces.report_fatal(
                6035,
                getattr(i, "source_file", "") or "",
                getattr(_at, "line", 0) or getattr(i, "line", 0) or 0,
                0,
                at=_at,
                detail=f"interface {i.name!r} names {_render_ref(parent)!r} in EXTENDS, but "
                f"that is a "
                f"{'CLASS' if base in classes_by_name else 'GROUP'} — an "
                f"interface may only extend another INTERFACE",
            )
        raise ValueError(
            f"[E6035] Interface `{i.name}` cannot `EXTENDS {_render_ref(parent)}` — "
            f"`{base}` is a {'CLASS' if base in classes_by_name else 'GROUP'}, "
            f"not an INTERFACE."
        )
    return False  # unresolved: passed through, not proven


# ── E6006 — abstract method not implemented in concrete subclass ────


def _check_abstract_methods_implemented(c: "ClassDecl", classes_by_name: dict, h) -> None:
    """Does:    requires a concrete subclass to IMPLEMENT, not merely NAME,
             every abstract method inherited from its ancestor chain, with the same matcher
             interface slots use (`_fulfils`).
    When:    diagnose_oop, per class.
    Expects: c: the ClassDecl. classes_by_name: the classes table. h: the type hierarchy.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an abstract class (its abstract methods propagate further down the
             chain), a class with no parent, or one that inherits no abstract method.
    Errors:  E6006 listing every missing and mismatched method, fatal, so the build fails. With no
             CES engine, a ValueError.

    Two corrections fall out of using the shared index:

      * CANDIDATES COME FROM THE WHOLE EXTENDS CHAIN, not `c.methods` alone.
        With `A` abstract, `B EXTENDS A` implementing `foo`, and `C EXTENDS B`,
        `foo` is still in C's inherited-abstract set while C declares nothing —
        the own-methods-only read reported C for a method B had already filled.
      * ABSTRACT declarations are excluded from the candidate set. They are the
        obligation, never the discharge of it; counting them would make every
        subclass pass by inheriting the very declaration it must satisfy.
    """
    if getattr(c, "is_abstract", False):
        return
    if class_parent_ref(c) is None:
        return
    # Abstract methods inherited up the EXTENDS chain, via the owned
    # hierarchy. class_ancestors is nearest-first,
    # so `setdefault` still records the nearest declaring ancestor.
    inherited_abstract: dict = {}  # method_name -> (ancestor_name, MethodDecl)
    # Each ancestor's declaration comes with its key; `anc` is how a message spells it.
    for ancestor_key, parent in h.class_ancestor_declarations(c.name):
        anc = h.display_name(ancestor_key)
        for m in getattr(parent, "methods", []) or []:
            if getattr(m, "is_abstract", False):
                inherited_abstract.setdefault(m.name, (anc, m))
    if not inherited_abstract:
        return
    have = {
        n: [m for m in ms if not getattr(m, "is_abstract", False)]
        for n, ms in _class_method_index(c, classes_by_name).items()
    }
    src = getattr(c, "source_file", "") or ""
    missing, mismatched = [], []
    for name, (anc, decl) in sorted(inherited_abstract.items()):
        cands = have.get(name) or []
        if not cands:
            missing.append(f"{name} (from {anc})")
            continue
        # An ABSTRACT CLASS cannot be generic (E6075), so there are no type
        # parameters to substitute — the empty mapping is exact, not a stand-in.
        if any(_fulfils(m, decl, {}, classes_by_name, {}) for m in cands):
            continue
        mismatched.append(
            f"{name} (from {anc}): declared ABSTRACT as "
            f"({', '.join(_tn(p.type) for p in (getattr(decl, 'params', None) or []))})"
            f" RETURNS {_tn(getattr(decl, 'return_type', None)) or '<none>'}; "
            f"{c.name} declares "
            + " | ".join(
                "("
                + ", ".join(_tn(p.type) for p in (getattr(m, "params", None) or []))
                + ") RETURNS "
                + (_tn(getattr(m, "return_type", None)) or "<none>")
                for m in cands
            )
        )
    if not missing and not mismatched:
        return
    # The EXTENDS ref carries the parent name's own range, so the
    # caret sits on the contract the class failed to discharge.
    at = getattr(c, "extends_ref", None)
    line = getattr(at, "line", 0) or getattr(c, "line", 0) or 0
    if ces._ces:
        ces._ces.report_fatal(
            6006,
            src,
            line,
            0,
            at=at,
            detail=f"concrete class {c.name!r} does not implement: "
            + "; ".join(missing + mismatched),
        )
    raise ValueError(
        f"[E6006] Concrete class `{c.name}` does not implement "
        f"inherited abstract method(s): {', '.join(missing + mismatched)}."
    )


# ── E7020 (warn) + E6022 (error) — the OVERRIDE-keyword contract ──────


def _vouch_operator_operands(program, c) -> None:
    """Does:    records OPERATOR_OPERAND_BY_REFERENCE on every method of a class (the positive
             branch of E2170).
    When:    diagnose_oop, after _check_operator_operand_reference passed.
    Expects: program: the analyzed Program. c: the ClassDecl.
    Returns: nothing.
    Mutates: the program's proofs, for each method the ledger has an entry for.
    Fails:   does nothing when there is no verdict ledger.
    Errors:  never.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    from compiler.analyze.acceptance.obligations import OPERATOR_OPERAND_BY_REFERENCE
    from compiler.analyze.acceptance.proof import vouch

    for m in c.methods or []:
        if ledger.has_entry(m):
            vouch(program, m, OPERATOR_OPERAND_BY_REFERENCE, "oop")


def _contract_resolved(c, interfaces_by_name: dict, h) -> bool:
    """Does:    tests whether every slot a class's methods can fill was seen whole: the EXTENDS
             chain resolves to its root, and every interface it IMPLEMENTS, and every interface
             those extend, resolves.
    When:    _vouch_slot_rules: the slot rules pass over an edge they cannot resolve, so only then
             does a clean pass of them prove anything.
    Expects: c: the ClassDecl. interfaces_by_name: the interfaces table. h: the type hierarchy, or
             None.
    Returns: True in that case.
    Mutates: nothing.
    Fails:   returns False when `h` is None, an ancestor or interface does not resolve, or the chain
             stops at an unresolved parent.
    Errors:  never.
    """
    if h is None:
        return False
    chain = list(h.class_ancestor_declarations(c.name))
    if len(chain) != len(list(h.class_ancestors(c.name))):
        return False  # an ancestor the tables do not hold
    last = chain[-1][1] if chain else c
    if class_parent_ref(last) is not None:
        return False  # the chain stopped at an unresolved parent
    pending = list(_supertype_refs(c, "implements"))
    seen: set = set()
    while pending:
        ref = pending.pop()
        iface = _declared(interfaces_by_name, ref)
        if iface is None:
            return False
        if iface.nid in seen:
            continue
        seen.add(iface.nid)
        pending.extend(_supertype_refs(iface, "extends"))
    return True


def _vouch_slot_rules(program, c, interfaces_by_name: dict, h) -> None:
    """Does:    records the positive branches of diagnose_oop's per-class checks: each method
             carries its slot's MODIFY mode (E6094) and access (E6099 / E6105),
             OVERRIDE marks no contract fulfilment (E6022), and the class-level checks hold.
    When:    diagnose_oop, last for each class, once every check passed.
    Expects: program: the analyzed Program. c: the ClassDecl. interfaces_by_name: the interfaces
             table. h: the type hierarchy.
    Returns: nothing.
    Mutates: records SLOT_MODIFY_MATCHES, SLOT_ACCESS_KEPT and OVERRIDE_KEYWORD_FITS per method;
             INTERFACE_METHODS_IMPLEMENTED, ABSTRACT_METHODS_IMPLEMENTED,
             ABSTRACT_CLASS_HAS_ABSTRACT_METHOD, SLOT_PARAM_MODES_MATCH, ABSTRACT_NOT_GENERIC and
             EXTENDS_NOT_FINAL on the class, and SUPERTYPE_ARGS_WRITTEN when it has no generic
             parent.
    Fails:   does nothing when there is no verdict ledger or the contract is not resolved whole.
    Errors:  never.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not _contract_resolved(c, interfaces_by_name, h):
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    for m in c.methods or []:
        if not ledger.has_entry(m):
            continue
        for claim in (owed.SLOT_MODIFY_MATCHES, owed.SLOT_ACCESS_KEPT, owed.OVERRIDE_KEYWORD_FITS):
            vouch(program, m, claim, "oop")
    if not ledger.has_entry(c):
        return
    # The class-level checks of the same run: interface completeness (E6020/E7010),
    # inherited abstract methods (E6006), an abstract class's abstract method
    # (E6073), parameter modes (E6097), no generic abstract class (E6075), no FINAL
    # parent (E6007).
    for claim in (
        owed.INTERFACE_METHODS_IMPLEMENTED,
        owed.ABSTRACT_METHODS_IMPLEMENTED,
        owed.ABSTRACT_CLASS_HAS_ABSTRACT_METHOD,
        owed.SLOT_PARAM_MODES_MATCH,
        owed.ABSTRACT_NOT_GENERIC,
        owed.EXTENDS_NOT_FINAL,
    ):
        vouch(program, c, claim, "oop")
    # E6092: the completeness check names every IMPLEMENTS edge's arguments. No rule
    # judges an EXTENDS edge's (a gap, filed): proven only where the parent takes none.
    parent = class_parent_ref(c)
    parent_declaration = h.class_ancestor_declarations(c.name)[0][1] if parent is not None else None
    if parent is None or not getattr(parent_declaration, "type_params", None):
        vouch(program, c, owed.SUPERTYPE_ARGS_WRITTEN, "oop")


def _contract_source(name: str, abstract_parent: set, iface_methods: set) -> str:
    """Does:    names which contract a method fulfils, for the E6022 detail line: naming the SOURCE
             is what makes the diagnostic actionable.
    When:    _check_override_keyword_hygiene.
    Expects: name: the method name. abstract_parent: inherited ABSTRACT method names. iface_methods:
             the implemented interfaces' method names.
    Returns: "an interface method and an inherited ABSTRACT method", "an interface method", or "an
             inherited ABSTRACT method".
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    "remove OVERRIDE" reads as arbitrary until the developer is told the method is an interface
    obligation rather than a parent implementation.
    """
    if name in iface_methods and name in abstract_parent:
        return "an interface method and an inherited ABSTRACT method"
    if name in iface_methods:
        return "an interface method"
    return "an inherited ABSTRACT method"


def _check_modify_mode_matches(
    c: "ClassDecl", interfaces_by_name: dict, classes_by_name: dict, h
) -> None:
    """Does:    requires a method that implements an interface method or overrides a parent-class
             method to carry the SAME MODIFY mode (E6094): MODIFY is part of a method's
             public signature (I.K.vi(b)).
    When:    diagnose_oop, per class.
    Expects: c: the ClassDecl. interfaces_by_name: the interfaces table. classes_by_name: unused. h:
             the type hierarchy, or None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   skips AUTO methods; matches a slot by name and parameter types, the nearest ancestor
             first.
    Errors:  E6094 (through _fire), fatal, so the build fails.

    Either direction lowers to a C++ const mismatch: the method stops overriding, the class stays
    abstract, and clang fails at a CREATE the developer did not write.
    """
    src = getattr(c, "source_file", "") or ""

    def _fire(m, owner_kind: str, owner: str, slot_modify: bool) -> None:
        """Does:    reports E6094 for one method, saying which mode the slot wants and the fix.
        When:    _check_modify_mode_matches, at the first mismatch.
        Expects: m: the MethodDecl. owner_kind: "class" or "interface". owner: the slot owner's
                 name. slot_modify: whether the slot is MODIFY.
        Returns: never.
        Mutates: nothing.
        Fails:   never returns.
        Errors:  E6094, fatal, so the build fails. With no CES engine, a ValueError.
        """
        want = "MODIFY (mutating)" if slot_modify else "non-MODIFY (read-only)"
        fix = (
            "add MODIFY"
            if slot_modify
            else "remove MODIFY and keep mutable state out of the receiver"
        )
        detail = (
            f"`{c.name}.{m.name}` implements {owner_kind} `{owner}`'s "
            f"`{m.name}`, which is {want} — {fix}"
        )
        if ces._ces:
            ces._ces.report_fatal(
                6094,
                src,
                getattr(m, "line", 0) or 0,
                getattr(m, "col", 0) or 0,
                detail=detail,
                at=m,
            )
        raise ValueError(f"[E6094] {detail}")

    # (message spelling, ClassDecl) per ancestor, nearest first.
    ancestors = (
        [
            (h.display_name(key), declaration)
            for key, declaration in h.class_ancestor_declarations(c.name)
        ]
        if h is not None
        else []
    )
    for m in c.methods or []:
        if getattr(m, "is_auto", False):
            continue
        mine = [_tn(p.type) for p in (getattr(m, "params", None) or [])]
        mod = bool(getattr(m, "is_modify", False))
        # Parent classes, nearest first — the nearest matching slot decides.
        for anc, parent in ancestors:
            hit = next(
                (
                    pm
                    for pm in (getattr(parent, "methods", None) or [])
                    if pm.name == m.name and [_tn(p.type) for p in (pm.params or [])] == mine
                ),
                None,
            )
            if hit is None:
                continue
            if bool(getattr(hit, "is_modify", False)) != mod:
                _fire(m, "class", anc, bool(getattr(hit, "is_modify", False)))
            break
        # Implemented interfaces (with their EXTENDS contract, substituted).
        for raw in _supertype_refs(c, "implements"):
            iface = _declared(interfaces_by_name, raw)
            if iface is None:
                continue
            tparams = list(getattr(iface, "type_params", None) or [])
            mapping = dict(zip(tparams, [_head(a) for a in (raw.params or [])]))
            for owner, sig, hop_map in _iface_contract(iface, interfaces_by_name, mapping):
                if sig.name != m.name:
                    continue
                want_p = [hop_map.get(_tn(p.type), _tn(p.type)) for p in (sig.params or [])]
                if want_p != mine:
                    continue
                if bool(getattr(sig, "is_modify", False)) != mod:
                    _fire(m, "interface", owner.name, bool(getattr(sig, "is_modify", False)))


def _access(m) -> str:
    """Does:    reads a method's access as written.
    When:    _check_access_matches.
    Expects: m: the MethodDecl.
    Returns: "PRIVATE", "PROTECTED", "INTERNAL", or "public".
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for flag, name in (
        ("is_private", "PRIVATE"),
        ("is_protected", "PROTECTED"),
        ("is_internal", "INTERNAL"),
    ):
        if getattr(m, flag, False):
            return name
    return "public"


def _check_access_matches(c: ClassDecl, interfaces_by_name: dict, classes_by_name: dict, h) -> None:
    """Does:    forbids a method that fills a slot to narrow its access (I.K.iii(b)): an
             implementation of an interface method is public (E6099); an override keeps its parent
             method's access or widens it to public (E6105).
    When:    diagnose_oop, per class.
    Expects: c: the ClassDecl. interfaces_by_name: the interfaces table. classes_by_name: unused. h:
             the type hierarchy, or None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   a public method passes; matches a slot by name and parameter types, the nearest
             ancestor first.
    Errors:  E6105, E6099, each fatal, so the build fails. With no CES engine, a ValueError.

    An interface publishes its methods to everyone who holds the lens; a parent class publishes a
    method at its own access. Without this, `Speaks s := CREATE Dog()` reached a PRIVATE `Dog.speak`
    through the lens that `dog->speak()` was refused. INTERNAL and
    PROTECTED are not ordered: trading one for the other narrows, and is refused.
    """
    src = getattr(c, "source_file", "") or ""
    ancestors = (
        [
            (h.display_name(key), declaration)
            for key, declaration in h.class_ancestor_declarations(c.name)
        ]
        if h is not None
        else []
    )
    for m in c.methods or []:
        mine = [_tn(p.type) for p in (getattr(m, "params", None) or [])]
        acc = _access(m)
        for anc, parent in ancestors:
            hit = next(
                (
                    pm
                    for pm in (getattr(parent, "methods", None) or [])
                    if pm.name == m.name and [_tn(p.type) for p in (pm.params or [])] == mine
                ),
                None,
            )
            if hit is None:
                continue
            want = _access(hit)
            if acc != want and acc != "public":
                detail = (
                    f"`{c.name}.{m.name}` is {acc}, but it overrides `{anc}.{m.name}`, "
                    f"which is {want} — declare it {want} or public"
                )
                if ces._ces:
                    ces._ces.report_fatal(
                        6105,
                        src,
                        getattr(m, "line", 0) or 0,
                        getattr(m, "col", 0) or 0,
                        detail=detail,
                        at=m,
                    )
                raise ValueError(f"[E6105] {detail}")
            break
        if acc == "public":
            continue
        for raw in _supertype_refs(c, "implements"):
            iface = _declared(interfaces_by_name, raw)
            if iface is None:
                continue
            tparams = list(getattr(iface, "type_params", None) or [])
            mapping = dict(zip(tparams, [_head(a) for a in (raw.params or [])]))
            for owner, sig, hop_map in _iface_contract(iface, interfaces_by_name, mapping):
                if sig.name != m.name:
                    continue
                if [hop_map.get(_tn(p.type), _tn(p.type)) for p in (sig.params or [])] != mine:
                    continue
                detail = (
                    f"`{c.name}.{m.name}` is {acc}, but it implements `{owner.name}.{m.name}`, "
                    f"which every holder of a `{owner.name}` may call — drop {acc}"
                )
                if ces._ces:
                    ces._ces.report_fatal(
                        6099,
                        src,
                        getattr(m, "line", 0) or 0,
                        getattr(m, "col", 0) or 0,
                        detail=detail,
                        at=m,
                    )
                raise ValueError(f"[E6099] {detail}")


def _param_mode(p) -> str:
    """Does:    reads a parameter's mode as a reader writes it (I.I.vi(a)).
    When:    _check_operator_operand_reference and _check_param_modes_match.
    Expects: p: a Param.
    Returns: "MUTABLE REFERENCE", "REFERENCE", or "plain". Plain means
             OWN and is one mode; `MOVE`, its retired spelling, no longer parses (E1164).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(p, "is_mutable_reference", False):
        return "MUTABLE REFERENCE"
    if getattr(p, "is_reference", False):
        return "REFERENCE"
    return "plain"


_OPERATOR_METHODS = frozenset(
    {
        "__op_plus__",
        "__op_minus__",
        "__op_times__",
        "__op_divide__",
        "__op_floordiv__",
        "__op_power__",
        "__op_lt__",
        "__op_gt__",
        "__op_lte__",
        "__op_gte__",
    }
)
_OWNING_TEXT = frozenset({"String", "ByteBuffer", "DynamicString", "DynamicByteBuffer"})


def _check_operator_operand_reference(
    c: "ClassDecl", interfaces_by_name: dict, classes_by_name: dict
) -> None:
    """Does:    requires an operator method on a handle class (not a VALUE CLASS) to take a
             non-blittable operand as REFERENCE (E2170).
    When:    diagnose_oop, per class.
    Expects: c: the ClassDecl. interfaces_by_name, classes_by_name: the tables.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a VALUE CLASS. A REFERENCE operand, and a plain one that copies (a
             primitive, a VALUE CLASS, a STRUCT), pass; `[]` takes an index and is out of scope.
    Errors:  E2170 at the first plain operand that owns (an array, owning text, a type parameter, an
             interface, or a handle class), fatal, so the build fails. With no CES engine, a
             ValueError.

    `a < b` lowers to `a->__op_lt__(b)`; a plain parameter OWNS, so the expression consumed `b` and
    a later read of `b` dereferenced null — the use-after-move check sees an operator, not a
    consuming call. An operator reads its operand, so the mode that says so is required.
    """
    if c.is_value_class:
        return
    src = getattr(c, "source_file", "") or ""
    tparams = set(getattr(c, "type_params", None) or [])
    for m in c.methods or []:
        if m.name not in _OPERATOR_METHODS:
            continue
        for p in getattr(m, "params", None) or []:
            if _param_mode(p) != "plain":
                continue
            t = p.type
            name = getattr(t, "name", "")
            decl = classes_by_name.get(name)
            owning = (
                getattr(t, "is_array", False)
                or getattr(t, "fixed_dims", None)
                or name in _OWNING_TEXT
                or name in tparams
                or name in interfaces_by_name
                or (decl is not None and not decl.is_value_class)
            )
            if not owning:
                continue
            sym = m.name  # e.g. __op_lt__
            detail = (
                f"`{c.name}`'s operator method `{sym}` takes `{p.name}` plain, "
                f"so the expression would consume its right operand; declare it "
                f"`REFERENCE {_tn(t)} {p.name}`"
            )
            if ces._ces:
                ces._ces.report_fatal(
                    2170,
                    src,
                    getattr(p, "line", 0) or getattr(m, "line", 0) or 0,
                    getattr(p, "col", 0) or 0,
                    detail=detail,
                    at=p if getattr(p, "line", 0) else m,
                )
            raise ValueError(f"[E2170] {detail}")


def _check_param_modes_match(
    c: "ClassDecl", interfaces_by_name: dict, classes_by_name: dict, h
) -> None:
    """Does:    requires a method that implements an interface method or overrides a parent-class
             method to take each parameter in the SAME mode as that slot (E6097,
             I.I.vi(a.iii)): the parameter-mode twin of E6094, walking the same slots in the same
             order.
    When:    diagnose_oop, per class.
    Expects: c: the ClassDecl. interfaces_by_name: the interfaces table. classes_by_name: unused. h:
             the type hierarchy, or None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   skips AUTO methods; matches a slot by name and parameter types, the nearest ancestor
             first.
    Errors:  E6097 (through _compare), fatal, so the build fails.

    A caller holding the interface sees only the slot. When the modes differ the
    implementation is written against a contract no caller signs: it may keep
    or write what it was only lent. Without this check the C++ ABI papers over
    the difference for interface slots (a forced borrow), and an `equals` /
    `isLessThan` implementer could disagree with its contract and still build.
    """
    src = getattr(c, "source_file", "") or ""

    def _compare(m, slot, owner_kind: str, owner: str) -> None:
        """Does:    compares each parameter's mode with its slot's.
        When:    _check_param_modes_match, per matched slot.
        Expects: m: the MethodDecl. slot: the slot's signature. owner_kind: "class" or "interface".
                 owner: the slot owner's name.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing when every mode matches.
        Errors:  E6097 at the first parameter whose mode differs, fatal, so the build fails. With no
                 CES engine, a ValueError.
        """
        for mp, sp in zip(getattr(m, "params", None) or [], getattr(slot, "params", None) or []):
            got, want = _param_mode(mp), _param_mode(sp)
            if got == want:
                continue
            detail = (
                f"`{c.name}.{m.name}` implements {owner_kind} `{owner}`'s "
                f"`{m.name}`, whose parameter `{sp.name}` is {want}; "
                f"`{mp.name}` here is {got} — declare it {want}"
            )
            if ces._ces:
                ces._ces.report_fatal(
                    6097,
                    src,
                    getattr(mp, "line", 0) or getattr(m, "line", 0) or 0,
                    getattr(mp, "col", 0) or 0,
                    detail=detail,
                    at=mp if getattr(mp, "line", 0) else m,
                )
            raise ValueError(f"[E6097] {detail}")

    # (message spelling, ClassDecl) per ancestor, nearest first.
    ancestors = (
        [
            (h.display_name(key), declaration)
            for key, declaration in h.class_ancestor_declarations(c.name)
        ]
        if h is not None
        else []
    )
    for m in c.methods or []:
        if getattr(m, "is_auto", False):
            continue
        mine = [_tn(p.type) for p in (getattr(m, "params", None) or [])]
        for anc, parent in ancestors:
            hit = next(
                (
                    pm
                    for pm in (getattr(parent, "methods", None) or [])
                    if pm.name == m.name and [_tn(p.type) for p in (pm.params or [])] == mine
                ),
                None,
            )
            if hit is None:
                continue
            _compare(m, hit, "class", anc)
            break
        for raw in _supertype_refs(c, "implements"):
            iface = _declared(interfaces_by_name, raw)
            if iface is None:
                continue
            tparams = list(getattr(iface, "type_params", None) or [])
            mapping = dict(zip(tparams, [_head(a) for a in (raw.params or [])]))
            for owner, sig, hop_map in _iface_contract(iface, interfaces_by_name, mapping):
                if sig.name != m.name:
                    continue
                want_p = [hop_map.get(_tn(p.type), _tn(p.type)) for p in (sig.params or [])]
                if want_p != mine:
                    continue
                _compare(m, sig, "interface", owner.name)


def _check_override_keyword_hygiene(
    c: "ClassDecl", classes_by_name: dict, interfaces_by_name: dict, h
) -> None:
    """Does:    enforces the OVERRIDE-keyword contract (I.K.vi.c): OVERRIDE marks the
             reimplementation of a *concrete* parent method and is required there (W7020 when
             absent); implementing an *abstract* parent method or an *interface* method fulfils a
             contract, so OVERRIDE there is forbidden (E6022).
    When:    diagnose_oop, per class.
    Expects: c: the ClassDecl. classes_by_name: unused. interfaces_by_name: the interfaces table. h:
             the type hierarchy.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a class with no parent and no interface. W7020 is reported only with a
             CES engine.
    Errors:  W7020, a warning (the absence where a reimplementation was intended is a latent bug the
             warning catches); E6022, fatal, so the build fails, and a ValueError with no CES
             engine.

    Matching is by method NAME (as E6006 does) up the class EXTENDS chain and
    across the implemented-interface chains — an overload that merely shares a
    name with an inherited method is the rare case and only ever yields an
    advisory W7020, never the blocking E6022.
    """
    has_parent = class_parent_ref(c) is not None
    ifaces = interface_names(c)
    if not has_parent and not ifaces:
        return
    # Concrete vs abstract method names inherited up the class chain.
    concrete_parent: set[str] = set()
    abstract_parent: set[str] = set()
    # Each ancestor's declaration, nearest first.
    for _ancestor_key, parent in h.class_ancestor_declarations(c.name):
        for m in getattr(parent, "methods", []) or []:
            (abstract_parent if getattr(m, "is_abstract", False) else concrete_parent).add(m.name)
    # Interface method names (walking each implemented interface's EXTENDS chain)
    # are contracts to fulfil, exactly like abstract methods.
    iface_methods: set[str] = set()
    seen_i: set[str] = set()
    stack = list(ifaces)
    while stack:
        iname = stack.pop()
        if not iname or iname in seen_i:
            continue
        seen_i.add(iname)
        idecl = interfaces_by_name.get(iname)
        if idecl is None:
            continue
        for m in getattr(idecl, "methods", []) or []:
            iface_methods.add(m.name)
        stack.extend(interface_names(idecl))
    contract = abstract_parent | iface_methods
    for m in c.methods:
        name = m.name
        is_ovr = getattr(m, "is_override", False)
        if name in concrete_parent:
            # OVERRIDE required for a concrete reimplementation → W7020 if absent.
            if not is_ovr and ces._ces:
                ces._ces.report_warning(
                    7020,
                    getattr(c, "source_file", "") or "",
                    getattr(m, "line", 0) or 0,
                    getattr(m, "col", 0) or 0,
                    detail=(
                        f"`{c.name}.{name}` reimplements a concrete "
                        f"inherited method — mark it OVERRIDE"
                    ),
                    at=m,
                )
        elif name in contract and is_ovr:
            # OVERRIDE forbidden when fulfilling an abstract/interface contract.
            # SPANS: both arms reported at col 0 with no `at=`, so
            # the developer got a bare `file:210:0` and no caret for a keyword
            # diagnostic whose entire remedy is "delete this word" — the one
            # case where pointing AT the word is the whole message.
            _src = _contract_source(name, abstract_parent, iface_methods)
            if ces._ces:
                ces._ces.report_fatal(
                    6022,
                    getattr(c, "source_file", "") or "",
                    getattr(m, "line", 0) or 0,
                    getattr(m, "col", 0) or 0,
                    detail=(
                        f"`{c.name}.{name}` fulfils {_src}, so it "
                        f"implements a contract rather than replacing "
                        f"an implementation — remove OVERRIDE"
                    ),
                    at=m,
                )
            raise ValueError(
                f"[E6022] Method `{name}` on `{c.name}` implements an abstract "
                f"or interface method — OVERRIDE is forbidden there (it fulfils a "
                f"contract, it does not replace an implementation). Remove OVERRIDE."
            )


def _bare_name(raw: str) -> str:
    """Does:    strips an EXTENDS/IMPLEMENTS entry to its bare type name: drops a `mod::` qualifier
             and a `<T>` / `[T]` / ` OF T` generic tail.
    When:    no caller in the compiler or its tests.
    Expects: raw: the entry as written.
    Returns: the bare name; a template instance's generated name unchanged, since an instance keeps
             its whole name (declaration_key).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if template_names.is_instance_name(raw):
        return raw  # an instance keeps its whole name — declaration_key
    s = str(raw).split("::")[-1]
    for sep in ("<", "[", " "):
        s = s.split(sep, 1)[0]
    return s.strip()


# ── E6073 — ABSTRACT CLASS must declare >=1 ABSTRACT METHOD ───────────


def _check_abstract_class_has_abstract_method(c: "ClassDecl") -> None:
    """Does:    requires an ABSTRACT CLASS to declare at least one ABSTRACT METHOD (E6073).
    When:    diagnose_oop, per class.
    Expects: c: the ClassDecl.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a class that is not abstract.
    Errors:  E6073, fatal, so the build fails. With no CES engine, a ValueError.

    A class with no unfilled slots has no reason to be abstract — use a regular CLASS. The rule also
    guarantees the emitted C++ always carries a pure-virtual, so the ABC is non-instantiable by
    construction.
    """
    if not getattr(c, "is_abstract", False):
        return
    if any(getattr(m, "is_abstract", False) for m in c.methods):
        return
    if ces._ces:
        ces._ces.report_fatal(
            6073, getattr(c, "source_file", "") or "", getattr(c, "line", 0) or 0, 0
        )
    raise ValueError(
        f"[E6073] ABSTRACT CLASS `{c.name}` declares no ABSTRACT METHOD — "
        f"an abstract class must have at least one unfilled slot."
    )


# ── E6074 — ABSTRACT METHOD only inside an ABSTRACT CLASS ─────────────


def _check_abstract_method_placement(c: "ClassDecl") -> None:
    """Does:    requires an ABSTRACT METHOD to appear only inside an ABSTRACT CLASS (E6074): a
             concrete class must supply a body for every method it declares.
    When:    diagnose_oop, per class.
    Expects: c: the ClassDecl.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an abstract class.
    Errors:  E6074 at the first abstract method, fatal, so the build fails. With no CES engine, a
             ValueError.
    """
    if getattr(c, "is_abstract", False):
        return
    for m in c.methods:
        if getattr(m, "is_abstract", False):
            if ces._ces:
                ces._ces.report_fatal(
                    6074,
                    getattr(m, "source_file", "") or getattr(c, "source_file", "") or "",
                    getattr(m, "line", 0) or 0,
                    0,
                )
            raise ValueError(
                f"[E6074] Method `{m.name}` is ABSTRACT but its class "
                f"`{c.name}` is not an ABSTRACT CLASS."
            )


# ── E6075 — ABSTRACT CLASS may not be generic ────────────────────────


def _check_abstract_not_generic(c: "ClassDecl") -> None:
    """Does:    forbids an ABSTRACT CLASS to be a generic template (E6075, V1).
    When:    diagnose_oop, per class.
    Expects: c: the ClassDecl.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a class that is not abstract or has no type parameters.
    Errors:  E6075, fatal, so the build fails. With no CES engine, a ValueError.
    """
    if not getattr(c, "is_abstract", False):
        return
    if getattr(c, "type_params", None):
        if ces._ces:
            ces._ces.report_fatal(
                6075, getattr(c, "source_file", "") or "", getattr(c, "line", 0) or 0, 0
            )
        raise ValueError(
            f"[E6075] ABSTRACT CLASS `{c.name}` may not be generic — "
            f"abstract classes are non-generic in V1."
        )


# ── E6026 — duplicate field name from inherited ──────────────────────


def _check_duplicate_inherited_field(c: "ClassDecl", classes_by_name: dict, h) -> None:
    """Does:    rejects a class field whose name collides with a field declared on any ancestor in
             the EXTENDS chain (E6026): the clash makes `.field` access ambiguous.
    When:    diagnose_oop, per class.
    Expects: c: the ClassDecl. classes_by_name: unused. h: the type hierarchy (the
             ancestor chain, nearest-first).
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a class with no parent or no fields.
    Errors:  E6026 listing every clash, fatal, so the build fails. With no CES engine, a ValueError.
    """
    if class_parent_ref(c) is None:
        return
    own_field_names = {f.name for f in (c.fields or [])}
    if not own_field_names:
        return
    inherited_field_to_ancestor: dict[str, str] = {}
    # Each ancestor's declaration comes with its key; `anc` is how a message spells it.
    for ancestor_key, parent in h.class_ancestor_declarations(c.name):
        anc = h.display_name(ancestor_key)
        for pf in getattr(parent, "fields", []) or []:
            inherited_field_to_ancestor.setdefault(pf.name, anc)
    clashes = sorted(
        f"{name} (inherited from {anc})"
        for name, anc in inherited_field_to_ancestor.items()
        if name in own_field_names
    )
    if not clashes:
        return
    if ces._ces:
        ces._ces.report_fatal(
            6026, getattr(c, "source_file", "") or "", getattr(c, "line", 0) or 0, 0
        )
    raise ValueError(
        f"[E6026] Class `{c.name}` declares field name(s) that "
        f"conflict with inherited fields: {', '.join(clashes)}."
    )


# ── E6003 — STRUCT fields must be value-typed ───────────────────────


def _vouch_struct_plain(program, struct) -> None:
    """Does:    records STRUCT_FIELDS_PLAIN on a STRUCT: E6003 passed, and
             every field's resolved type is a primitive, an enum, a STRUCT or an always-present type
             such as String / ByteBuffer — or an array, whose elements E6003 leaves to the array
             rules.
    When:    diagnose_oop, per STRUCT, after _check_struct_field_types.
    Expects: program: the analyzed Program, with its resolved declared types. struct: the
             StructDecl.
    Returns: nothing.
    Mutates: the program's proofs.
    Fails:   does nothing when there is no verdict ledger, the claim is not outstanding, a field has
             no type, or a field's type is not proven or not plain. Visibility modifiers are the
             parser's (E6030, fatal).
    Errors:  never.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(struct)
        or "STRUCT_FIELDS_PLAIN" not in ledger.entry_of(struct).outstanding
    ):
        return
    from compiler.analyze.acceptance.proof import is_proven
    from compiler.common.resolved_type import TypeKind

    declared = getattr(program, "resolved_declared_types", None) or {}
    for f in struct.fields:
        t = f.type
        if t is None:
            return
        if t.is_array or t.fixed_dims or t.is_sso or t.is_storage:
            continue
        resolved = declared.get(t.nid)
        if not is_proven(resolved):
            return
        if not (
            resolved.kind in (TypeKind.PRIMITIVE, TypeKind.ENUM, TypeKind.STRUCT)
            or (
                resolved.decl is not None
                and resolved.decl.name in primitives.always_present_type_names()
            )
        ):
            return
    from compiler.analyze.acceptance.obligations import STRUCT_FIELDS_PLAIN
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, struct, STRUCT_FIELDS_PLAIN, "oop")


def _check_struct_field_types(struct, classes_by_name: dict, interfaces_by_name: dict) -> None:
    """Does:    rejects a STRUCT field whose type is a class or an interface (E6003): a STRUCT is a
             value shape with memberwise copy semantics, and class-typed fields break that contract.
    When:    diagnose_oop, per STRUCT (top-level and nested).
    Expects: struct: the StructDecl. classes_by_name, interfaces_by_name: the tables.
    Returns: nothing.
    Mutates: nothing.
    Fails:   skips a field with no type, an unknown (`?`) or foreign type, `String` (allowed per
             catalog: a kernel class with value semantics from the consumer's perspective), and an
             array-shaped field (an array of primitives is value-typed by element).
    Errors:  E6003 at the first such field, fatal, so the build fails. With no CES engine, a
             ValueError.
    """
    for f in getattr(struct, "fields", []) or []:
        t = getattr(f, "type", None)
        if t is None:
            continue
        name = getattr(t, "name", None)
        if name in (None, "?", "String"):
            continue
        # Skip FOREIGN-typed sentinel fields.
        if name == "__foreign__":
            continue
        # Skip array-shaped fields — element-type validity is the
        # blittability cohort's territory, not E6003's.
        if (
            getattr(t, "is_array", False)
            or getattr(t, "fixed_dims", None)
            or getattr(t, "is_sso", False)
            or getattr(t, "is_storage", False)
        ):
            continue
        # Class or interface = object — reject.
        if name in classes_by_name or name in interfaces_by_name:
            if ces._ces:
                ces._ces.report_fatal(
                    6003, getattr(struct, "source_file", "") or "", getattr(f, "line", 0) or 0, 0
                )
            raise ValueError(
                f"[E6003] STRUCT `{struct.name}` field `{f.name}` has "
                f"object type `{name}`; STRUCT fields must be primitive "
                f"/ String / enum / STRUCT (value-typed)."
            )


# ── E6029 — instantiate ABSTRACT ─────────────────────────────────────


def _check_create_abstract(
    expr: CreateExpr, classes_by_name: dict, source_file: str = "", current_module: str = ""
) -> None:
    """Does:    rejects a CREATE (or a PANIC's error) of a class that cannot be built: a SINGLETON
             or NAMESPACE (E6070), the kernel's root `Error` outside the kernel (E6029,
             `error_root`), or an abstract class (E6029).
    When:    diagnose_oop, per CreateExpr and PanicStmt.
    Expects: expr: the CreateExpr or PanicStmt. classes_by_name: the classes table. source_file: the
             node's file. current_module: the module being compiled, for the `Error` exemption in
             the kernel.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a node with no class name or a class that does not resolve.
    Errors:  E6070, E6029, each fatal, so the build fails. With no CES engine, a ValueError.

    The target is looked up by its name and its own qualifier (`_declared`), so a qualified
    `CREATE dep::X()` reaches that module's class.
    """
    name = expr.qualified_class_name
    if not name:
        return
    # The target in the module its qualifier names (this module's own included), or
    # the bare, local-first class.
    target = _declared(classes_by_name, _CreateTarget(expr.class_name, expr.class_namespace))
    if target is None:
        return  # unresolved — skip
    # A SINGLETON / NAMESPACE has no constructible instance. Nothing else gates
    # CREATE here (E6029 is abstract-only; the arity check skips no-INIT classes),
    # so it would fall through to a raw clang error. Reject with a located diagnostic.
    if getattr(target, "is_singleton", False) or getattr(target, "is_namespace", False):
        kind = "SINGLETON" if getattr(target, "is_singleton", False) else "NAMESPACE"
        how = "call its methods with `->`" if kind == "SINGLETON" else "reach members with `.`"
        if ces._ces:
            ces._ces.report_fatal(6070, source_file, getattr(expr, "line", 0) or 0, 0)
        raise ValueError(
            f"[E6070] Cannot instantiate {kind} `{name}` — it has no "
            f"constructible instance ({how})."
        )
    # The kernel's root `Error` is concrete only so its subclasses can be
    # declared without an ABSTRACT METHOD; a program raises a subclass, never
    # the root itself (I.M.ii (a)). The kernel declares the class, so it is exempt.
    if _is_kernel_root_error(target, classes_by_name) and current_module != "ENVZN":
        if ces._ces:
            ces._ces.report_fatal(
                6029, source_file, getattr(expr, "line", 0) or 0, 0, situation="error_root"
            )
        raise ValueError(
            f"[E6029] Cannot instantiate `{name}` — Error is the root of the error "
            f"hierarchy; raise or create one of its subclasses."
        )
    if not getattr(target, "is_abstract", False):
        return
    if ces._ces:
        ces._ces.report_fatal(6029, source_file, getattr(expr, "line", 0) or 0, 0)
    raise ValueError(
        f"[E6029] Cannot instantiate abstract class `{name}` — "
        f"only concrete subclasses can be created."
    )
