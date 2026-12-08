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
#   tables built by `compiler.symbols`. Each check fires as a raw
#   `raise ValueError(f"... E{code} ...")` so `bin/tests/harness.py`
#   can extract the code via `_CODE_RE` for pass-unit testing.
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
# ── Detection-site layout ────────────────────────────────────────────────────
#   `diagnose_oop(program)` is the single public entry. It walks
#   every ClassDecl for E6007 + E6011 and every method/INIT body
#   (via the `_walk_expr` recursion shared with `expr_diagnostics`)
#   for E6029. `program.symbols.classes` is required — when missing,
#   the pass is a no-op (single-file harness mode without a symbol
#   pass attached).
#
#   Per-class recovery (Bug #98 follow-up): each class walk is wrapped
#   in try/except RecoverableError so one bad class doesn't hide
#   errors in sibling classes. The diagnostic was already printed at
#   its origin; we continue silently.
# ─────────────────────────────────────────────────────────────────────────────
"""OOP class-table diagnostics (E6007 / E6011 / E6029).

CES gate cohort C2. Consumes `program.symbols.classes` (built by
`compiler.symbols.build_symbol_tables`) and walks `program.classes`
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
# DEAD-CANDIDATE 2026-10-07 — BinaryExpr, UnaryExpr: used only by the retired CREATE walker.

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program, ClassDecl


def diagnose_oop(program: "Program", index=None) -> None:
    """Public entry for cohort C2 OOP diagnostics. No-op when the
    symbol table is missing."""
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    classes_by_name = tables.classes
    interfaces_by_name = getattr(tables, "interfaces", {}) or {}
    groups_by_name = getattr(tables, "groups", {}) or {}
    h = tables.hierarchy or build_type_hierarchy(tables)  # L1 hierarchy (Phase 2b)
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
    # class (`nested_decls`) is a STRUCT too (gh #565).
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
    # index (Phase 7 step 5). The walk this replaces visited METHOD and INIT
    # bodies through a list of statement and expression fields, so a CREATE in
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
    """E6007: a class declares `EXTENDS Parent` where Parent is
    marked FINAL. Final classes are leaf-only by design."""
    parent_ref = class_parent_ref(c)
    if parent_ref is None:
        return
    # A PRIMITIVE or its backing value class is E6089's, not this check's.
    # `String`, `Number`, `Complex` and `Decimal128` are all declared FINAL in
    # the kernel, so this fired first and said "cannot extend a FINAL CLASS" —
    # true, but it names the wrong property: the base is not merely final, it
    # is not a class the developer may name at all. The specific diagnosis
    # wins. (2026-09-03.)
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
        # SPANS PROTOCOL (#15): the subject is the PARENT NAME, and
        # `ClassDecl.extends_ref` carries its token span (added 2026-09-03).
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
    """E6011: a subclass whose parent class declares an INIT taking
    one or more parameters must call `SUPER(...)` as the first
    statement of its own INIT body.

    Kernel base classes with implicit / zero-parameter INITs (e.g.
    `Error` with the no-arg default) are skipped automatically —
    their `parent.init` is either None or has empty `params`, and
    omitting SUPER is the canonical pattern (memory:
    `feedback_no_copy_constructors`, `bin/tests/test_passes.py`
    Error-subclass tests).
    """
    parent_ref = class_parent_ref(c)
    if parent_ref is None:
        return
    parent = h.parent_class_decl(c.name)
    if parent is None:
        # A parent in another module (lens lowering Phase 3, step 2, F9): it was
        # skipped, and clang's missing default constructor was the only check.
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

# DEAD-CANDIDATE 2026-09-14 (gh #300) — the blanket exemption below.
#
# It waved every kernel marker interface past E6020 on the stated grounds that
# "dedicated cascades" enforced them. That was not true for the case that
# matters: a class naming one of these in IMPLEMENTS and declaring NONE of its
# methods was accepted in silence. Probed 2026-09-14 — `CLASS Widget IMPLEMENTS
# Comparable {}` with no `isLessThan` compiled clean, and so did the same shape
# for Cloneable, Hashable, Equatable, Readable and Writable. Swap in a
# user-declared interface and E6020 fires at once, which is what proves the
# exemption (not a missing check) was the cause.
#
# It surfaced through gh #300: `Array[T]`'s qualifier admits Cloneable-but-not-
# Comparable classes, `sort()` has no ordering for them, and the obvious repair
# — add `Comparable` to the class's IMPLEMENTS — was accepted WITHOUT the
# method, so the type-arg check went quiet while the contract stayed unmet. The
# missing method then reappears as a clang error inside a kernel header.
#
# Commented out rather than deleted, per the two-step removal rule: the full
# suite must run green against its absence before the lines go.
#
# _BUILTIN_MARKER_INTERFACES: frozenset[str] = frozenset({
#     "Cloneable", "Hashable", "Equatable", "Comparable", "TaskStarter",
#     "Iterator", "BidirectionalIterator", "Iterable", "Readable", "Writable",
# })


def _split_supertype(raw: str) -> tuple[str, list[str]]:
    """`Comparable<DateTime>` / `Comparable[T]` / `Comparable OF K` →
    `("Comparable", ["DateTime"])`.

    Since gh #220 the only caller is `_ref_from_fused`, the fallback for a decl
    that carries the fused string but no edge `TypeRef`s. Every check reads the
    edge through `_supertype_refs`; nothing re-parses the spelling to learn an
    argument any more.

    The parser normalises the `OF` form into the angle form when it builds
    `ClassDecl.implements` (`decl_class.py:_consume_parent_generic_args`), so
    the angle branch is the live one — the other two are accepted because this
    string is also read back from `ENVZN.headers`, which writes the bracket
    form (`INTERFACE Comparable[T]`).
    """
    raw = (raw or "").strip()
    m = re.match(r"^([A-Za-z_][\w:]*)\s*(?:<(.*)>|\[(.*)\]|\s+OF\s+(.*))?$", raw)
    if not m:
        return raw, []
    tail = m.group(2) or m.group(3) or m.group(4) or ""
    return m.group(1), _split_top_level(tail)


def _split_top_level(tail: str) -> list:
    """Split a type-argument list on TOP-LEVEL commas only.

    A type argument may itself be parameterised since 2026-09-15
    (`Equatable<Dictionary<K, V, H>>`), so a plain `tail.split(",")` tears the
    nested list apart — it returned `['Dictionary<K', 'V', 'H>']`, three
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
    """A fused supertype spelling (`Comparable<Node<K, V>>`) as the `TypeRef` tree
    the parser builds for the same clause — `name` the head, `params` the
    arguments, nested. FALLBACK ONLY: a decl built outside `parse_class` /
    `parse_interface` (synthesis, tests) has the string and no refs. The head
    keeps a `mod::` qualifier in `name`, which is how the parser's edge refs carry
    it too, so `_head` reads both the same way."""
    base, args = _split_supertype(raw)
    return TypeRef(base, params=[_ref_from_fused(a) for a in args])


def _supertype_refs(decl, which: str) -> list:
    """The IMPLEMENTS (`which="implements"`) or EXTENDS (`"extends"`) edges of a
    class or interface as `TypeRef`s, in declaration order.

    gh #220: the parser keeps every argument, nested, in the edge ref's `params`,
    so this is the one place a check learns what an edge names. Read through
    compiler/common/supertype_edges.py (Phase 8 of 11, step 6a), which raises on a
    declaration whose refs are missing rather than rebuilding them from the fused
    strings. An edge RETARGET pointed at an INSTANCE (`ENVZN:Comparable[m:Widget]`)
    is a ground type whose whole symbol is its name: its ref has no arguments left
    to bind, and every table keys it by that symbol.
    """
    return class_interface_refs(decl) if which == "implements" else parent_refs(decl)


def _head(ref) -> str:
    """An edge ref's head as the checks key on it: `mod::Name` when the ref was
    qualified, else the bare name. The parser puts an ARGUMENT's qualifier in
    `namespace` (as `parse_type` does) and leaves a HEAD's in `name`; this reads
    either, and reproduces exactly the base string `_split_supertype` returned."""
    ns = getattr(ref, "namespace", None)
    name = getattr(ref, "name", "") or ""
    return f"{ns}::{name}" if ns else name


def _declared(table, ref):
    """The declaration an edge ref names in `table` (a symbol table of one kind):
    a qualified ref is that module's declaration, an unqualified one the bare,
    local-first entry. Never a joined-key lookup (Phase 8 of 11, step 6b)."""
    if ref is None:
        return None
    namespace = getattr(ref, "namespace", None)
    if namespace and hasattr(table, "declared_by"):
        return table.declared_by(ref.name, namespace)
    return table.get(getattr(ref, "name", "") or "")


def _is_kernel_root_error(target, classes_by_name) -> bool:
    """Whether `target` is the kernel's `ENVZN::Error`, the root of the error hierarchy."""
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
    """A supertype `TypeRef` in ENVZN spelling, nested arguments included —
    `Comparable[Node[K, V]]`, never `Comparable[Node<K, V>]`."""
    return render_edge(ref, brackets="[]")


def _render_supertype(raw) -> str:
    """The supertype as ENVZN SPELLS IT — `Comparable[Widget]`, never
    `Comparable<Widget>`.

    `ClassDecl.implements` / `.extends` hold the parser's NORMALISED form, and
    that form uses ANGLE brackets: `_consume_parent_generic_args` rewrites both
    `Comparable[Widget]` and `Comparable OF Widget` into `Comparable<Widget>`
    for the benefit of the C++ emitter, which is the only consumer that wants
    them. A diagnostic is the other kind of consumer entirely — it quotes the
    string back at the developer, who then reads C++ syntax for a language that
    has none of it and cannot paste the suggestion into their source.

    So every user-facing mention of a supertype goes through here. Bare names
    pass through untouched; the `OF` spelling normalises to the bracket form
    rather than being preserved, because one canonical rendering beats echoing
    whichever of the two the developer happened to type.

    NESTED arguments render the same way since gh #220 (`Comparable[Node[K, V]]`).
    Before it the inner argument was still fused text and leaked its angle
    brackets. Accepts an edge `TypeRef` or a fused string.
    """
    return _render_ref(_ref_from_fused(raw) if isinstance(raw, str) else raw)


# DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a) — `_supertype_refs` reads the edge
# refs through compiler/common/supertype_edges.py, so nothing normalises the fused
# EXTENDS string any more; remove after a clean full-suite run.
# def _extends_list(decl) -> list:
#     """The EXTENDS targets of `decl` as a list, whichever shape it carries.
#
#     `InterfaceDecl.extends` became a `list[str]` on 2026-09-14 (I.K.ii(a): an
#     interface may extend one or more parents); `ClassDecl.extends` is still a
#     single `str`, and one parent class remains the rule. A headers-parsed or
#     synthesised decl can still arrive with the string shape, so normalise
#     rather than assume which side called.
#     """
#     raw = getattr(decl, "extends", None) or []
#     return [raw] if isinstance(raw, str) else list(raw)


def _tn(t) -> str:
    """A TypeRef's bare name, or "" — never raises on a missing slot."""
    return getattr(t, "name", "") or "" if t is not None else ""


def _same_type(want: str, got: str) -> bool:
    """One type, as conformance compares them: the same name, or one use spelled
    two ways (M2/M6, #76 §6.3.1) — a generic spelling (`ReferenceIterator`, the
    interface's own `ReferenceIterator OF K`) against the instance RETARGET named
    (`ENVZN:ReferenceIterator[ENVZN:BinaryWord]`), which run 1 compared by head
    and admitted. Two instances, or two authored names, compare exactly."""
    if want == got:
        return True
    if template_names.is_instance_name(want) == template_names.is_instance_name(got):
        return False
    return template_uses.head(want) == template_uses.head(got)


def _iface_contract(
    iface, interfaces_by_name: dict, mapping: dict | None = None, seen=None
) -> list:
    """Every method an interface obliges as `(owner, sig, mapping)`, INCLUDING
    those inherited through its EXTENDS chain.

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
    kernel code (found 2026-09-15 on ChainedHashDictionary).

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
    # EVERY parent, not the first (I.K.ii(a), 2026-09-14). `seen` makes the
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
    """name → [MethodDecl], walking the EXTENDS chain.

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
    """Is a value of type `src` acceptable where `dst` is declared?

    This is what makes COVARIANT RETURN legal, and the kernel depends on it
    throughout: `INTERFACE Cloneable { METHOD clone() RETURNS Cloneable }`, and
    all ~30 kernel implementers return their OWN type. Requiring the declared
    return name verbatim would reject every one of them.

    `src` is the spelling compared against `dst`; `source_ref`, when the walk
    reached `src` through a supertype edge, is that edge's ref, which the lookup
    reads so a qualified parent resolves in its own module.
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
    """Does class method `m` satisfy interface slot `sig`?

    `mapping` substitutes the interface's type parameters with the arguments
    the class supplied — `IMPLEMENTS Equatable OF String` turns the declared
    `equals(T other)` into `equals(String other)` before anything is compared.
    Without it every parametric implementer in the kernel reads as a mismatch.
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
    """E6020 / E7010 — every interface a class IMPLEMENTS must be met in full.

    E6020  a declared method is absent from the class.
    E7010  a method of that name exists but no overload matches the declared
           signature, once the interface's type parameters are substituted.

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
        # #15 spans — `implements_refs` is parallel to `implements` by index and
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
    """EXTENDS_INTERFACES_ONLY (Phase 9 of 11, step 4)."""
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
    """E6035: `INTERFACE I EXTENDS X` — X must itself be an INTERFACE,
    not a CLASS or GROUP. Cross-module / unresolved parents pass
    through (no symbol-table entry to disambiguate)."""
    # EVERY parent is checked independently (I.K.ii(a), 2026-09-14) — one bad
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
    """The part of a signature a CALL SITE has to resolve on: the method name
    and its parameter types. NOT the return type — two methods differing only
    in return are exactly the pair no call can choose between, which is why
    the return is compared separately as the conflict."""
    return (
        sig.name,
        tuple(mapping.get(_tn(p.type), _tn(p.type)) for p in (getattr(sig, "params", None) or [])),
    )


def _check_parametric_type_args(
    owner, raw: TypeRef, at, classes_by_name: dict, interfaces_by_name: dict
) -> None:
    """E6092, the ARGUMENT half — a type argument that is itself a parametric
    head must carry its own arguments.

    `_check_one_interface_parent` and `_check_implements_completeness` check
    that the interface BEING NAMED is fully applied. Neither looked at what was
    passed TO it, so `IMPLEMENTS Comparable OF CollisionNode` — where
    `CollisionNode` is itself `[K, V, HASH]` — passed every analyzer check and
    emitted `Comparable<CollisionNode>`: a template used without arguments,
    which clang rejects inside a kernel header. Same rule, other half.
    (2026-09-15. The grammar gained the nested form the same day; before it,
    this was unwritable and so unenforceable.)

    AT EVERY DEPTH (gh #220, 2026-09-24). An argument that was itself applied
    used to be skipped as "already applied", and its own arguments were never
    looked at — so `IMPLEMENTS Comparable OF Box[CollisionNode]` passed, one
    level below the case above, with the same clang-rejected template at the
    end. The argument list was a string then, and recursing meant re-parsing it;
    the edge ref carries it as a tree, so the rule now descends. The message
    names the IMMEDIATE enclosing argument (`Box[CollisionNode]`), which at the
    top level is the edge itself, so the existing wording is unchanged there.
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
    """E6091 — two extended interfaces declaring the same method incompatibly.

    The locked rule (2026-09-14), and the three shapes that are NOT conflicts:

      * THE DIAMOND. The same contract reached by two paths — identical name,
        identical parameter types, identical return — is ONE contract; keep it
        and say nothing. `Dictionary EXTENDS Cloneable, Comparable` where
        `Comparable` also extends `Cloneable` is the ordinary case, not an
        error.
      * OVERLOADS. Same name, DIFFERENT parameter types, is an overload set,
        which the language already has (`String` declares `hash()` and
        `hash(uint64)`). A call site resolves it on the arguments.
      * THE AUTO-NARROWED `clone()`. I.K.ix(e) has the compiler SYNTHESISE a
        covariant `clone()` returning the child interface for anything
        extending `Cloneable`. A return-type difference on `clone` is that
        synthesis, not a clash, so `clone` is exempt from the return check.

    What remains is the real conflict: same name, same parameter types, and a
    return type (or `MODIFY` mode) that disagrees. No call site can choose
    between those, so the child interface cannot be honoured by any class.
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
    # The edge ref's head, namespace prefix stripped (`std::I` → `I`); its
    # arguments are `parent.params`, never a suffix to cut off (gh #220).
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
        # #15 spans — `extends_refs` is parallel to `extends` BY INDEX, so the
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
    """E6006: a concrete subclass must implement every abstract method
    inherited from its ancestor chain. An abstract subclass is allowed
    to leave abstract methods unimplemented (they propagate further
    down the chain).

    IMPLEMENTED, not merely NAMED (2026-09-14, Brian). This check matched on
    method NAME alone — the same shape that let a class satisfy an interface
    with a method of the right name and the wrong signature. An ABSTRACT METHOD
    is a contract exactly as an interface method is, so it is held to the same
    rule and shares the same matcher (`_fulfils`): parameter types must agree,
    and the return type must be the declared one or a subtype of it.

    Two further corrections fall out of using the shared index:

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
    # Phase 2b: abstract methods inherited up the EXTENDS chain, via the owned
    # hierarchy. class_ancestors is nearest-first (matching the old walk order),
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
    # #15 spans — the EXTENDS ref carries the parent name's own range, so the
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
    """The positive branch (Phase 9 of 11, step 4) of E2170: every method of `c`."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    from compiler.analyze.acceptance.obligations import OPERATOR_OPERAND_BY_REFERENCE
    from compiler.analyze.acceptance.proof import vouch

    for m in c.methods or []:
        if ledger.has_entry(m):
            vouch(program, m, OPERATOR_OPERAND_BY_REFERENCE, "oop")


def _contract_resolved(c, interfaces_by_name: dict, h) -> bool:
    """Every slot a class's methods can fill was seen whole: the EXTENDS chain
    resolves to its root, and every interface it IMPLEMENTS — and every interface
    those extend — resolves. The slot rules pass over an edge they cannot resolve,
    so only then does a clean pass of them prove anything."""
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
    """The positive branches of `diagnose_oop`'s per-class checks (Phase 9 of 11,
    step 4): every check passed for `c` and judged every slot — so each method
    carries its slot's MODIFY mode (E6094) and access (E6099 / E6105), OVERRIDE
    marks no contract fulfilment (E6022), and the class-level checks hold."""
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
    """Which contract a method fulfils, for the E6022 detail line. Naming the
    SOURCE is what makes the diagnostic actionable: "remove OVERRIDE" reads as
    arbitrary until the developer is told the method is an interface obligation
    rather than a parent implementation."""
    if name in iface_methods and name in abstract_parent:
        return "an interface method and an inherited ABSTRACT method"
    if name in iface_methods:
        return "an interface method"
    return "an inherited ABSTRACT method"


def _check_modify_mode_matches(
    c: "ClassDecl", interfaces_by_name: dict, classes_by_name: dict, h
) -> None:
    """E6094 (gh #315) — MODIFY is part of a method's public signature
    (I.K.vi(b)), so a method that implements an interface method or overrides
    a parent-class method must carry the SAME mode. Either direction lowers to
    a C++ const mismatch: the method stops overriding, the class stays abstract,
    and clang fails at a CREATE the developer did not write."""
    src = getattr(c, "source_file", "") or ""

    def _fire(m, owner_kind: str, owner: str, slot_modify: bool) -> None:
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
    """A method's access as written: PRIVATE, PROTECTED, INTERNAL, or public."""
    for flag, name in (
        ("is_private", "PRIVATE"),
        ("is_protected", "PROTECTED"),
        ("is_internal", "INTERNAL"),
    ):
        if getattr(m, flag, False):
            return name
    return "public"


def _check_access_matches(c: ClassDecl, interfaces_by_name: dict, classes_by_name: dict, h) -> None:
    """E6099 / E6105 — a method that fills a slot may not narrow its access
    (I.K.iii(b)). An interface publishes its methods to everyone who holds the
    lens, so an implementation is public (E6099); a parent class publishes a
    method at its own access, so an override keeps it or widens it to public
    (E6105). Without this, `Speaks s := CREATE Dog()` reached a PRIVATE
    `Dog.speak` through the lens that `dog->speak()` was refused (lens lowering
    Phase 3, step 1). INTERNAL and PROTECTED are not ordered: trading one for
    the other narrows, and is refused."""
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
    """A parameter's mode as a reader writes it (I.I.vi(a)). Since param-modes
    Phase 2, plain means OWN and is one mode; `MOVE`, its retired
    spelling, no longer parses (E1164)."""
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
    """E2170 (gh #399) — an operator method on a handle class (not a VALUE CLASS)
    takes a non-blittable operand as REFERENCE. `a < b` lowers to
    `a->__op_lt__(b)`; a plain parameter OWNS, so the expression consumed `b` and
    a later read of `b` dereferenced null — the use-after-move check sees an
    operator, not a consuming call. An operator reads its operand, so the mode
    that says so is required. A VALUE CLASS operand copies (Money's plain
    `other` is correct), as does a blittable one; `[]` takes an index and is
    out of scope."""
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
    """E6097 (param-modes G3) — a method that implements an interface method or
    overrides a parent-class method takes each parameter in the SAME mode as
    that slot (I.I.vi(a.iii)). The parameter-mode twin of E6094, and it walks
    the same slots in the same order.

    A caller holding the interface sees only the slot. When the modes differ the
    implementation is written against a contract no caller signs: it may keep
    or write what it was only lent. Until this check the C++ ABI papered over
    the difference for interface slots (gh #151's forced borrow) and the kernel
    built with every `equals` / `isLessThan` implementer disagreeing with an
    edited contract (#338 triage, 2026-09-26)."""
    src = getattr(c, "source_file", "") or ""

    def _compare(m, slot, owner_kind: str, owner: str) -> None:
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
    """The OVERRIDE-keyword contract (I.K.vi.c):

      * `OVERRIDE` marks the reimplementation of a *concrete* parent method and
        is *required* there — its absence on a matched concrete signature is a
        WARNING (**W7020**, non-blocking; the absence where a reimplementation
        was intended is a latent bug the warning catches).
      * Implementing an *abstract* parent method or an *interface* method fulfils
        a contract rather than replacing an implementation, so `OVERRIDE` there
        is forbidden (**E6022**).

    Matching is by method NAME (as E6006 does) up the class EXTENDS chain and
    across the implemented-interface chains — an overload that merely shares a
    name with an inherited method is the rare case and only ever yields an
    advisory W7020, never the blocking E6022."""
    has_parent = class_parent_ref(c) is not None
    ifaces = interface_names(c)
    if not has_parent and not ifaces:
        return
    # Concrete vs abstract method names inherited up the class chain.
    concrete_parent: set[str] = set()
    abstract_parent: set[str] = set()
    # Each ancestor's declaration, nearest first (Phase 8 of 11, step 6b).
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
            # SPANS (2026-09-15): both arms reported at col 0 with no `at=`, so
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
    """Bare type name from an EXTENDS/IMPLEMENTS entry that may be module-
    qualified (`mod::Name`), templated (`Name<T>` / `Name[T]`), or carry an
    `OF T` generic tail."""
    if template_names.is_instance_name(raw):
        return raw  # M1 (§6.3.1): an instance keeps its whole name — declaration_key
    s = str(raw).split("::")[-1]
    for sep in ("<", "[", " "):
        s = s.split(sep, 1)[0]
    return s.strip()


# ── E6073 — ABSTRACT CLASS must declare >=1 ABSTRACT METHOD ───────────


def _check_abstract_class_has_abstract_method(c: "ClassDecl") -> None:
    """E6073: an ABSTRACT CLASS must declare at least one ABSTRACT METHOD.
    A class with no unfilled slots has no reason to be abstract — use a
    regular CLASS. The rule also guarantees the emitted C++ always carries
    a pure-virtual, so the ABC is non-instantiable by construction."""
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
    """E6074: an ABSTRACT METHOD may appear only inside an ABSTRACT CLASS.
    A concrete class must supply a body for every method it declares."""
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
    """E6075: an ABSTRACT CLASS may not be a generic template (V1)."""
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
    """E6026: a class field whose name collides with a field declared
    on any ancestor in the EXTENDS chain. The clash makes
    `.field` access ambiguous and is a compile-time error.

    Phase 2b: ancestor chain via the owned hierarchy (nearest-first)."""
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
    """STRUCT_FIELDS_PLAIN (Phase 9 of 11, step 4): E6003 passed, and every field's
    resolved type is a primitive, an enum, a STRUCT or String / ByteBuffer — or an
    array, whose elements E6003 leaves to the array rules. Visibility modifiers are
    the parser's (E6030, fatal)."""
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
    """E6003: STRUCT fields must be primitives, String, enum, or
    other value-typed (STRUCT). Class / interface field types are
    not allowed — STRUCT is a value-shape with memberwise copy
    semantics and class-typed fields break that contract.

    `String` is explicitly allowed (per catalog) even though it's
    a kernel class — it has value semantics from the consumer's
    perspective. Array-shaped fields are also skipped (an array
    of primitives is value-typed by element).
    """
    for f in getattr(struct, "fields", []) or []:
        t = getattr(f, "type", None)
        if t is None:
            continue
        name = getattr(t, "name", None)
        if name in (None, "?", "String"):
            continue
        # Skip FOREIGN-typed sentinel fields (Bug #22).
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
            # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
            #   or getattr(t, "is_brace", False)):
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
    """E6029: `CREATE AbstractClass(...)` — abstract classes are
    declaration-only. Only concrete subclasses can be instantiated.

    `current_module` lets a target qualified by this module's own name find
    its class: the tables key a dependency's class joined (`dep::X`) but this
    module's classes bare, so `CREATE thisModule::X()` missed every key."""
    name = expr.qualified_class_name
    if not name:
        return
    # The target in the module its qualifier names (this module's own included), or
    # the bare, local-first class (Phase 8 of 11, step 6b).
    # DEAD-CANDIDATE 2026-10-27 (Phase 8 step 6b) — the joined-key lookup and its
    # this-module retry; `declared_by` answers both.
    #     target = classes_by_name.get(name)
    #     if target is None and expr.class_namespace and expr.class_namespace == current_module:
    #         target = classes_by_name.get(expr.class_name)   # this module's own, keyed bare
    target = _declared(classes_by_name, _CreateTarget(expr.class_name, expr.class_namespace))
    if target is None:
        return  # unresolved — skip
    # Bug #310: a SINGLETON / NAMESPACE has no constructible instance — CREATE was
    # ungated (E6029 is abstract-only; the arity check skips no-INIT classes), so
    # it fell through to a raw clang error. Reject with a located diagnostic.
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


# ── DEAD-CANDIDATE 2026-10-07 — the hand-rolled CREATE walker E6029/E6070 used before
# the node index (Phase 7 step 5). Replaced by `nodes_of_kind("CreateExpr")`; remove after
# a clean full-suite run.
# # E6029 — walk every method/INIT body for CreateExpr instantiations.
# for c in program.classes:
#     all_inits = []
#     if c.init is not None:
#         all_inits.append(c.init)
#     all_inits.extend(getattr(c, "extra_inits", []) or [])
#     c_src = getattr(c, "source_file", "") or ""
#     for ii in all_inits:
#         try:
#             _walk_block_for_create(ii.body, classes_by_name, c_src)
#         except RecoverableError:
#             pass
#     for m in c.methods:
#         try:
#             _walk_block_for_create(m.body, classes_by_name, c_src)
#         except RecoverableError:
#             pass
#
# def _walk_block_for_create(stmts: list, classes_by_name: dict,
#                             source_file: str = "") -> None:
#     for s in stmts:
#         _walk_stmt_for_create(s, classes_by_name, source_file)
#
#
# def _walk_stmt_for_create(stmt, classes_by_name: dict,
#                            source_file: str = "") -> None:
#     # Pull every Expr-typed attribute and recurse.
#     for attr in ("expr", "init", "cond", "from_expr", "to_expr", "step",
#                  "iterable", "rhs", "scrutinee", "message"):
#         e = getattr(stmt, attr, None)
#         if e is not None and not isinstance(e, list):
#             _walk_expr_for_create(e, classes_by_name, source_file)
#     for attr in ("args", "values", "exprs"):
#         items = getattr(stmt, attr, None)
#         if items:
#             for e in items:
#                 _walk_expr_for_create(e, classes_by_name, source_file)
#     for attr in ("body", "else_body", "none_body", "finally_body"):
#         block = getattr(stmt, attr, None)
#         if isinstance(block, list):
#             _walk_block_for_create(block, classes_by_name, source_file)
#     for attr in ("if_clause",):
#         clause = getattr(stmt, attr, None)
#         if clause is not None:
#             inner = getattr(clause, "body", None)
#             if inner:
#                 _walk_block_for_create(inner, classes_by_name, source_file)
#             cond = getattr(clause, "cond", None)
#             if cond is not None:
#                 _walk_expr_for_create(cond, classes_by_name, source_file)
#     for attr in ("elif_clauses", "when_clauses", "catch_clauses"):
#         clauses = getattr(stmt, attr, None)
#         if clauses:
#             for cl in clauses:
#                 inner = getattr(cl, "body", None)
#                 if inner:
#                     _walk_block_for_create(inner, classes_by_name, source_file)
#                 cond = getattr(cl, "cond", None)
#                 if cond is not None:
#                     _walk_expr_for_create(cond, classes_by_name, source_file)
#
#
# def _walk_expr_for_create(expr, classes_by_name: dict,
#                            source_file: str = "") -> None:
#     if expr is None:
#         return
#     if isinstance(expr, CreateExpr):
#         _check_create_abstract(expr, classes_by_name, source_file)
#     if isinstance(expr, BinaryExpr):
#         _walk_expr_for_create(expr.left, classes_by_name, source_file)
#         _walk_expr_for_create(expr.right, classes_by_name, source_file)
#         return
#     if isinstance(expr, UnaryExpr):
#         _walk_expr_for_create(expr.expr, classes_by_name, source_file)
#         return
#     for attr in ("obj", "expr", "index"):
#         child = getattr(expr, attr, None)
#         if child is not None:
#             _walk_expr_for_create(child, classes_by_name, source_file)
#     for attr in ("args", "elements"):
#         items = getattr(expr, attr, None)
#         if items:
#             for e in items:
#                 _walk_expr_for_create(e, classes_by_name, source_file)
