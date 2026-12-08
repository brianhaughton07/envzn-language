# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/group_diagnostics.py — GROUP membership closure (#14).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A `GROUP` is a set of TYPE NAMES — the construct for "an interface with no
#   methods", where a member does nothing to belong and the group is declared
#   EXTERNALLY to its elements (I.K.ii(a)). Its members may themselves be
#   groups, so answering "is T a member of G?" needs a transitive closure.
#   This pass computes it once and writes it to `symbols.group_closure`.
#
#       E6080  oop:group-member-unresolved     — member names no known type
#       E6081  oop:group-member-ineligible     — member is not a classifiable type
#       E6082  oop:group-cycle                 — group → group membership cycle
#
#   THE CLOSURE IS A QUERY, NOT A REWRITE. The set RETAINS what was written and
#   adds what is reachable, so both hold at once:
#
#       GROUP Collectable { Numeric, Text, Collectors }
#       Text   ∈ Collectable   → TRUE   (written member)
#       String ∈ Collectable   → TRUE   (via Text)
#
#   A destructive flatten to leaves would make `Text ∈ Collectable` FALSE — false
#   for the very name the developer wrote — and would silently neuter
#   `(EXCEPT Text)`, which I.K.ix(c) permits on a GROUP atom.
#
#   THE WALK FOLLOWS MEMBER NAMES ONLY — never fields, never type arguments.
#   That distinction is load-bearing: I.J.ii(g) makes `Box[T]` the sanctioned
#   breaker for a member-FIELD cycle (`GROUP Expr { … BinaryExpr }` where
#   BinaryExpr holds `Box[Expr]`, documented at Box.ev:7-13). A closure that
#   chased fields or type args would flag the idiom the constitution mandates.
#
#   SCOPE: classification only. Nothing here touches the `std::variant` storage
#   lowering — see docs/specifications-implemented/group-classification-design.md,
#   with storage designed separately in group-storage-design.md (queue #72).
#
# ── What was true before this pass ───────────────────────────────────────────
#   Measured 2026-08-11, not assumed — two of the three were documented wrong:
#     • an unresolved member  → unlocated `ValueError`, full-build only;
#     • an ineligible member  → silently accepted (`GROUP StatusKind
#       { SUCCESS, PARTIAL_SUCCESS, FAILURE }` shipped in the kernel for months
#       naming three things that are not types at all);
#     • a group→group CYCLE   → NOT "silently accepted" as the design doc
#       claimed. It reaches clang as `use of undeclared identifier
#       'EvGroup_Beta'` and surfaces as the generic E9028 with no Envzn
#       location. Silent in the kernel (which never emits group aliases),
#       loud-but-unlocated in a module.
#
#   The cycle check therefore ships WITH the closure rather than after it: a
#   cyclic pair is admitted TODAY precisely because nothing computes a closure,
#   so landing the closure alone would turn a rejected program into a compiler
#   hang. One change, not two.
# ─────────────────────────────────────────────────────────────────────────────
"""GROUP membership closure and its diagnostics — E6080 / E6081 / E6082."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common import primitives
from compiler.analyze.undefined_type_diagnostics import name_resolves
from compiler.analyze.control_flow_scope import index_for

if TYPE_CHECKING:
    from compiler.common.ast_nodes import GroupDecl, Program


def _bare(name: str) -> str:
    """Strip a `mod::` qualifier from a joined name (a `symbols.groups` key, a
    member's written spelling). Membership consumers compare against
    `TypeRef.name` — the bare head — so comparing the two forms unreduced
    answers "no" for a type that IS a member. A `GroupDecl` member no longer
    needs it: the parser stores the qualifier apart (Phase 8 step 4)."""
    return name.rsplit("::", 1)[-1] if "::" in name else name


# ── Reporting: the report and the raise stay TOGETHER, at every site ─────────
#
# Four fire sites repeat three lines each instead of sharing a `_fire(code, …)`
# helper, and that is deliberate — `run_diagnostic_protocol.sh` rejects the
# shared form from BOTH directions:
#
#   * CHECK E counts `report_*` calls whose code is a VARIABLE. A shared helper
#     makes all four codes variable, and CHECK B — which validates a fire-site
#     code against the catalog — can then say nothing about any of them. The
#     sanctioned variable-code sites (`foreign_bind_diagnostics` selecting among
#     E2090–E2097) genuinely COMPUTE which code applies. These do not: each site
#     knows its code statically, so it says so where a grep can see it.
#   * CHECK A requires the `if ces._ces: report_*(…)` guard to sit in the SAME
#     BLOCK as the raise it guards. Moving the raise into a helper leaves a bare
#     `raise` that reaches the developer as uncoded prose.
#
# The two together admit exactly one shape, the one below. E2100 sat with a
# catalog entry, a battery case and a green coverage ratchet while never once
# being emitted; a literal code beside its own raise is what makes that
# detectable.
#
# The catalog `message` stays generic and short (a 12-word cap); the specific
# name — WHICH member is unresolved, WHICH edge closes the cycle — is the only
# part the reader can act on, and `detail` carries it. The `raise` is the
# no-CES-engine fallback the pass-unit harness drives, never a developer path.


# Member kinds that classify a VALUE, and so can be classified BY a group.
# A NAMESPACE is excluded because it has no instances — `x IS Utilities` could
# never be true of one, so admitting it would let a group answer questions about
# things that cannot be values. An ENUM is excluded because nothing uses one as
# a member and admitting it is speculative surface.
_ELIGIBLE = frozenset(
    {"primitive", "class", "struct", "interface", "group", "baked_group", "builtin"}
)

_KIND_PROSE = {
    "namespace": "a NAMESPACE (it has no instances, so no value can be one)",
    "enum": "an ENUM",
    "union": "a UNION (kernel-internal storage, not a classifiable type)",
}


def _member_kind(name: str, tables) -> str:
    """Classify a member name against the merged symbol universe.

    ENUM is tested before GROUP deliberately: `symbols.groups` is polluted with
    nested-decl names, so a type can sit in both tables — and
    `evir/build_ir/type_resolution.py:401` resolves such a type as the ENUM.
    Disagreeing here would let membership accept what resolution then rejects.
    """
    bare = _bare(name)
    if primitives.is_primitive(bare):
        return "primitive"
    if tables is None:
        return "unknown"
    if tables.is_enum(bare):
        return "enum"
    if tables.is_group(bare):
        return "group"
    # A baked group (`Numeric` before the kernel declares it, `Foreign_*`) has
    # no GroupDecl to find; its members live in `primitives.BAKED_GROUP_MEMBERS`.
    if bare in primitives.BAKED_GROUP_NAMES:
        return "baked_group"
    if tables.is_struct(bare):
        return "struct"
    if tables.is_interface(bare):
        return "interface"
    cls = tables.lookup_class(bare)
    if cls is not None:
        return "namespace" if getattr(cls, "is_namespace", False) else "class"
    if bare in (getattr(tables, "unions", None) or {}):
        return "union"
    # Last resort, and deliberately the SHARED authority rather than a second
    # opinion: `name_resolves` is documented as the single source of truth for
    # "is this a known type", already shared with the qualifier pass so the two
    # agree. It knows the declaration-free builtins (`STATUS`, the UNSAFE
    # handles, the `_cxx*` reserved names) that live in no symbol table. A name
    # it accepts is a real type of a kind this pass has no finer view of —
    # eligible, and NOT a fourth notion of what exists.
    if name_resolves(bare, None, tables):
        return "builtin"
    return "unknown"


def _nested_group_names(program: "Program") -> set[str]:
    """GROUPs declared inside a STRUCT/CLASS body. `symbols.py` hoists them into
    the flat table (Bug #61) but the type universe deliberately EXCLUDES them
    (`type_resolution.py:218-228`), so a nested group is not a type the way a
    top-level one is. Diagnosing them here would report against a universe they
    were never in — and `smokes/nestedGroupSmoke` pins that they parse."""
    out: set[str] = set()
    hosts = list(getattr(program, "structs", None) or []) + list(
        getattr(program, "classes", None) or []
    )
    for host in hosts:
        for nd in getattr(host, "nested_decls", None) or []:
            if type(nd).__name__ == "GroupDecl":
                out.add(nd.name)
    return out


def populate_group_closure(program: "Program", ctx) -> None:
    """Pass entry point. Computes the transitive membership closure over every
    top-level GROUP visible to `program` and writes it to
    `symbols.group_closure`, diagnosing unresolved / ineligible members and
    group→group cycles on the way.

    Cross-module: `symbols.groups` already carries dep-module groups under both
    their bare and `ns::Name` keys (`analyze/symbols.py:449-451`), so a group
    declared here may name a KERNEL group as a member — which is the whole point,
    since every parametric-member group (`Collectors`, `Collectable`) lives in
    the kernel.

    Only groups declared in THIS program are diagnosed. A dep's group was
    already diagnosed where it was authored, and it reaches us through a
    `.headers` re-parse that carries no member spans — reporting it would point
    at another module's source.

    No-op when the program declares no groups → golden-neutral for almost every
    module in the repo.
    """
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    # Every group VISIBLE (own + deps) — the closure must be able to walk into a
    # kernel group. Keyed bare so a `mod::Type` member resolves to the same node.
    visible: dict[str, "GroupDecl"] = {}
    for key, decl in (getattr(tables, "groups", None) or {}).items():
        visible.setdefault(_bare(key), decl)
    if not visible:
        tables.group_closure = {}
        return

    nested = _nested_group_names(program)
    # Groups this program AUTHORED — the diagnosable set.
    own = {g.name for g in (getattr(program, "groups", None) or [])} - nested
    base_src = getattr(program, "source_file", "") or ""

    def _site(decl, idx: int) -> tuple[str, int, int]:
        """Where to point: the MEMBER when we have its span, else the group."""
        spans = getattr(decl, "member_spans", None) or []
        src = getattr(decl, "source_file", "") or base_src
        if idx < len(spans):
            return src, spans[idx][0], spans[idx][1]
        return src, getattr(decl, "line", 0) or 0, getattr(decl, "col", 0) or 0

    closure: dict[str, frozenset[str]] = {}
    WHITE, GREY, BLACK = 0, 1, 2
    color: dict[str, int] = {}
    stack: list[str] = []

    def _walk(gname: str) -> frozenset[str]:
        """Post-order DFS. Returns the closure of `gname`; memoized in
        `closure`. A back-edge fires E6082 and is treated as a leaf so the walk
        terminates even if the diagnostic is ever downgraded to a warning."""
        if color.get(gname, WHITE) == BLACK:
            return closure[gname]
        color[gname] = GREY
        stack.append(gname)
        decl = visible.get(gname)
        diagnosable = gname in own

        if decl is None:  # baked group — no decl, no members to check
            members = list(primitives.BAKED_GROUP_MEMBERS.get(gname, ()))
            out = set(members)
        else:
            out = set()
            # `m` is the bare member, `raw` its written `mod::X` spelling (the
            # parser stores the qualifier apart, Phase 8 step 4).
            for idx, (m, raw) in enumerate(zip(decl.members, decl.qualified_members)):
                out.add(m)  # the WRITTEN name is always a member
                kind = _member_kind(raw, tables)
                if kind == "unknown":
                    if diagnosable:
                        src, ln, col = _site(decl, idx)
                        why = (
                            f"GROUP '{gname}' names member '{raw}', which resolves to no known type"
                        )
                        if ces._ces:
                            ces._ces.report_fatal(6080, src, ln, col, detail=why)
                        raise ValueError(f"line {ln}: {why} (E6080)")
                    continue
                if kind not in _ELIGIBLE:
                    if diagnosable:
                        src, ln, col = _site(decl, idx)
                        why = (
                            f"GROUP '{gname}' names member '{raw}', which is "
                            f"{_KIND_PROSE.get(kind, kind)} — a GROUP "
                            f"classifies types"
                        )
                        if ces._ces:
                            ces._ces.report_fatal(6081, src, ln, col, detail=why)
                        raise ValueError(f"line {ln}: {why} (E6081)")
                    continue
                if kind in ("group", "baked_group"):
                    if color.get(m, WHITE) == GREY:  # back-edge → cycle
                        cyc = stack[stack.index(m) :] + [m]
                        src, ln, col = _site(decl, idx)
                        why = (
                            f"GROUP membership cycle "
                            f"({' -> '.join(cyc)}) — a group cannot contain "
                            f"itself, directly or transitively"
                        )
                        if ces._ces:
                            ces._ces.report_fatal(6082, src, ln, col, detail=why)
                        raise ValueError(f"line {ln}: {why} (E6082)")
                        continue  # treat as a leaf
                    out |= _walk(m)

        stack.pop()
        color[gname] = BLACK
        closure[gname] = frozenset(out)
        return closure[gname]

    for gname in sorted(visible):
        if color.get(gname, WHITE) == WHITE:
            _walk(gname)

    # Publish under EVERY key the group is known by (bare + `ns::Name`), so a
    # consumer that looked the group up in `symbols.groups` can look its closure
    # up by the same key.
    published: dict[str, frozenset[str]] = dict(closure)
    for key, decl in (getattr(tables, "groups", None) or {}).items():
        bare = _bare(key)
        if bare in closure:
            published[key] = closure[bare]
    tables.group_closure = published
    # The closure was built and no GROUP contains itself (E6082 refused it above):
    # GROUPS_ACYCLIC held, recorded for after the ledger opens (Phase 9 of 11, step 4).
    from compiler.analyze.acceptance.proof import hold_module_rule

    hold_module_rule(program, "GROUPS_ACYCLIC")


def _slot_legal(gname: str, tables) -> bool:
    """True when a group has a C++ storage form — every WRITTEN member is a
    concrete, non-parametric type.

    Mirrors `cxx_emit/emitter/shell.py:_group_is_slot_legal`, which answers the
    same question from the type universe. The two must agree: the emitter skips
    storage for a group this returns False for, and this pass is what turns that
    skip into a located error instead of an undeclared C++ name.
    """
    decl = (getattr(tables, "groups", None) or {}).get(gname)
    if decl is None:
        return True  # a baked group (`Numeric`) is all-primitive
    parametric = getattr(tables, "parametric", None) or {}
    for m, raw in zip(decl.members, decl.qualified_members):  # bare, as written
        if m in parametric:
            return False
        if _member_kind(raw, tables) in ("group", "baked_group"):
            return False
    return True


def diagnose_group_slot_use(program: "Program", ctx, index=None) -> None:
    """E6083, then the positive branch (Phase 9 of 11, step 4): E6080 / E6081
    (`populate_group_closure`) and E6083 are fatal, so once this returns every
    GROUP the module declares names classifiable members and is used as no value."""
    _diagnose_group_slot_use(program, ctx, index)
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    from compiler.analyze.acceptance.obligations import GROUP_MEMBERS_CLASSIFIABLE
    from compiler.analyze.acceptance.proof import vouch

    for group in getattr(program, "groups", None) or []:
        if ledger.has_entry(group) and ledger.entry_of(group).owes(GROUP_MEMBERS_CLASSIFIABLE.name):
            vouch(program, group, GROUP_MEMBERS_CLASSIFIABLE, "group_slot_use")


def _diagnose_group_slot_use(program: "Program", ctx, index=None) -> None:
    """E6083 — a group with no storage form named where a VALUE is required.

    #14 is classification only. A group of groups, or a group with a bare
    parametric head, answers `GIVEN TYPE T IS G` perfectly well — but it has no
    C++ representation, so it cannot be a param, return, field, local, or the
    test type of a runtime `WHEN … IS`. Storage for those is queue #72.

    This does not narrow anything that worked: such a group produced invalid C++
    from its declaration alone before this pass existed. It converts a clang
    error with no Envzn location (the generic E9028) into a located one that
    names the member responsible.

    The TypeRef walk is the GENERIC dataclass walk from `analyzer_support`, not
    a hand-enumerated list of attribute names — the same choice that keeps this
    out of the gh #45 family, where a walker missed a shape nobody thought to
    enumerate.
    """
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    groups = getattr(tables, "groups", None) or {}
    if not groups:
        return
    illegal = {
        g.name for g in (getattr(program, "groups", None) or []) if not _slot_legal(g.name, tables)
    }
    if not illegal:
        return

    src = getattr(program, "source_file", "") or ""

    def _why(gname: str) -> str:
        """Name the member that costs the group its storage form — the reader
        cannot act on 'this group has no storage form' alone."""
        decl = groups.get(gname)
        parametric = getattr(tables, "parametric", None) or {}
        for m, raw in zip(
            decl.members if decl is not None else [],
            decl.qualified_members if decl is not None else [],
        ):  # bare, as written
            if m in parametric:
                return f"member '{m}' is parametric, so it names a family of types rather than one"
            if _member_kind(raw, tables) in ("group", "baked_group"):
                return f"member '{m}' is itself a GROUP"
        return "one of its members has no single concrete type"

    def _report(gname: str, where: str, o_src: str, line: int) -> None:
        why = (
            f"GROUP '{gname}' has no storage form so it cannot be {where} — "
            f"{_why(gname)}. It still classifies: "
            f"`GIVEN TYPE T IS {gname}` works"
        )
        if ces._ces:
            ces._ces.report_fatal(6083, o_src or src, line, 0, detail=why)
        raise ValueError(f"line {line}: {why} (E6083)")

    # Every TypeRef and every `WHEN … IS` in the program, read off the node
    # index — so INIT and extra INITs, CONVERSIONS operators, CLEANUP, STRUCT
    # fields and a type argument (`Array[G]`) are seen as a METHOD's signature
    # and body always were. The walk this replaces started from class,
    # interface and namespace `methods` and `fields` (and a `program.namespaces`
    # list the Program does not have), and never looked at an INIT (Phase 7 of
    # 11, step 10). A qualifier (`GIVEN TYPE T IS G`) names its group as a
    # string, never a TypeRef, so classification stays legal. FOREIGN
    # declarations are C-side and owned by the BIND checks.
    index = index_for(program, index, src)
    for entry in index.nodes_of_kind(
        ("TypeRef", "WhenImplementsStmt"), not_within=("ForeignDecl",)
    ):
        node = entry.node
        if entry.kind == "TypeRef":
            gname = getattr(node, "name", "")
            where = "a field type" if type(entry.parent).__name__ == "FieldDecl" else "a value type"
        else:
            # `WHEN … IS <group>` names its test type as a STRING, not a TypeRef.
            if getattr(node, "predicate", "IMPLEMENTS") != "IS":
                continue
            # The parser stores a `mod::` qualifier apart (Phase 8 step 4).
            gname = getattr(node, "interface_name", "") or ""
            where = "a `WHEN … IS` test type"
        if gname not in illegal:
            continue
        if any(a.kind == "ForeignTypeBindDecl" for a in index.ancestors(entry)):
            continue
        line = getattr(node, "line", 0) or getattr(entry.nearest_declaration, "line", 0) or 0
        _report(gname, where, entry.source_file or src, line)


# DEAD-CANDIDATE 2026-10-07 — replaced by the node-index walk in
# diagnose_group_slot_use (Phase 7 of 11, step 10): this walked only the
# `methods` and `fields` of classes, interfaces and a nonexistent
# `program.namespaces`, so an INIT, an operator and CLEANUP were never seen.
# Remove after a clean full-suite run.
#     def _iter_when_is(obj):
#         """Every `WHEN <subj> IS <Type>` in a subtree. Found by walking the
#         dataclass graph and testing the NODE TYPE, not by descending a fixed
#         chain of attribute names — a WHEN nested in a MATCH arm inside a LOOP
#         is reached the same way as one at method top level."""
#         from dataclasses import fields as dc_fields, is_dataclass
#         if isinstance(obj, (str, int, float, bool)) or obj is None:
#             return
#         if isinstance(obj, (list, tuple)):
#             for item in obj:
#                 yield from _iter_when_is(item)
#             return
#         if not is_dataclass(obj):
#             return
#         if (type(obj).__name__ == "WhenImplementsStmt"
#                 and getattr(obj, "predicate", "IMPLEMENTS") == "IS"):
#             yield obj
#         for f in dc_fields(obj):
#             yield from _iter_when_is(getattr(obj, f.name))
#
#     for owner in (list(getattr(program, "classes", None) or [])
#                   + list(getattr(program, "interfaces", None) or [])
#                   + list(getattr(program, "namespaces", None) or [])):
#         o_src = getattr(owner, "source_file", "") or src
#         for m in (getattr(owner, "methods", None) or []):
#             for t in _iter_type_refs(m):
#                 if getattr(t, "name", "") in illegal:
#                     _report(t.name, "a value type",
#                             o_src, getattr(t, "line", 0)
#                             or getattr(m, "line", 0) or 0)
#             # `WHEN … IS <group>` names its test type as a STRING, not a
#             # TypeRef, so the walk above cannot see it.
#             for w in _iter_when_is(m):
#                 base = _bare(getattr(w, "interface_name", "") or "")
#                 if base in illegal:
#                     _report(base, "a `WHEN … IS` test type", o_src,
#                             getattr(w, "line", 0) or getattr(m, "line", 0) or 0)
#         for f in (getattr(owner, "fields", None) or []):
#             t = getattr(f, "type", None)
#             if t is not None and getattr(t, "name", "") in illegal:
#                 _report(t.name, "a field type", o_src,
#                         getattr(f, "line", 0) or 0)


def kernel_group(tables, name: str) -> frozenset[str]:
    """Members of a KERNEL group (`Collectors`, `Text`, `Numeric`, …).

    THE ONE DOOR for "which classes are the kernel's collections", replacing
    the frozensets that mirrored `GROUP Collectors` by hand. Falls through to
    the local group tables so a kernel build — where the group IS local and no
    inventory is scanned — answers from its own declarations.
    """
    kg = (getattr(tables, "kernel_groups", None) or {}).get(name)
    if kg:
        return frozenset(kg)
    return group_members(tables, name)


def group_members(tables, name) -> frozenset[str]:
    """Transitive membership set for `name` — a bare name or a `(name, module)`
    key — for consumers that want one call.

    The closure is computed by BARE name (`populate_group_closure`), and a key
    reads it by its bare name: the joined `mod::X` entry it replaces (Phase 8 of
    11, step 6b) was published as that same bare closure. Falls back to the
    WRITTEN members when the closure is absent — the pass is a no-op for a
    program with no groups, and pass-unit tests may drive a consumer directly.
    Never raises for an unknown name.
    """
    cl = getattr(tables, "group_closure", None) or {}
    if isinstance(name, tuple):
        bare, module = name
        if bare in cl:
            return cl[bare]
        decl = tables.declaration("groups", bare, module) if module else None
        if decl is not None:
            return frozenset(decl.qualified_members)
        name = bare
    if name in cl:
        return cl[name]
    decl = (getattr(tables, "groups", None) or {}).get(name)
    if decl is not None:
        return frozenset(decl.qualified_members)  # the WRITTEN spelling, `mod::` kept
    return frozenset(primitives.BAKED_GROUP_MEMBERS.get(name, ()))
