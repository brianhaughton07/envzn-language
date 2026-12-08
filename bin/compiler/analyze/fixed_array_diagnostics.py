# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/fixed_array_diagnostics.py — fixed-size in-class array checks
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.fixed_array_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Tier-1 diagnostics on fixed-size in-class arrays (`T[N]` /
#   `T[CONST]`): bound IDENT resolution, integer-typed CONSTANT
#   constraint, size-cap rules, and whole-array assignment-op rules on
#   AssignStmt / SelfAssignStmt / IndexedAssignStmt. Wired into the
#   pipeline after `reclassify_fixed_array_dims` has converted parser
#   `params=[IDENT]` shapes into `fixed_dims=[ConstDim]` shapes.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Codes fired (2026-04-30 plan, Phase 3):
#
#     W10047 — bound size > 1024 (warning + interactive prompt).
#     E2042  — bound IDENT did not resolve to a class-scope CONSTANT.
#     E2043  — bound CONSTANT exists but isn't an integer-typed field.
#     E2044  — bound int literal <= 0 (or CONSTANT-resolved <= 0).
#     E2045  — bound size > 32768 (interactive prompt to override).
#     E2046  — whole-array `:=` or `=` on a fixed-array LHS.
#     E2047  — whole-array `=@` on a non-REFERENCE field LHS.
#     E2048  — cell-level `=@` on an owning class array cell.
#     E2049  — cell-level `:=` on a non-Cloneable class element.
#     E5027  — a compile-time subscript outside a fixed array's extent.
#
#   E2040 (fixed-dim on a param) and E2041 (fixed-dim on a return) are
#   emitted by the parser at parse time via
#   `_reject_fixed_dims_at_position` and only listed in the catalog
#   from this side. The cell-level diagnostics (E2048 / E2049) operate
#   on `IndexedAssignStmt` — parser support for that shape arrived
#   alongside this pass; the chained-receiver resolution walks one
#   level per `[...]` to identify the element-cell type.
#
#   Side tables read: the per-class symbol table's `parametric` set
#   and `cloneable_classes` (for the cell `:=` rule), plus the local-
#   variable scope built per method to resolve the receiver type of
#   `arr[i] op rhs`. The `_KERNEL_PARAMETRIC_NAMES` set mirrors
#   `expr_typing`'s list — kernel parametric containers are excluded
#   from the unresolved-bound detection (an `Iterator[T]` inner T
#   isn't a fixed-array bound).
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Module constants
#       _KERNEL_PARAMETRIC_NAMES         — Box/Dictionary/Set/`_cxx*[T]`/...
#       _INTEGER_CONSTANT_TYPE_NAMES     — int-shaped primitive names
#       _SIZE_WARNING_THRESHOLD          — 1024
#       _SIZE_ERROR_THRESHOLD            — 32768
#
#   ─ Public entry
#       run(program, tables, source_file="")  — analyzer pipeline hook (pipeline_definition)
#
#   ─ TypeRef-level shape diagnostics
#       _check_typeref_shape(t, class_name, src, tables)
#       _check_size(n, src, line)        — applies W10047 / E2044 / E2045
#
#   ─ Statement walker (whole-array op diagnostics)
#       _walk_block(stmts, c, src, tables, scope)
#       _check_vardecl_op(s, src)        — E2046 on VarDecl init
#       _check_assign_stmt(s, c, src, tables)
#       _check_self_assign_stmt(s, c, src, tables)
#       _lookup_field(c, name)           — bare-name field lookup
#
#   ─ Cell-level assignment diagnostics
#       _check_indexed_assign_stmt(s, c, src, tables, scope)
#                                          — E2048 / E2049 on `arr[i] op rhs`
#       _resolve_root_type(node, c, scope)  — VarRef / SelfRef-FieldAccess
# ─────────────────────────────────────────────────────────────────────────────
"""Fixed-size in-class array diagnostics (2026-04-30 plan, Phase 3).

Tier 1 — TypeRef-shape diagnostics on field/local declarations and
whole-array operation diagnostics on assignment statements:

  E2042 — bound IDENT did not resolve to a class-scope CONSTANT.
  E2043 — bound CONSTANT exists but isn't an integer-typed field.
  E2044 — bound int literal is <= 0 (or CONSTANT-resolved to <= 0).
  E2045 — bound size exceeds 32768 (interactive prompt to override).
  W10047 — bound size exceeds 1024 (warning + interactive prompt).
  E2046 — whole-array `:=` or `=` on a fixed-array LHS.
  E2047 — whole-array `=@` on a non-REFERENCE field LHS.

E2040 (param) and E2041 (return) are emitted by the parser at parse
time via `_reject_fixed_dims_at_position` — listed in the catalog for
completeness but fired from `parser.py`.

Cell-level diagnostics (E2048 — `=@` on owning class cells; E2049, retired
2026-11-19: a cell `:=` is a move, so Cloneable is irrelevant) are deferred to a follow-on
phase that introduces parser support for `arr[i] op rhs` as an
assignment statement (currently the parser does not surface that
shape — index expressions only appear on the RHS).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common import primitives
from compiler.analyze.control_flow_scope import index_for, owned, visible_locals
from compiler.common.ast_nodes import (
    TypeRef,
    IntDim,
    ConstDim,
    VarDecl,
    AssignStmt,
    SelfAssignStmt,
    IndexedAssignStmt,
    IndexExpr,
    VarRef,
    SelfRef,
    FieldAccess,
    MethodCallExpr,
)
# DEAD-CANDIDATE 2026-10-07 — used only by the retired `_walk_block` below: IfStmt, WhileStmt,
# ForStmt, ForInStmt, ForEachStmt, MatchStmt, LoopIterStmt, CStyleForStmt, TryStmt

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program, ClassDecl, FieldDecl
    from compiler.analyze.symbols import SymbolTables

# Mirror of the constants used in expr_typing — kept local so the
# diagnostics module is independently readable.
# DEAD-CANDIDATE 2026-09-15 — the hardcoded kernel-parametric fallback.
#
# It shadowed `tables.parametric`, the COMPUTED set of parametric types, as
# `name in _KERNEL_PARAMETRIC_NAMES or name in (tables.parametric or {})`. When
# the symbol tables are complete the computed set already answers, and this adds
# nothing; when they are not, this answers for an ARBITRARY 20% of the truth.
#
# Measured 2026-09-15: the list named 10 kernel types; the kernel declares 51.
# `Array` — the most-used parametric type in the language — was never on it, so
# `Array[HttpHeader]` in an unstaged build was read as a fixed-array bound and
# reported as "bound: int literal or CONSTANT". A list that must be edited
# whenever a parametric type is added is a list that will be stale, and this one
# had been for most of its life.
#
# Commented out, not deleted, per the two-step removal rule: the full suite must
# run green against its absence first.
# _KERNEL_PARAMETRIC_NAMES: frozenset[str] = frozenset({
#     "Set", "Queue", "Stack", "Deque", "LinkedList", "SortedList",
#     "Iterator", "BidirectionalIterator", "Box", "Dictionary",
#     # Bug #42: `_cxxatomic[T]` parametric reserved type. Mirrors the
#     # entry in expr_typing's `_KERNEL_PARAMETRIC_NAMES` so the fixed-
#     # array diagnostics phase doesn't false-flag `_cxxatomic[int32]`
#     # as a fixed-array-bound resolution failure.
#     "_cxxatomic",
#     # Bug #51: `_cxxsetiter[T]` parametric reserved type — same
#     # rationale as `_cxxatomic` above.
#     "_cxxsetiter",
#     # Bug #52: `_cxxmapiter[K, V]` — two-param variant.
#     "_cxxmapiter",
#     # Phase 8.7 (2026-05-26): `_cxxsmallstring` / `_cxxsmallbytes` retired.
#     # SSO storage is now spelled `T[N+]` in Envzn and handled via the
#     # `is_sso` flag on TypeRef; no entries needed in this whitelist.
# })
_KERNEL_PARAMETRIC_NAMES: frozenset[str] = frozenset(
    {
        # THE LAST-RESORT ANSWER when no kernel inventory was scanned (2026-09-16).
        #
        # The live source is `tables.parametric`, merged from the kernel's own
        # headers at the lexer/analyzer seam — which is right, and which the four
        # drifted hand-copies this replaced were not. But it is EMPTY whenever there
        # is no kernel to scan, and a pass-unit test compiles a snippet with exactly
        # that. Read as authoritative, empty says "nothing is parametric", so
        # `LinkedList[int32]` stopped being a generic instantiation and became a
        # FIXED-ARRAY of LinkedList with bound int32 — emitted as
        # `EvArray<LinkedList, int32, _FIXED>`.
        #
        # So this list is not a mirror competing with the derivation; it is the
        # answer for the case the derivation cannot reach. Real builds never consult
        # it: `tables.parametric` is checked alongside and is a superset.
        "Set",
        "Queue",
        "Stack",
        "Deque",
        "LinkedList",
        "SortedList",
        "OrderedArray",
        "Iterator",
        "BidirectionalIterator",
        "Box",
        "Dictionary",
        "Array",
        "_cxxatomic",
        "_cxxsetiter",
        "_cxxmapiter",
    }
)

# Integer-shaped primitives accepted as the type of a class-scope CONSTANT
# used as a fixed-array bound. Sourced from the canonical primitive table.
_INTEGER_CONSTANT_TYPE_NAMES: frozenset[str] = frozenset(
    p.name for p in primitives.all_active() if p.kind in {"signed_int", "unsigned_int", "binary"}
)

_SIZE_WARNING_THRESHOLD = 1024
_SIZE_ERROR_THRESHOLD = 32768


def run(program: "Program", tables: "SymbolTables", source_file: str = "", index=None) -> None:
    """Public entry. Call after `reclassify_fixed_array_dims`. Fires
    diagnostics through `ces._ces`; returns nothing."""
    if ces._ces is None:
        return
    src = source_file or getattr(program, "source_file", "") or ""
    for c in program.classes:
        # Field-level shape diagnostics.
        for f in c.fields:
            _check_typeref_shape(
                f.type, c.name, getattr(c, "source_file", "") or src, tables, program
            )
    # Local-decl + assignment diagnostics over every executable body — METHOD,
    # INIT, CONVERSIONS operator and CLEANUP — off the shared node index (Phase 7
    # step 7). The walk this replaces stopped at INIT + METHOD, read RECOVER arms
    # from `handlers` (the field is `catch_clauses`) and had no arm for REPEAT,
    # UNTIL, DO, VALUE MATCH, a bare block, SYNCHRONIZED, UNSAFE, CONCURRENT /
    # PARALLEL or WHEN IMPLEMENTS. The cell-assign check resolves a local's array
    # type from the names in scope at the assignment: the body's parameters and
    # return slots, then each declaration before it in an enclosing block.
    index = index_for(program, index, src)
    for entry, owner, c in owned(
        index, ("VarDecl", "AssignStmt", "SelfAssignStmt", "IndexedAssignStmt", "MethodCallExpr")
    ):
        s = entry.node
        s_src = entry.source_file or src
        if isinstance(s, MethodCallExpr):
            if s.method in _GROWTH_METHODS:
                scope = {**_return_slots(owner), **visible_locals(index, entry, owner)}
                _check_growth_call(s, c, s_src, scope)
            continue
        if isinstance(s, VarDecl):
            _check_typeref_shape(s.type, c.name, s_src, tables, program)
            _check_vardecl_op(s, s_src)
            _vouch(program, s, "FIXED_ARRAY_NOT_WHOLE_ASSIGNED")  # E2046 passed it
        elif isinstance(s, AssignStmt):
            _check_assign_stmt(s, c, s_src, tables)
        elif isinstance(s, SelfAssignStmt):
            _check_self_assign_stmt(s, c, s_src, tables)
        else:
            scope = {**_return_slots(owner), **visible_locals(index, entry, owner)}
            _check_indexed_assign_stmt(s, c, s_src, tables, scope)
    _judge_every_shape(program, index, tables, src)
    _judge_static_bounds(program, index, tables, src)


def _constant_value(name: str, holder, tables) -> int | None:
    """The literal integer value of the CONSTANT `name` declared by `holder`, or
    None when `holder` declares no such CONSTANT or its value is not a literal."""
    from compiler.analyze.int_range import const_int

    if holder is None or tables is None:
        return None
    field = tables.lookup_class_constant(getattr(holder, "name", ""), name)
    return const_int(getattr(field, "constant_value", None)) if field is not None else None


def _static_index(expr, holder, tables) -> int | None:
    """A subscript known at compile time: an integer literal, a negative literal,
    or a bare CONSTANT of the class the subscript is written in."""
    from compiler.analyze.int_range import const_int

    value = const_int(expr)
    if value is None and isinstance(expr, VarRef):
        value = _constant_value(expr.name, holder, tables)
    return value


def _static_extent(dim, tables) -> int | None:
    """A fixed dimension's extent: its literal, or the value of the CONSTANT it names."""
    # `dim` is a ResolvedType `Dim`, not an AST node: read its fields directly.
    if dim.value is not None:
        return dim.value
    owner, const_name = dim.owner, dim.const_name
    if owner is None or const_name is None or tables is None:
        return None
    from compiler.analyze.int_range import const_int

    field = tables.lookup_class_constant(getattr(owner, "name", ""), const_name)
    return const_int(getattr(field, "constant_value", None)) if field is not None else None


def _judge_static_bounds(program, index, tables, src: str) -> None:
    """E5027 — a subscript of a FIXED array (`T[N]`, `T[R,C]`) that is known at
    compile time and lies outside its dimension (I.J.i (j)). The extent of a fixed
    array never changes, so a constant index below 0 or at or past N can never be
    legal: the runtime bounds check would fail on every execution. A growable
    array (`T[]`, `T[N+]`) has no compile-time length and is the runtime check's."""
    from compiler.analyze.int_range import const_int
    from compiler.analyze.resolve_names import ensure_expression_types_resolved, resolved_of
    from compiler.common.ast_nodes import MultiIndexExpr
    from compiler.common.ces import file_of
    from compiler.common.resolved_type import TypeKind

    resolved_types = ensure_expression_types_resolved(program, index)
    for entry in index.nodes_of_kind(("IndexExpr", "MultiIndexExpr")):
        node = entry.node
        t = resolved_of(resolved_types, node.obj)
        if t is not None and t.kind is TypeKind.REFERENCE and t.args:
            t = t.args[0]
        if t is None or t.kind not in (TypeKind.FIXED_ARRAY, TypeKind.FIXED_NDARRAY):
            continue
        subscripts = list(node.indices) if isinstance(node, MultiIndexExpr) else [node.index]
        if len(subscripts) != len(t.dims):
            continue  # a rank mismatch is E2122's
        holder = next(
            (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
        )
        for axis, (subscript, dim) in enumerate(zip(subscripts, t.dims)):
            at = _static_index(subscript, holder, tables)
            extent = _static_extent(dim, tables)
            if at is None or extent is None or 0 <= at < extent:
                continue
            if at < 0 and not isinstance(node, MultiIndexExpr) and const_int(subscript) is not None:
                continue  # a negative literal `f[-1]` is E5018's, on every sequence
            where = f" on axis {axis}" if len(subscripts) > 1 else ""
            ces.active().report_fatal(
                5027,
                file_of(node) or entry.source_file or src,
                getattr(subscript, "line", 0) or getattr(node, "line", 0) or 0,
                getattr(subscript, "col", 0) or 0,
                at=subscript,
                detail=f"index {at}{where} is outside a fixed extent of {extent} "
                f"(valid: 0 to {extent - 1})",
            )


def _vouch(program, node, claim_name: str) -> None:
    """Vouch `claim_name` on `node` from a rule's positive branch, where it is owed."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(node) or not ledger.entry_of(node).owes(claim_name):
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, node, getattr(owed, claim_name), "fixed_array_diagnostics")


def _judge_every_shape(program, index, tables, src: str) -> None:
    """Size-check a shaped TypeRef wherever it is written — a parameter, a return,
    a CREATE, a type argument, not only a field or a local — and vouch
    TYPE_SHAPE_LEGAL on each once its size rules here and the N-D rules
    (E2123/E2124, `ndarray_diagnostics`, ordered first by the pipeline's
    `nd_shapes_judged`) have passed it (Phase 9 of 11, step 4).
    E1135, the retired chained form, is the parser's refusal."""
    ledger = getattr(program, "verdict_ledger", None)
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    for entry in index.nodes_of_kind("TypeRef"):
        t = entry.node
        if not (t.fixed_dims or getattr(t, "start_dims", None) or t.is_ndarray or t.nd_dims):
            continue
        cls = next(
            (
                d
                for d in reversed(entry.declaration_chain)
                if type(d).__name__ in ("ClassDecl", "StructDecl", "UnionDecl")
            ),
            None,
        )
        if cls is None:
            continue
        if not t.is_ndarray:
            _check_typeref_shape(t, cls.name, entry.source_file or src, tables, program)
        if t.is_ndarray and any(
            (getattr(d, "value", None) or 0) > _SIZE_ERROR_THRESHOLD for d in t.nd_dims or []
        ):
            continue  # an N-D extent past the 1-D cap: no rule judges it
        if (
            ledger is not None
            and ledger.has_entry(t)
            and ledger.entry_of(t).owes(owed.TYPE_SHAPE_LEGAL.name)
        ):
            vouch(program, t, owed.TYPE_SHAPE_LEGAL, "fixed_array_diagnostics")


def _return_slots(owner) -> dict:
    """A body's named return slots — locals the body may index into."""
    slots: dict = {}
    if getattr(owner, "return_name", None) and getattr(owner, "return_type", None):
        slots[owner.return_name] = owner.return_type
    for extra in getattr(owner, "extra_returns", None) or []:
        if extra.name and extra.type:
            slots[extra.name] = extra.type
    return slots


# ── TypeRef-level shape diagnostics ──────────────────────────────────────


def _unresolved_bound_detail(t, arg, class_name: str, tables) -> str:
    """Why `Host[IDENT]` could not be read, in the reader's terms.

    `Host[IDENT]` is genuinely ambiguous: a fixed-array BOUND when IDENT is a
    class-scope CONSTANT, a TYPE ARGUMENT when Host is parametric. The parser
    defers, and this pass decides — but when it decides "bound" only because
    Host is not KNOWN to be parametric, the failure it reports is the wrong one.
    The developer wrote `Array[HttpHeader]`, meaning a generic, and was told
    their array bound was not a CONSTANT and shown `int32[9]`.

    So distinguish. If IDENT names a visible TYPE, the bound reading was never
    plausible and the real question is why Host is not known to be generic —
    almost always its declaration is not in scope (an unstaged kernel, a missing
    `dependencies.json` entry). Say that, and the reader looks in the right
    place instead of hunting for a CONSTANT they never meant to write.
    """
    known_types: set = set()
    for attr in ("classes", "interfaces", "structs", "enums"):
        known_types |= set(getattr(tables, attr, None) or {})
    host, ident = t.name, arg.name
    if ident in known_types:
        return (
            f"{ident!r} is a TYPE, not a CONSTANT — so `{host}[{ident}]` "
            f"reads as a type argument, but {host!r} is not known here to "
            f"take any. Its declaration is not in scope: check that the "
            f"module declaring {host!r} is built and named in "
            f"dependencies.json."
        )
    return (
        f"{ident!r} is neither a CONSTANT in {class_name!r} nor a visible "
        f"type. If `{host}[{ident}]` was meant as a fixed-size array, the "
        f"bound must be an int literal or a class CONSTANT; if {host!r} was "
        f"meant to be generic, its declaration is not in scope here."
    )


def _check_typeref_shape(
    t: TypeRef, class_name: str, src: str, tables: "SymbolTables", program=None
) -> None:
    """Validate every fixed-dim entry on `t`. For each dim:
      - IntDim: enforce >= 1, warn at >1024, error at >32768.
      - ConstDim: lookup must succeed (else E2042 — defensive),
        target must be int-typed (else E2043), then size-cap rules.
    Also detects the Phase-2-deferred 'unresolved bound' shape:
    `t.fixed_dims` empty + `t.params == [bare-IDENT]` + host is not a
    parametric type → E2042 (the user wrote `T[X]` and X didn't resolve
    to a CONSTANT)."""
    # BOTH dimension fields. `T[N]` puts its size in `fixed_dims` and `T[N+]`
    # its STARTING size in `start_dims` — the separation that stops a growable
    # array reading as a fixed one — but the size itself is validated the same
    # way for both, and E2148 is the SSO half of that. Iterating `fixed_dims`
    # alone silently stopped range-checking every `T[N+]`.
    for dim in list(t.fixed_dims or []) + list(getattr(t, "start_dims", None) or []):
        if isinstance(dim, IntDim):
            _check_size(dim.value, src, line=0, is_sso=getattr(t, "is_sso", False), at=t)
            continue
        if isinstance(dim, ConstDim):
            field = tables.lookup_class_constant(class_name, dim.name)
            if field is None:
                ces.active().report_fatal(2042, src, 0, 0, at=t)
                continue
            if (
                field.type is None
                or field.type.is_array
                or field.type.is_optional
                or field.type.name not in _INTEGER_CONSTANT_TYPE_NAMES
            ):
                ces.active().report_fatal(2043, src, 0, 0, at=t)
                continue
            _vouch(program, dim, "DIM_IS_INTEGER_CONSTANT")  # E2042 / E2043 passed it
            cv = field.constant_value
            n = getattr(cv, "value", None)
            if isinstance(n, int):
                _check_size(n, src, line=0, is_sso=getattr(t, "is_sso", False), at=t)
            continue

    # Unresolved-bound detection: looks like fixed-array intent but the
    # IDENT didn't resolve. Phase 2 only reclassifies on success, so any
    # surviving single-bracket-IDENT shape on a non-parametric host is
    # an error. Distinguish two failure modes:
    #   - The IDENT IS a class-scope CONSTANT, just not integer-typed → E2043.
    #   - The IDENT is not a CONSTANT at all → E2042.
    if not t.fixed_dims and len(t.params) == 1:
        arg = t.params[0]
        is_bare_ident = (
            arg.namespace is None
            and not arg.params
            and not arg.is_array
            and not arg.is_optional
            and not arg.fixed_dims
        )
        host_is_parametric = t.name in _KERNEL_PARAMETRIC_NAMES or t.name in (
            tables.parametric or {}
        )
        if is_bare_ident and not host_is_parametric:
            field = tables.lookup_class_constant(class_name, arg.name)
            if field is not None:
                ces.active().report_fatal(2043, src, 0, 0, at=t)
            else:
                ces.active().report_fatal(
                    2042,
                    src,
                    0,
                    0,
                    at=t,
                    detail=_unresolved_bound_detail(t, arg, class_name, tables),
                )

    # Recurse into params for nested parametric uses (e.g. the inner
    # `T` of `Iterator[T]`); nothing to report when host IS parametric
    # but the inner type might still be ill-formed.
    for p in t.params or []:
        _check_typeref_shape(p, class_name, src, tables, program)


# `T[N+]` bounds (Brian, 2026-08-23). A STARTING SIZE is not an inline extent, so
# it does not share `T[N]`'s cap — the array is heap-backed and grows, and N only
# says where it begins.
#
#   LOWER 4 — below it the hint is worse than none: the empty-array seed is 4
#             (I.J.i(g)), so `T[2+]` asks for capacity 3 and buys a reallocation.
#   UPPER 65536 — the text classes hold a paragraph or a DOM node, not a document;
#             a bigger starting buy wants `CREATE(n)`, which states a real size.
_SSO_MIN = 4
_SSO_MAX = 65536


def _col(at) -> int:
    """The node's column, or 0 when there is no node. Every reporter in
    `_check_size` passes `at`; only E2148 did before 2026-09-01 — its three
    siblings in the same function accepted the parameter and dropped it, so they
    rendered as bare points while the one beside them showed a caret."""
    return (getattr(at, "col", 0) or 0) if at is not None else 0


def _check_size(n: int, src: str, line: int, is_sso: bool = False, at=None) -> None:
    """Apply the size-cap rules to a resolved int bound."""
    if is_sso:
        if n < _SSO_MIN or n > _SSO_MAX:
            ces.active().report_fatal(2148, src, line, _col(at), at=at)
        return
    if n <= 0:
        ces.active().report_fatal(2044, src, line, _col(at), at=at)
        return
    if n > _SIZE_ERROR_THRESHOLD:
        ces.active().report_fatal(2045, src, line, _col(at), at=at)
        return
    if n > _SIZE_WARNING_THRESHOLD:
        ces.active().report_warning(10047, src, line, _col(at), at=at)


# ── Statement walker (whole-array op diagnostics) ────────────────────────


def _check_vardecl_op(s: VarDecl, src: str) -> None:
    """A local declaration that initializes a fixed-array LHS via `:=`
    or bare `=` is a whole-array assignment and is rejected (E2046).
    `=@` is the REFERENCE-binding op; it's permitted on locals (the
    parser already collapses `REFERENCE T x = init` into `T x =@ init`,
    so `=@` IS the reference form regardless of whether the user wrote
    the REFERENCE keyword)."""
    if not s.type.fixed_dims:
        return
    if s.op in (":=", "="):
        # Allow the no-init path: parser produces VarDecl with init=None
        # for `int32[4] arr` (no initializer). Whole-array reject only
        # when the user actually supplied an RHS.
        if s.init is None:
            return
        # Exception: an EmptyLit / NoneLit / similar trivial init may be
        # the parser's default for "no initializer." Best-effort: if the
        # init expression is the empty/None sentinel the user didn't
        # write, skip.
        from compiler.common.ast_nodes import EmptyLit, NoneLit

        if isinstance(s.init, (EmptyLit, NoneLit)):
            return
        ces.active().report_fatal(2046, src, 0, 0, at=s)


def _check_assign_stmt(s: AssignStmt, c: "ClassDecl", src: str, tables: "SymbolTables") -> None:
    """Bare-name field-rooted whole-array assignment. Cell-level forms
    (chained or indexed LHS) aren't surfaced as AssignStmt today and
    are out of Phase-3 V1 scope."""
    if s.chain:
        _check_chained_whole_assign(s, src, tables)
        return
    field = _lookup_field(c, s.name)
    if field is None or not field.type.fixed_dims:
        return
    if s.op in (":=", "="):
        ces.active().report_fatal(2046, src, 0, 0, at=s)
        return
    if s.op == "=@":
        if not getattr(field, "is_reference", False):
            ces.active().report_fatal(2047, src, 0, 0, at=s)


def _check_self_assign_stmt(
    s: SelfAssignStmt, c: "ClassDecl", src: str, tables: "SymbolTables"
) -> None:
    """SelfRef-rooted field-level whole-array assignment: fires E2046 on
    `:=` / `=` and E2047 on `=@` to a non-REFERENCE fixed-array field."""
    if s.chain:
        _check_chained_whole_assign(s, src, tables)
        return
    field = _lookup_field(c, s.field)
    if field is None or not field.type.fixed_dims:
        return
    if s.op in (":=", "="):
        ces.active().report_fatal(2046, src, 0, 0, at=s)
        return
    if s.op == "=@":
        if not getattr(field, "is_reference", False):
            ces.active().report_fatal(2047, src, 0, 0, at=s)


def _check_chained_whole_assign(s, src: str, tables: "SymbolTables") -> None:
    """E2046 through a field chain (gh #548): `.inner.arr = other` whole-assigns the
    fixed array at the chain's end exactly as `.arr = other` does. The chain's final
    type is the one the typer recorded walking it (`chained_target_types`)."""
    target = (tables.chained_target_types if tables is not None else {}).get(
        getattr(s, "nid", None)
    )
    if target is not None and target.fixed_dims and s.op in (":=", "="):
        ces.active().report_fatal(2046, src, 0, 0, at=s)


def _lookup_field(c: "ClassDecl", name: str) -> "FieldDecl | None":
    """Bare-name field lookup on `c`. Returns None if absent."""
    for f in c.fields:
        if f.name == name:
            return f
    return None


# ── Cell-level assignment diagnostics (E2048 / E2049) ───────────────────


def _check_indexed_assign_stmt(
    s: IndexedAssignStmt,
    c: "ClassDecl",
    src: str,
    tables: "SymbolTables",
    scope: dict[str, TypeRef],
) -> None:
    """Resolve the array-receiver of `s.target`, then apply the cell-op
    rules. `s.target` is a chained IndexExpr whose root is a VarRef or
    SelfRef-rooted FieldAccess. We unwind one level per `[...]` to
    determine the *receiver type at the assignment cell* — that's the
    type whose `fixed_dims[0]` element matters."""
    # Step 1: count how many index pairs are in the LHS.
    n_indices = 0
    cur = s.target
    while isinstance(cur, IndexExpr):
        n_indices += 1
        cur = cur.obj
    # Step 2: resolve the root receiver type.
    root_type = _resolve_root_type(cur, c, scope)
    if root_type is None:
        return  # can't resolve — no diagnostic
    # Step 3: walk the fixed_dims chain by `n_indices` to find the
    # *element type at the indexed cell*. We need the type that the
    # final `arr[i]` produces. For a chained `arr[i][j]` the type at
    # `arr[i]` is `T[N2]` (one fewer dim) and at `arr[i][j]` it's `T`
    # (or `T?` for class element). The diagnostic fires on the LEAF
    # access — that's where the cell is owning storage.
    if not root_type.fixed_dims or n_indices != len(root_type.fixed_dims):
        # Mismatch between index depth and array rank → out of scope
        # (Phase 4's emitter / Phase 3 shape rules will catch); skip
        # the cell-op check here.
        return
    elem_name = root_type.name
    is_class_elem = tables.is_class(elem_name) if tables else False
    if not is_class_elem:
        # Primitive / struct cell — `=@` doesn't apply (no handle), and
        # `:=` is just a value copy. No diagnostic for either.
        return
    if s.op == "=@":
        ces.active().report_fatal(2048, src, 0, 0, at=s)
        return
    # DEAD-CANDIDATE 2026-11-19 — E2049 retired (Brian): `arr[i] := x` MOVES x into
    # slot i, so Cloneable is irrelevant. The emitter moves an owned source (gh #467)
    # and E6040 refuses a borrowed one first. Remove after a clean full-suite run.
    # if s.op == ":=":
    #     cloneable = tables.cloneable_classes if tables else set()
    #     if elem_name not in cloneable:
    #         ces.active().report_fatal(2049, src, 0, 0, at=s)


# E2172 (Brian, 2026-10-30): a fixed array (`T[N]`, `T[M,N]`) holds exactly its cells, so
# nothing may grow or shrink it — its view points at inline cells, and a grow would ask the
# floor to reallocate memory it does not own. The growth surface of a 1-D array, and the
# re-extent of an N-D one (native-array-primitive-design §2.1). `T[N+]` is growable.
_GROWTH_METHODS = frozenset(
    {"reserve", "reserveExact", "clear", "appendRange", "remove", "convertFrom", "reshapeTo"}
)


def _check_growth_call(
    s: MethodCallExpr, c: "ClassDecl", src: str, scope: dict[str, TypeRef]
) -> None:
    t = _resolve_root_type(s.obj, c, scope)
    if t is None:
        return
    fixed_nd = bool(getattr(t, "is_ndarray", False) and getattr(t, "nd_dims", None))
    if not (t.fixed_dims or fixed_nd):
        return
    ces.active().report_fatal(
        2172,
        src,
        getattr(s, "line", 0) or 0,
        _col(s),
        at=s,
        detail=f"`{s.method}` on a fixed-size array",
    )


def _resolve_root_type(node, c: "ClassDecl", scope: dict[str, TypeRef]) -> TypeRef | None:
    """Resolve the TypeRef of the chain root. Today's call sites pass
    one of:
      - VarRef(name) — local / parameter / field of `c`.
      - SelfRef-rooted FieldAccess — `.field`. (Rare here: parser turns
        `.field[i] := ...` into a SelfAssignStmt-with-chain shape, so
        IndexedAssignStmt typically roots at a bare VarRef. Defensive.)
    Returns None if the receiver can't be resolved."""
    if isinstance(node, VarRef):
        name = node.name
        # Local / param scope wins over field with same name (Envzn's
        # standard shadowing rule).
        if name in scope:
            return scope[name]
        f = _lookup_field(c, name)
        if f is not None:
            return f.type
        return None
    if isinstance(node, FieldAccess):
        # `.field` from a SelfRef root → look up on the class.
        if isinstance(node.obj, SelfRef):
            f = _lookup_field(c, node.field)
            if f is not None:
                return f.type
        return None
    return None


# ── DEAD-CANDIDATE 2026-10-07 — the hand-rolled walk the fixed-array checks used before the
# node index (Phase 7 step 7). Replaced by `owned(index, …)` + `visible_locals`; remove after a
# clean full-suite run.
# src = source_file or getattr(program, "source_file", "") or ""
# for c in program.classes:
#     # Field-level shape diagnostics.
#     for f in c.fields:
#         _check_typeref_shape(f.type, c.name, src, tables)
#     # Local-decl + assignment diagnostics. Each method/INIT has its
#     # own scope; we seed it with the params and walk the body so the
#     # cell-assign diagnostic can resolve a local's array type.
#     all_inits = []
#     if c.init is not None:
#         all_inits.append(c.init)
#     all_inits.extend(getattr(c, "extra_inits", []) or [])
#     for ii in all_inits:
#         scope = {p.name: p.type for p in ii.params}
#         _walk_block(ii.body, c, src, tables, scope)
#     for m in c.methods:
#         scope = {p.name: p.type for p in m.params}
#         # Named return slot is also a local.
#         if m.return_name and m.return_type:
#             scope[m.return_name] = m.return_type
#         for extra in (m.extra_returns or []):
#             if extra.name and extra.type:
#                 scope[extra.name] = extra.type
#         _walk_block(m.body, c, src, tables, scope)
#
# def _walk_block(stmts: list, c: "ClassDecl", src: str,
#                  tables: "SymbolTables",
#                  scope: dict[str, TypeRef]) -> None:
#     """Walk a statement list, maintaining a name → TypeRef map so the
#     cell-assign diagnostics can resolve a local's array type. The scope
#     we receive is shared up the call stack within a single block; nested
#     structured bodies (IF/WHILE/FOR/...) get a child scope so locals
#     don't leak out of inner blocks."""
#     if not stmts:
#         return
#     for s in stmts:
#         if isinstance(s, VarDecl):
#             _check_typeref_shape(s.type, c.name, src, tables)
#             _check_vardecl_op(s, src)
#             scope[s.name] = s.type
#             continue
#         if isinstance(s, AssignStmt):
#             _check_assign_stmt(s, c, src, tables)
#             continue
#         if isinstance(s, SelfAssignStmt):
#             _check_self_assign_stmt(s, c, src, tables)
#             continue
#         if isinstance(s, IndexedAssignStmt):
#             _check_indexed_assign_stmt(s, c, src, tables, scope)
#             continue
#         if isinstance(s, IfStmt):
#             _walk_block(s.if_clause.body, c, src, tables, dict(scope))
#             for ec in (s.elif_clauses or []):
#                 _walk_block(ec.body, c, src, tables, dict(scope))
#             if s.else_body:
#                 _walk_block(s.else_body, c, src, tables, dict(scope))
#             continue
#         if isinstance(s, (WhileStmt, ForStmt, ForInStmt, ForEachStmt,
#                           LoopIterStmt)):
#             child = dict(scope)
#             # FOR / FOR-IN / FOR-EACH bind a loop variable visible in
#             # the body. A FOR (range loop) counter is int64, as the analyzer
#             # and the emitter have said since 2026-08-24 — this table said
#             # int32 until Phase 4 of the literal-typing design (2026-09-08).
#             # The others stay unresolved here.
#             if isinstance(s, ForStmt):
#                 child[s.var] = TypeRef("int64")
#             _walk_block(s.body, c, src, tables, child)
#             continue
#         if isinstance(s, CStyleForStmt):
#             child = dict(scope)
#             if isinstance(s.init, VarDecl):
#                 _check_typeref_shape(s.init.type, c.name, src, tables)
#                 _check_vardecl_op(s.init, src)
#                 child[s.init.name] = s.init.type
#             _walk_block(s.body, c, src, tables, child)
#             continue
#         if isinstance(s, MatchStmt):
#             for wc in (s.when_clauses or []):
#                 _walk_block(wc.body, c, src, tables, dict(scope))
#             if s.none_body:
#                 _walk_block(s.none_body, c, src, tables, dict(scope))
#             continue
#         if isinstance(s, TryStmt):
#             _walk_block(getattr(s, "body", None) or [], c, src, tables,
#                           dict(scope))
#             for h in (getattr(s, "handlers", None) or []):
#                 _walk_block(getattr(h, "body", None) or [], c, src,
#                               tables, dict(scope))
