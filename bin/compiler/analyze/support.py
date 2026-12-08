# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/support.py — shared AST-walk helpers
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.support
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Generic AST-walk helpers — recursive `yield`-walkers over the
#   dataclass AST plus a couple of small predicates — that the
#   `*_diagnostics.py` passes share. Pure structural utilities; nothing
#   here fires a diagnostic or depends on compiler state.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   These helpers were previously private to `module_driver.py`. They
#   moved here so the extracted diagnostic passes can reuse them without
#   importing `module_driver` (which would form an import cycle —
#   `module_driver` imports every diagnostic module to build the
#   analyzer pipeline).
#
#   The walkers share a common shape: each `_iter_<NodeType>` recurses
#   through lists, tuples, and dataclass fields, yielding every node of
#   the requested type. They short-circuit on `str | int | float | bool
#   | None` leaves so they don't descend into strings.
#
#   `_iter_class_name_refs` is the one specialised walker — it yields
#   `(name_string, context)` tuples where `context` is one of
#   `'CREATE'`, `'WHEN'`, `'EXTENDS'`, `'IMPLEMENTS'`, `'GROUP member'`.
#   It deliberately stops descent at `StructDecl.nested_decls` so
#   constant-case names inside a nested GROUP/ENUM aren't mistaken for
#   type names (Bug #61).
#
#   `_iter_method_stmts_in_order` walks statements in source order,
#   descending into IF/WHILE/FOR/MATCH/TRY/BLOCK bodies. Bug #30's
#   local-mode tracking depends on order, so this is its own helper.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   _all_inits(c)                              — primary + extra INITs
#   _operator_scopes(c)                        — (MethodDecl, declaring_target) per OPERATOR
#   _iter_type_refs(obj)                       — every TypeRef in a subtree
#   _iter_vardecls(obj)                        — every VarDecl
#   _iter_method_calls(obj)                    — every MethodCallExpr
#   _iter_field_accesses(obj)                  — every FieldAccess
#   _iter_self_assigns(obj)                    — every SelfAssignStmt
#   _iter_class_name_refs(obj)                 — (name, context, owner_node) triples
#   _iter_var_refs(obj)                        — every VarRef
#   _is_class_typed(t, class_names)            — predicate
#   _iter_method_stmts_in_order(body)          — source-order stmt walker
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.support — generic AST-walk helpers shared by the
analyzer / diagnostic passes.

These are pure structural utilities (recursive `yield`-walkers over the
dataclass AST, plus a couple of tiny predicates). They were previously
private helpers inside `module_driver.py`; they moved here so the
extracted `*_diagnostics.py` passes can reuse them without importing
`module_driver` (which would form an import cycle — `module_driver`
imports every diagnostic module to build the pipeline).

Nothing here fires a diagnostic or depends on compiler state.
"""

from __future__ import annotations

from enum import Enum

# Moved to common/ in Phase 6 of 11; the two marked names are re-exported for older importers.
from compiler.common.overload_resolution import (
    Resolution,
    _CROSS_FAMILY,  # noqa: F401
    _canon,
    _const_int,
    _is_literal,
    _literal_fits,
    resolve_overload,  # noqa: F401
    resolve_overload_strict,
)

from dataclasses import dataclass

# Per-class cached `fields` / `is_dataclass` (same answers; the walkers below ask per node).
from compiler.common.dataclass_fields import fields_of as dc_fields, is_dataclass

from compiler.common import primitives
from compiler.common.ces import CompilerInvariantError
from compiler.common.ast_nodes import *  # noqa: F401,F403  (AST node types)
from compiler.common.ast_nodes import (
    ClassDecl,
    MethodDecl,
)  # the names 4d.3's operator scopes spell out
from compiler.analyze.control_flow_scope import iter_statements
from compiler.common import template_names
from compiler.common.type_reading import (
    head_name,
    head_namespace,
    is_array_like,
    is_dynamic_array,
    is_sso_array,
)
from compiler.common.supertype_edges import (
    class_parent_ref,
    class_interface_refs,
    parent_refs,
    render_edge,
)


# Marker on a MethodDecl the serde pass injected: a codec SIGNATURE whose body
# build_ir's codec synthesis supplies later (analyze/serde_diagnostics.py).
SERDE_SYNTH = "__serde_synth__"


def is_injected_codec(method) -> bool:
    """True for a serde-injected codec method. Until build_ir fills it, its body
    is empty, so a check that judges a method BODY (does it return on every
    path, are its parameters read) has nothing of the developer's to judge.
    Since Phase 7 step 1 every check runs after the injection."""
    return bool(getattr(method, SERDE_SYNTH, False))


def _all_inits(c: "ClassDecl") -> list:
    """Multi-INIT support: yield every InitDecl on a class — `c.init`
    (the primary, first-source-order INIT) plus any subsequent
    overloads collected in `c.extra_inits`. Validators and the
    emitter walk this to apply per-INIT rules to all overloads.
    Returns [] when the class declares no INIT at all."""
    out = []
    if c.init is not None:
        out.append(c.init)
    out.extend(getattr(c, "extra_inits", []) or [])
    return out


def _operator_scopes(c: "ClassDecl") -> list:
    """Every `OPERATOR AS|INTO` body on `c`, as `(MethodDecl, declaring_target)`.

    A CONVERSIONS host is parked in `program.classes` as a NAMESPACE-kinded
    `ClassDecl` whose PRIVATE helpers are its `methods` and whose operators sit
    alongside in `operators` (`parse/parser/decl_toplevel.py`). So every arm
    that enumerates `c.methods` walked the helpers and skipped the operators —
    which is how 122 findings sat unreported inside the kernel's conversion
    hosts (Phase 4d.3).

    **Why a synthesized `MethodDecl` and not an adapter.** A `ConversionOp`
    carries no `name` and no `params`, the statement arms index the enclosing
    callable positionally (`ctx[4]`), and the return arm gates on
    `isinstance(..., MethodDecl)`. `ConversionOp`'s own docstring says its
    return fields "mirror MethodDecl so analyzer/emitter can reuse method-return
    logic" — so the cheapest faithful presentation is the one the AST author
    anticipated. An adapter would have cost the same eleven fields PLUS an
    `isinstance` widening at both return-arm guards and a signature widening on
    four `_check_return_*` helpers, i.e. strictly more code for the same reach.
    The synthesized decl is LOCAL to the caller's loop — never appended to
    `c.methods` — so nothing downstream can mistake it for a declared method.
    `name` is the operator's readable signature because E2052/E2053 print it.

    **`declaring_target`** is the canonical primitive name the operator declares
    it RETURNS, and is the one input `coercion.coercion_kind`'s
    `NARROW_BY_OPERATOR` arm needs (Brian's ruling, 2026-09-09): inside a
    conversion operator, a crossing INTO the type the operator declares it
    returns is admitted, because the operator IS the language's door for that
    narrowing and its own preceding range check is the proof. It is the TARGET,
    not the declared pair — the source of the final write is usually an
    intermediate, never the FROM type. It is `None` for a non-primitive return,
    which is what keeps the `String`-returning `NumberConverter` operators'
    sign-crossings visible rather than waving them through.
    """
    out = []
    for op in getattr(c, "operators", None) or []:
        src = getattr(getattr(op, "from_param", None), "type", None)
        rt = op.return_type
        m = MethodDecl(  # noqa: F405
            name=(
                f"OPERATOR {op.kind} (FROM "
                f"{getattr(src, 'name', '?')}) RETURNS "
                f"{getattr(rt, 'name', '?')}"
            ),
            params=[op.from_param] if op.from_param is not None else [],
            return_type=rt,
            return_name=op.return_name,
            body=op.body,
            extra_returns=list(getattr(op, "extra_returns", None) or []),
            returns_is_reference=getattr(op, "returns_is_reference", False),
            returns_is_mutable_reference=getattr(op, "returns_is_mutable_reference", False),
            return_is_pipe=getattr(op, "return_is_pipe", False),
            line=getattr(op, "line", 0),
            source_file=getattr(op, "source_file", "") or "",
        )
        target = None
        if rt is not None and not (
            getattr(rt, "is_array", False) or getattr(rt, "is_ndarray", False)
        ):
            target = primitives.canonical(getattr(rt, "name", "") or "") or None
        out.append((m, target))
    return out


def _iter_type_refs(obj):
    """Recursively walk any AST value; yield every TypeRef encountered."""
    if isinstance(obj, TypeRef):
        yield obj
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_type_refs(item)
    elif is_dataclass(obj):
        # E2067 follow-on: bare-name multi-assign (`name1, name2 := expr`)
        # has no leading type — `first_type` is a placeholder TypeRef("?").
        # Skip it so type validation doesn't try to resolve "?".
        skip_first_type = isinstance(obj, MultiAssignStmt) and getattr(
            obj, "first_is_existing", False
        )
        for f in dc_fields(obj):
            if skip_first_type and f.name == "first_type":
                continue
            yield from _iter_type_refs(getattr(obj, f.name))


# The string type-name fields `apply_aliases` rewrites, each paired with the
# field that holds its module qualifier apart (Phase 8 step 4).
_ALIASABLE_NAME_FIELDS = (("class_name", "class_namespace"), ("type_name", "type_name_namespace"))


def apply_aliases(obj, type_map: dict, func_map: dict | None = None) -> None:
    """#48 ALIAS — recursively rewrite every BARE aliased mention in `obj` (an AST
    subtree) to its fully-qualified form, in place. Two alias kinds:

      TYPE aliases (`type_map`, `ALIAS Mod::Type`) rewrite:
      • a bare `TypeRef` (a type-annotation position) → set `namespace`+`name`;
      • the string class/type-name fields `class_name` / `type_name` (a CREATE
        target, a THROW class, a MATCH-WHEN type) → the qualified `Mod::Type` string.

      NAMESPACE-FUNCTION aliases (`func_map`, `ALIAS Ns.func`) rewrite a bare CALL:
      • an implicit-self `MethodCallExpr(obj=SelfRef(), method=<func>, …)` → a
        namespace call `MethodCallExpr(obj=VarRef(Ns), method=<func>, used_arrow=False)`,
        so bare `func(args)` lowers to `Ns.func(args)` — the `Ns.` qualifier is no
        longer required after the alias.

    Everything else — already-qualified names, and every non-type / non-aliased
    identifier — is left untouched, so the alias replaces exactly the mentions the
    developer meant, file-wide."""
    fmap = func_map or {}
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for it in obj:
            apply_aliases(it, type_map, fmap)
        return
    if not is_dataclass(obj):
        return
    if isinstance(obj, TypeRef):
        if not getattr(obj, "namespace", None):
            a = type_map.get(getattr(obj, "name", None))
            if a is not None:
                obj.namespace = a.qualified_name_namespace
                obj.name = a.short_name
    elif isinstance(obj, MethodCallExpr) and isinstance(obj.obj, SelfRef) and obj.method in fmap:
        # A bare namespace-function call: retarget the implicit `self` receiver at
        # the namespace and switch to a `.`-call (namespaces are dot-called).
        ns_name = fmap[obj.method].qualified_name.partition(".")[0]
        obj.obj = VarRef(ns_name, line=getattr(obj, "line", 0))
        obj.used_arrow = False
    else:
        # A string type-name field and the field its qualifier is stored in
        # (Phase 8 step 4): CREATE / PANIC targets, a MATCH-WHEN arm type.
        for name_field, namespace_field in _ALIASABLE_NAME_FIELDS:
            val = getattr(obj, name_field, None)
            if (
                isinstance(val, str)
                and "." not in val
                and hasattr(obj, namespace_field)
                and getattr(obj, namespace_field) is None
                and val in type_map
            ):
                alias = type_map[val]
                setattr(obj, name_field, alias.short_name)
                setattr(obj, namespace_field, alias.qualified_name_namespace)
    for f in dc_fields(obj):
        apply_aliases(getattr(obj, f.name), type_map, fmap)


def _iter_vardecls(obj):
    """Recursively walk any AST value; yield every VarDecl encountered."""
    if isinstance(obj, VarDecl):
        yield obj
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_vardecls(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_vardecls(getattr(obj, f.name))


def _iter_method_calls(obj):
    """Recursively walk any AST value; yield every MethodCallExpr encountered."""
    if isinstance(obj, MethodCallExpr):
        yield obj
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_method_calls(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_method_calls(getattr(obj, f.name))


def _iter_try_stmts(obj):
    """Recursively walk any AST value; yield every TryStmt encountered (so a
    nested TRY inside an IF/FOR/RECOVER body is reached)."""
    if isinstance(obj, TryStmt):
        yield obj
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_try_stmts(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_try_stmts(getattr(obj, f.name))


def _iter_field_accesses(obj):
    """Recursively walk any AST value; yield every FieldAccess encountered."""
    if isinstance(obj, FieldAccess):
        yield obj
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_field_accesses(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_field_accesses(getattr(obj, f.name))


def _iter_self_assigns(obj):
    """Recursively walk any AST value; yield every SelfAssignStmt encountered."""
    if isinstance(obj, SelfAssignStmt):
        yield obj
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_self_assigns(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_self_assigns(getattr(obj, f.name))


def _iter_nidded_nodes(obj):
    """Recursively walk any AST value; yield every node carrying a `nid` — every
    AST node since Phase 7 of 11, step 17 (expression nodes only before that).
    Used by the step-10 nid-uniqueness assertion below."""
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_nidded_nodes(item)
    elif is_dataclass(obj):
        if hasattr(obj, "nid"):
            yield obj
        for f in dc_fields(obj):
            yield from _iter_nidded_nodes(getattr(obj, f.name))


def assert_nid_unique(programs, where=""):
    """Step 10: assert every node across the given parsed programs carries a
    unique `nid` (every AST node since Phase 7 of 11, step 17; expressions only
    before). A collision means a node was duplicated without
    re-stamping (e.g. a stray deepcopy that inherited its source's nid) — and
    the side-table re-key (step 13) plus the whole nid foundation depend on
    per-node uniqueness. Runs post-parse / pre-emit (before the emit-time
    rewrite/deepcopy sites that step 11 re-stamps), so it scopes to fresh
    parser output across the local program + every dep program in this process.

    Pure check. Raises AssertionError naming the colliding nids on failure."""
    seen = {}
    collisions = {}
    for prog in programs:
        if prog is None:
            continue
        for node in _iter_nidded_nodes(prog):
            nid = node.nid
            # Reaching the SAME object twice is not a collision — it is one node
            # seen down two paths. `program.conversions` is a derived VIEW of the
            # NAMESPACE classes carrying operators, so every conversions-host node
            # is reachable both ways. A collision means two DISTINCT objects share
            # an nid, which is what this check exists to catch.
            if seen.get(nid) is node:
                continue
            if nid in seen:
                collisions.setdefault(nid, [type(seen[nid]).__name__]).append(type(node).__name__)
            else:
                seen[nid] = node
    if collisions:
        detail = "; ".join(f"nid={k}: {kinds}" for k, kinds in list(collisions.items())[:10])
        raise AssertionError(
            f"nid collision{f' ({where})' if where else ''}: "
            f"{len(collisions)} duplicated nid(s) across {len(seen)} nodes — {detail}"
        )


def _iter_class_name_refs(obj):
    """Recursively walk any AST value; yield (name_string, context, owner_node)
    for every place a user-supplied class/type name appears as a string
    (possibly with a module qualifier 'ns::Name').

    Contexts: 'CREATE', 'WHEN', 'EXTENDS', 'IMPLEMENTS', 'GROUP member'.

    THE THIRD ELEMENT IS THE OWNING NODE, and it is why this yields a triple
    rather than the pair it carried until 2026-09-03. Every name here is parked
    in a bare `str` — `ClassDecl.implements` is a `list[str]`, `GroupDecl.members`
    likewise — so the name itself has no position, and the one consumer
    (`cross_module_diagnostics`) could not report a location for it. It raised a
    bare `ValueError` instead, and an undeclared `IMPLEMENTS` reached the
    developer as a PYTHON TRACEBACK (gh #260).

    The node is the DECLARATION that holds the name, not the name: a `ClassDecl`
    for EXTENDS/IMPLEMENTS, the `CreateExpr` for CREATE, the `WhenClause` for
    WHEN. So the caret lands on the class header rather than under the offending
    identifier — the best available, because a `list[str]` cannot carry a span.
    Tightening that means giving those lists real nodes, which is a parser
    change and a separate piece of work."""
    if isinstance(obj, CreateExpr):
        if obj.class_name:
            yield (obj.qualified_class_name, "CREATE", obj)
    elif isinstance(obj, WhenClause):
        yield (obj.qualified_type_name, "WHEN", obj)
    elif isinstance(obj, GroupDecl):
        for m in obj.qualified_members:  # as written: the use-name is a lookup key
            yield (m, "GROUP member", obj)
    elif isinstance(obj, ClassDecl):
        # Each edge in its written spelling, located at its span-carrying ref:
        # the ref holds the token span of the NAME, while the ClassDecl spans the
        # whole class body (the caret would sit under `CLASS`).
        _ext = class_parent_ref(obj)
        if _ext is not None:
            yield (render_edge(_ext), "EXTENDS", _ext)
        for impl in class_interface_refs(obj):
            yield (render_edge(impl), "IMPLEMENTS", impl)
    elif isinstance(obj, StructDecl):
        # Bug #61: nested GROUP / ENUM inside a STRUCT body (e.g.
        # `STRUCT STATUS { GROUP Kind { SUCCESS, PARTIAL_SUCCESS, FAILURE }
        # ; Kind kind }`) are enum-like — their members are constant
        # cases, NOT type names. Recurse only into the regular fields,
        # not `nested_decls`, so the bare-name validator doesn't try to
        # resolve `SUCCESS` etc. as a type. The fields themselves still
        # walk normally so any type-ref inside a field type is checked.
        for fld in obj.fields:
            yield from _iter_class_name_refs(fld)
        return
    # Always recurse into children to reach nested CreateExpr/WhenClause.
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_class_name_refs(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_class_name_refs(getattr(obj, f.name))


def _iter_var_refs(obj):
    """Recursively walk any AST value; yield every VarRef encountered."""
    if isinstance(obj, VarRef):
        yield obj
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_var_refs(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_var_refs(getattr(obj, f.name))


def _is_class_typed(t: "TypeRef", class_names: set) -> bool:
    """A return-position type counts as 'class-typed' for the multi-
    return REFERENCE homogeneity rule when its name resolves to a
    user-declared CLASS (not a primitive, String, STATUS, or array).
    Arrays of class types are also class-typed for this rule's purposes."""
    if t is None:
        return False
    return t.name in class_names


def _iter_method_stmts_in_order(body):
    """Yield statements in source order, descending into every nested block
    (IF / ELSE IF / ELSE arms, loops, MATCH and VALUE MATCH arms, WHEN IMPLEMENTS
    arms, TRY / RECOVER / FINALLY). Used by Bug #30's local-mode tracking — order
    matters for mode-flip detection. MVP: scope is shared across nested blocks (a
    HANDLE-declared local stays HANDLE inside an IF body); no per-branch
    isolation. Sufficient for the V1 'no mode flips' rule.

    The descent is `control_flow_scope.iter_statements`, derived from the nodes'
    fields (Phase 7 of 11, step 11). The named list it replaces never entered a
    WHEN IMPLEMENTS arm and read an IF's ELSE before its THEN."""
    yield from iter_statements(body)


# DEAD-CANDIDATE 2026-10-08 — replaced by control_flow_scope.iter_statements
# (Phase 7 of 11, step 11): the named list missed WhenImplementsStmt.if_body and
# probed a `then_body` no node has. Remove after a clean full-suite run.
#     """Yield statements in source order, descending into IF/WHILE/FOR/MATCH/
#     TRY/BLOCK bodies. Used by Bug #30's local-mode tracking — order matters
#     for mode-flip detection. MVP: scope is shared across nested blocks (a
#     HANDLE-declared local stays HANDLE inside an IF body); no per-branch
#     isolation. Sufficient for the V1 'no mode flips' rule."""
#     for stmt in body:
#         yield stmt
#         # Recurse into block-bodied statements.
#         for attr in ("body", "then_body", "else_body", "finally_body"):
#             sub = getattr(stmt, attr, None)
#             if isinstance(sub, list):
#                 yield from _iter_method_stmts_in_order(sub)
#         # IfStmt: if_clause + elif_clauses
#         if hasattr(stmt, "if_clause"):
#             yield from _iter_method_stmts_in_order(stmt.if_clause.body)
#         if hasattr(stmt, "elif_clauses"):
#             for ec in stmt.elif_clauses:
#                 yield from _iter_method_stmts_in_order(ec.body)
#         # MatchStmt + ValueMatchStmt: when_clauses
#         if hasattr(stmt, "when_clauses"):
#             for wc in stmt.when_clauses:
#                 yield from _iter_method_stmts_in_order(wc.body)
#         if hasattr(stmt, "none_body") and isinstance(stmt.none_body, list):
#             yield from _iter_method_stmts_in_order(stmt.none_body)
#         if hasattr(stmt, "default_body") and isinstance(stmt.default_body, list):
#             yield from _iter_method_stmts_in_order(stmt.default_body)
#         # TryStmt catch_clauses
#         if hasattr(stmt, "catch_clauses"):
#             for cc in stmt.catch_clauses:
#                 yield from _iter_method_stmts_in_order(cc.body)


# ── headers serialization (relocated from module_driver.py, 3b) ──────────────

# Header-serialization context (Bug #301). While `write_headers_file` runs, a
# module's references to its OWN declared types are serialized FULLY-QUALIFIED
# (`mda::TextColumn`, `ENVZN::String`) — a module's .headers is its public
# contract, and stating own types by fully-qualified name is what lets a consumer
# that declares a same-named type still resolve the reference to THIS module. The
# fix is universal — the kernel qualifies its own types to `ENVZN::` too; the
# emitter decides bare-vs-qualified at emit time (kernel types stay bare in C++
# via `using namespace ENVZN`, so this contract change is emit-neutral for them).
# Set only for the duration of write_headers_file; None elsewhere, so the
# diagnostic-message callers of `_typeref_to_str` never qualify.
_HEADERS_OWN_CTX: "tuple[str, frozenset[str]] | None" = None


def _typeref_to_str(t: TypeRef) -> str:
    """Serialize a TypeRef back to Envzn declaration syntax."""
    # Cross-module lambda signature (I.F.v): a `LAMBDA` param with an inferred
    # signature serializes as `LAMBDA(t1, t2) -> r` so a consumer can type a
    # lambda literal passed to it. A bare (uninferred) LAMBDA falls through.
    if t.name == "LAMBDA" and getattr(t, "lambda_param_types", None):
        _pts = ", ".join(_typeref_to_str(p) for p in t.lambda_param_types)
        _lrt = t.lambda_return_type
        _rt = _typeref_to_str(_lrt) if _lrt is not None else "void"
        return f"LAMBDA({_pts}) -> {_rt}"
    # The (possibly fully-qualified) HEAD name — #301: a module's own type is
    # stated FQN (`mda::Column`). Computed once so the parametric forms below
    # carry the qualifier too (`mda::Column[K, V]`), not just the bare head.
    if t.namespace:
        qname = f"{t.namespace}::{t.name}"
    elif _HEADERS_OWN_CTX is not None and t.name in _HEADERS_OWN_CTX[1]:
        qname = f"{_HEADERS_OWN_CTX[0]}::{t.name}"
    else:
        qname = t.name
    base = qname
    if len(t.params) >= 2:
        # Any multi-param parametric type (`ChainedHashEntry[K, V]`,
        # `Dictionary[K, V, H]`, …) serialises with the comma form.
        # (Phase 2 removed the legacy `[K: V]` colon syntax from the
        # reader; the writer must match it, or the headers reader chokes —
        # a leading `[K` is misread as a fixed-array bound, firing E2042.
        # The single-param `OF` branch below would also silently drop
        # params[1:], so multi-param types must NOT route through it.)
        inner = ", ".join(_typeref_to_str(p) for p in t.params)
        base = f"{qname}[{inner}]"
    elif t.name == "Set" and t.params:
        base = f"{{{{ {_typeref_to_str(t.params[0])} }}}}"
    elif t.params:
        # BRACKET form, not `OF` — gh #206. The reader's `X OF Y` arm special-cases
        # `Array`: `Array OF T` parses to `TypeRef(T, is_array=True)`, i.e. the RAW
        # array `T[]`, because `OF`/`Array<T>` are the legacy spellings of the raw
        # array. But the writer reached this branch for the kernel CLASS `Array[T]`,
        # so a single-param `Array` did not survive its own round trip: the declaring
        # module lowered the param `const Array<...>*` while every consumer re-read it
        # as `const EvArray<...>&`, and the call site handed an owning handle to a
        # pointer (clang E9028, `Networking/tests` unbuildable since 2026-08-10).
        # The bracket form is what the multi-param branch above already emits and what
        # `_format_type_params` calls canonical; for every OTHER single-param type the
        # two spellings re-parse identically, so this is a no-op except where it is a
        # fix. A genuine raw array never reaches here — it carries `is_array` with no
        # `params` and renders as `T[]` below.
        base = f"{qname}[{_typeref_to_str(t.params[0])}]"
    # #31 dense N-D array types (`float64[,]` spine, `float64[3,4]` fixed) — the
    # comma form. Without this the `[,]` was dropped and a spine param serialized
    # as a bare scalar (`float64`), so a consumer's `.headers` mis-saw ND params.
    if getattr(t, "is_ndarray", False):
        _nd = getattr(t, "nd_dims", None)
        if _nd:
            base = f"{base}[{','.join(str(getattr(d, 'value', d)) for d in _nd)}]"
        else:
            base = f"{base}[{',' * ((getattr(t, 'nd_rank', 2) or 2) - 1)}]"
        return base
    # Fixed-capacity `T[N]` and SSO `T[N+]`. Without this the brackets were
    # DROPPED and the field serialized as a bare scalar — `DynamicString`'s
    # `PRIVATE char32[128+] data` reached a consumer's `.headers` as
    # `PRIVATE char32 data`, i.e. a plain primitive. Any consumer computing over
    # dep fields then concluded DynamicString was trivially copyable, so the
    # kernel build and a module build DISAGREED about it (caught by
    # identitySmoke's `relocatable` assertions). Exactly the failure the `[,]`
    # N-D case above was fixed for; `fixed_dims`/`is_sso` were simply missed.
    # Mutually exclusive with `is_array` per ast_nodes.TypeRef.
    _fd = getattr(t, "fixed_dims", None) or []
    if _fd:
        _dims = ",".join(
            str(
                getattr(d, "value", None)
                if getattr(d, "value", None) is not None
                else getattr(d, "const_name", d)
            )
            for d in _fd
        )
        base = f"{base}[{_dims}{'+' if getattr(t, 'is_sso', False) else ''}]"
    elif t.is_array:
        base = f"{base}[]"
    if t.is_optional:
        base = f"{base}?"
    return base


def set_headers_own_ctx(v) -> None:
    """Set/clear the headers self-qualification context.

    `_typeref_to_str` lives here but `write_headers_file` (the only writer) lives
    in driver/headers_writer.py, and a plain assignment there would bind a DIFFERENT
    module global — invisible to the reader. This setter is the seam."""
    global _HEADERS_OWN_CTX
    _HEADERS_OWN_CTX = v


# ─────────────────────────────────────────────────────────────────────────────
# Universal call-site resolution — DESIGN_QUEUE, `universal-callsite-checker`
#
# Plan: docs/specifications-drafted/universal-callsite-checker-design.md
#
# WHY THIS LIVES HERE. It must be callable from `analyze/` (which is obliged to
# ask the five call-site questions) and from `evir/` (which currently answers
# them, in `build_ir/type_inference.method_id`, one phase too late to reject
# anything). `analyzer_support` is the module both already import — indeed
# `type_inference.py:11` already imports `resolve_overload` from here, so the
# seam is half-built and this finishes it rather than inventing one.
#
# WHY A SECOND MATCHER, rather than reusing `resolve_overload` above. That
# function ends `return candidates[0]` — the documented "historical first-match"
# — so it answers None ONLY when `candidates` is empty. Its caller in
# `type_inference.method_id` guards `if decl is None`, which the empty-candidate
# early-return above it has already handled, making that guard STRUCTURALLY
# UNREACHABLE. The consequence is not cosmetic: a call whose arguments match no
# declared overload is silently resolved to the FIRST-DECLARED one and stamped
# as if resolved. A checker built on that compares arguments against a signature
# derived from those same arguments, agrees with everything, and ships as a
# silent no-op.
#
# `resolve_overload` is left EXACTLY as it is — evir's lowering and the
# FINAL-method inliner depend on its fallback, and changing it would alter emit.
# This is an additive, strict sibling that reports "I could not tell" instead of
# guessing.
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CalleeSignature:
    """What a call site needs to know about the thing it calls.

    Deliberately carries the DECLARED shape, never the call's own arguments —
    see the module note above on why that distinction is the point.
    """

    owner: str | None = None  # declaring type; "FOREIGN" for a bind
    name: str = ""
    params: tuple = ()  # declared param TypeRefs, in order
    return_slots: tuple = ()  # declared return TypeRefs, in order
    variadic: bool = False  # a trailing `...` param — arity is open
    origin: str = ""  # class | interface | primitive | init | foreign
    decl: object | None = None  # the MethodDecl / InitDecl itself


# Reserved bucket key holding an owner's declared type parameters. A "\x00"
# prefix cannot collide with a method name, so the bucket stays a plain
# name -> overloads mapping everywhere else.
_TYPE_PARAMS_KEY = "\x00tparams"
_TYPE_PARAMS_ORDER_KEY = "\x00tparams-order"

# Reserved key marking an owner as a STRUCT and holding its declared fields.
# Its presence is what distinguishes "constructed from a field list" from
# "constructed by an INIT" — the two are different language constructs and the
# checker must not blur them into one.
_STRUCT_FIELDS_KEY = "\x00fields"

# Reserved top-level key holding the program the index was built from, so a
# candidate's declared parameter types resolve in that program's universe
# (`resolve_callee`; Phase 8 of 11, steps 11–16).
_PROGRAM_KEY = "\x00program"


# DEAD-CANDIDATE 2026-11-11 — moved to common/overload_resolution._const_int (imported
# above) so overload resolution folds `0 - 2` as the adoption rule does; remove after a
# clean full-suite run.
# def _const_int(expr):
#     """The value of a compile-time-constant integer expression, or None.
#
#     `computeBitsN(52, 0 - 1074, ...)` writes a negative constant as a
#     subtraction, and the adoption rule should treat it exactly as it treats
#     `-1074`: the value is known at compile time, so the expression has no more
#     inherent width than a literal does. Only `+`/`-` over constants — this is a
#     width question, not a constant folder, and anything it cannot evaluate
#     simply falls through to the ordinary type comparison.
#     """
#     if isinstance(expr, INTEGER_LITERALS):
#         return getattr(expr, "value", None)
#     if isinstance(expr, UnaryExpr) and getattr(expr, "op", None) in ("-", "+"):
#         v = _const_int(getattr(expr, "expr", None))
#         return None if v is None else (-v if expr.op == "-" else v)
#     if isinstance(expr, BinaryExpr) and getattr(expr, "op", None) in ("+", "-"):
#         l = _const_int(getattr(expr, "left", None))
#         r = _const_int(getattr(expr, "right", None))
#         if l is None or r is None:
#             return None
#         return l + r if expr.op == "+" else l - r
#     return None


def _const_fits(expr, param_type) -> bool:
    """`_literal_fits` widened to any compile-time-constant integer expression."""
    v = _const_int(expr)
    if v is None:
        return False
    prim = primitives.get(_canon(head_name(param_type) or ""))
    if prim is None or prim.kind not in ("signed_int", "unsigned_int", "byte", "binary"):
        return False
    lo, hi = primitives.int_range(prim)
    return lo is not None and lo <= v <= hi


def _signature_of(decl, owner, name, origin):
    """A declaration -> CalleeSignature. Reads the DECLARED shape only."""
    params = tuple(getattr(decl, "params", None) or ())
    variadic = any(getattr(p, "variadic", False) for p in params)
    slots = []
    rt = getattr(decl, "return_type", None)
    if rt is not None:
        slots.append(rt)
    for ex in getattr(decl, "extra_returns", None) or []:
        et = getattr(ex, "type", None)
        if et is not None:
            slots.append(et)
    return CalleeSignature(
        owner=owner,
        name=name,
        params=params,
        return_slots=tuple(slots),
        variadic=variadic,
        origin=origin,
        decl=decl,
    )


def _callee_bare_name(raw):
    """A declaration key from a possibly module-qualified / templated name:
    `mod::Widget[T]` -> `Widget`. Mirrors the peeling `_bare_type_name` does in
    the evir indexers, kept local so this module stays import-free of `evir`."""
    if template_names.is_instance_name(raw):
        return raw  # M1 (§6.3.1): an instance keeps its whole name — declaration_key
    if not raw:
        return None
    s = str(raw).split("::")[-1]
    for sep in ("<", "[", " "):
        if sep in s:
            s = s.split(sep)[0]
    return s.strip() or None


def _iter_nested_structs(container, _depth=0):
    """Every STRUCT reachable from a program or decl, nested ones included.

    A struct may be declared at file scope or inside a class/struct body
    (`PRIVATE STRUCT FirstUnitInfo` inside UTFCodec), and both are constructible
    from a CREATE site, so both must be indexed.
    """
    if container is None or _depth > 8:
        return
    for st in getattr(container, "structs", None) or []:
        yield st
        yield from _iter_nested_structs(st, _depth + 1)
    for d in getattr(container, "nested_decls", None) or []:
        if isinstance(d, StructDecl):
            yield d
        yield from _iter_nested_structs(d, _depth + 1)
    for c in getattr(container, "classes", None) or []:
        yield from _iter_nested_structs(c, _depth + 1)


def _type_shape(t, subst):
    """A written type as a comparable value, with type parameters read through
    `subst` (parameter name -> the shape of the type it stands for)."""
    if t is None:
        return None
    name = getattr(t, "name", None)
    params = tuple(getattr(t, "params", None) or ())
    is_array = bool(getattr(t, "is_array", False))
    dims = tuple(repr(d) for d in (getattr(t, "fixed_dims", None) or ()))
    if name in subst and not params:
        # `T` is the argument's shape; `T[]` is that shape with the array kept.
        head, arg_is_array, arg_dims = subst[name] or (None, False, ())
        return (head, arg_is_array or is_array, arg_dims + dims)
    return (
        (name, getattr(t, "namespace", None), tuple(_type_shape(p, subst) for p in params)),
        is_array,
        dims,
    )


def _method_param_shape(method, subst) -> tuple:
    """A method's parameter list as the overload matcher tells overloads apart:
    each parameter's written type, in order."""
    return tuple(
        _type_shape(getattr(p, "type", None), subst)
        for p in (getattr(method, "params", None) or ())
    )


def build_callee_index(program, dep_programs=None):
    """{owner_name: {member_name: [decl, ...]}} — every overload of every method,
    own + EXTENDS chain, own-first so a child override shadows the parent's, AND
    the class's OWN `INIT`s. A constructor builds the class it names, so `CREATE
    Foo(args)` and `PANIC Foo(args)` resolve against Foo's INITs only, never a
    parent's: the rule `SUPER` follows (Brian, 2026-10-19; 2026-10-28). An
    interface has no INIT.

    Mirrors `evir/build_ir/indexers._index_class_method_overloads`, with two
    deliberate differences:

    * **`INIT`s are indexed too**, under the reserved key `INIT`. A `CREATE
      Foo(args)` is a call site like any other and resolves to an `InitDecl`;
      `_all_inits` above already enumerates the primary INIT plus `extra_inits`.
      Constructor argument-TYPE checking has had no cover since E6072 was retired
      (2026-08-28), whose own docstring hands the job to this checker by name.
    * it is built from `analyze`'s inputs (`program` + `dep_programs`), which are
      the same two the evir indexer takes — nothing evir-only is involved, which
      is what makes the resolver hostable on this side of the phase boundary.

    PRIMITIVE blocks (`PRIMITIVE Number { }`, `PRIMITIVE opaque { }`) are NOT
    indexed here yet — that is a later phase, and it is the single cause of ~46
    of the kernel's unresolved call sites. Until then those resolve UNDECIDABLE,
    which is the honest answer and never a diagnosis.
    """
    by_name: dict = {}
    idx_foreign: dict = {}

    def register(decl, module):
        """Index a decl under its BARE name and, for a dependency, additionally
        under `module::Name`.

        The qualified key is what stops a LOCAL class shadowing a dependency's
        same-named one. `Data` declares its own `TextColumn` AND holds a field
        typed `mda::TextColumn`; with bare keys only, whichever registered first
        won and 15 call sites resolved against the wrong class — reported as
        "no such method" for methods that plainly exist. `_check_create_args`
        hit this same hazard and settled for DECLINING to check a qualified head
        ("that dropped the qualifier and fired a spurious E2057"); keeping the
        qualifier resolves it properly instead of stepping around it.
        `negatives/localClassShadowedByDep` and `qualifiedCreateDepShadowed`
        pin the shape.
        """
        nm = getattr(decl, "name", None)
        if not nm:
            return
        bare = _callee_bare_name(nm)
        # Local-first for the BARE key (the #301 local-shadow rule): `program`
        # is walked before the deps and `setdefault` keeps the first winner.
        if bare:
            by_name.setdefault(bare, decl)
        if module:
            # The module's own key, `(name, module)` (Phase 8 of 11, step 6b;
            # it was the joined `module::Name` string).
            by_name.setdefault((bare or nm, module), decl)

    srcs = [(program, getattr(program, "module_name", None) or None)]
    if dep_programs:
        if isinstance(dep_programs, dict):
            srcs.extend((prog, name) for name, prog in dep_programs.items())
        else:
            srcs.extend((prog, getattr(prog, "module_name", None)) for prog in dep_programs)
    for src, module in srcs:
        for c in getattr(src, "classes", []) or []:
            register(c, module)
        for i in getattr(src, "interfaces", []) or []:
            register(i, module)
        # PRIMITIVE blocks carry methods too (V1 Part G): `PRIMITIVE Number { }`,
        # `PRIMITIVE opaque { }`. `_index_class_method_overloads` indexes only
        # classes and interfaces, which is why `number->asF64`, `number->kind`,
        # `number->asI128` and `opaque->loaded` — ~46 kernel call sites — resolved
        # against nothing at all. Brian's ruling (2026-08-28): number / complex /
        # decimal128 are classes with methods and get checked like any other.
        #
        # The name is registered BOTH as declared (`Number`) and folded to its
        # primitive spelling (`number`), because a call site records the receiver
        # under the primitive name while the block is declared under the class
        # one — the mismatch is the whole reason these looked unresolvable.
        for pr in getattr(src, "primitives", []) or []:
            register(pr, module)
        # STRUCTs are CONSTRUCTED like classes — `CREATE FirstUnitInfo(...)` —
        # so a CREATE site resolves to a struct exactly as it would to a class.
        # Leaving them out meant every such site reported UNDECIDABLE: 335 in
        # the kernel alone. They were never unknowable — never looked up.
        #
        # NESTED decls have to be walked, not just the top-level list. The 256
        # `CREATE FirstUnitInfo` sites are one `PRIVATE STRUCT` declared INSIDE
        # UTFCodec's class body, so it never appears in `program.structs`; a
        # top-level-only sweep finds 79 of 335 and calls the rest unknowable.
        for st in _iter_nested_structs(src):
            register(st, module)

    # A method-carrying PRIMITIVE is declared `PRIMITIVE Number { }` and parsed
    # as an ordinary ClassDecl named `Number`, while every CALL SITE records the
    # receiver under the PRIMITIVE spelling — `number`. Nothing bridged the two,
    # so `number->asF64`, `number->kind`, `number->asI128` and `opaque->loaded`
    # resolved against nothing: ~46 kernel call sites, all of them methods that
    # plainly exist. Alias the primitive name onto the declaring class.
    #
    # `primitives.lower()` is the authority for the pairing (it maps `number` to
    # its backing `Number`), so the mapping is read from the primitive table
    # rather than guessed from capitalisation.
    # FOREIGN binds live on `program.foreigns`, a flat list that the symbol
    # tables never fold in — which is exactly why an FFI call's return type reads
    # UNKNOWN in `analyze` and why `FOREIGN::log(x)` censused as `?->log`. They
    # are indexed here under the reserved owner "FOREIGN" (Brian's ruling,
    # 2026-08-28: every callee has an owner), so an FFI call resolves like any
    # other and its declared signature is available for checks (b)-(e).
    #
    # A ForeignDecl parallels a MethodSig — name, params, return_type — so it
    # needs no special shape. FOREIGN scope is PER-FILE (§17), which this index
    # does not model; that is safe in the resolving direction (a bind declared in
    # another file of the same module resolves rather than being reported
    # missing) and the per-file scoping stays with `_validate_all_foreigns`,
    # whose diagnostic half is P7's business.
    # A FOREIGN bind is declared at the top of EVERY FILE that uses it (§17
    # scopes it per-file), so one C function is bound many times over a module:
    # four files each declare `ev_convert_u32_to_i32(uint32) RETURNS int32`
    # identically. Appending them all makes one declaration look like four
    # competing overloads, and the matcher — correctly, given what it was
    # handed — called the result AMBIGUOUS. 51 kernel call sites, every one of
    # them a single unambiguous function.
    #
    # So identical re-declarations FOLD. The signature is the identity: same
    # name, same parameter types in order, same return type. A bind that
    # genuinely DIFFERS still lands beside the others as a real overload — and
    # if two files bind the same name to different signatures, that is a
    # conflict worth reporting, which P7 does with a located diagnostic rather
    # than by silently keeping one.
    def _bind_shape(fd):
        params = tuple(
            getattr(getattr(pp, "type", None), "name", None)
            for pp in (getattr(fd, "params", None) or ())
        )
        return (
            getattr(fd, "name", None),
            params,
            getattr(getattr(fd, "return_type", None), "name", None),
        )

    seen_binds: set = set()
    for src, module in srcs:
        for fd in getattr(src, "foreigns", []) or []:
            nm = getattr(fd, "name", None)
            if not nm:
                continue
            shape = _bind_shape(fd)
            if shape in seen_binds:
                continue
            seen_binds.add(shape)
            idx_foreign.setdefault(nm, []).append(fd)

    for _prim in primitives.PRIMITIVES:
        prim_name = getattr(_prim, "name", None)
        if not prim_name:
            continue
        backing = primitives.lower(prim_name)
        if backing and backing in by_name:
            by_name.setdefault(prim_name, by_name[backing])

    idx: dict = {}
    if idx_foreign:
        idx["FOREIGN"] = idx_foreign

    def collect(decl, bucket, seen, own=True, subst=None, shapes=None):
        # A method the child declares again hides its parent's: `Dictionary`
        # re-declares `iterator()` that `Collection OF K` also declares, and
        # `Queue` overrides `Stack`'s `peek()`. Indexing both made one method two
        # rival overloads of one signature, and the matcher — correctly, given
        # what it was handed — called every such call AMBIGUOUS. The signature is
        # compared in the CHILD's terms: the parent's type parameters are read as
        # the arguments the EXTENDS edge passes (`Collection OF K`: T is K).
        subst = subst or {}
        shapes = {} if shapes is None else shapes
        for m in getattr(decl, "methods", []) or []:
            name = getattr(m, "name", None)
            shape = _method_param_shape(m, subst)
            if not own and shape in shapes.get(name, ()):
                continue
            shapes.setdefault(name, set()).add(shape)
            bucket.setdefault(name, []).append(m)
        # INTERFACEs have no constructor and no `.init` attribute at all, so
        # `_all_inits` (which reads `c.init` directly) is class-only. Guard on
        # the attribute rather than the type name — a STRUCT or another
        # constructible decl should index its INITs here too if it grows them.
        # OWN INITs only: INITs are not inherited. Merging the EXTENDS chain's
        # made `PANIC IndexOutOfBoundsError(msg)` AMBIGUOUS against `Error`'s
        # INIT(String), and could resolve a CREATE to a parent's constructor.
        if own and hasattr(decl, "init"):
            for ini in _all_inits(decl):
                bucket.setdefault("INIT", []).append(ini)
        # A STRUCT gets NO synthesised constructor. It is not allowed to carry
        # functions at all — it is a frame for data fields (Brian, 2026-08-29) —
        # so inventing an InitDecl for it would model a capability the language
        # does not give it, and would be a FABRICATED signature of exactly the
        # kind this resolver exists to stop trusting. `Pow5Entry(lo, hi)` is
        # AGGREGATE INITIALISATION against the field list, and it is checked as
        # that, below, against `.fields` directly.
        # Every EXTENDS parent — a class's one, an interface's one or more
        # (I.K.ii(a)) — by its declaration key.
        for parent_ref in parent_refs(decl):
            bare_parent = _callee_bare_name(parent_ref.name)
            # A qualified parent is its module's declaration; an unqualified one
            # the bare, local-first entry (Phase 8 of 11, step 6b).
            pname = (
                (bare_parent, parent_ref.namespace)
                if getattr(parent_ref, "namespace", None)
                else bare_parent
            )
            if not bare_parent or pname in seen:
                continue
            seen.add(pname)
            parent = by_name.get(pname)
            if parent is not None:
                parent_tps = [
                    tp if isinstance(tp, str) else getattr(tp, "name", "")
                    for tp in (getattr(parent, "type_params", None) or ())
                ]
                parent_subst = {
                    tp: _type_shape(arg, subst)
                    for tp, arg in zip(parent_tps, getattr(parent_ref, "params", None) or ())
                }
                collect(parent, bucket, seen, own=False, subst=parent_subst, shapes=shapes)

    for name, decl in by_name.items():
        bucket = idx.setdefault(name, {})
        collect(decl, bucket, {name})
        # A TEMPLATE's own type parameters, recorded so the matcher can tell an
        # unbound `T` from a concrete type it simply does not recognise. Without
        # this, `CREATE Column[T](float64[])` compares `T[]` against `float64[]`,
        # finds no match, and reports NO_MATCH — a hard error — for a call that
        # is correct and cannot be decided until monomorphization (#76).
        tps = getattr(decl, "type_params", None)
        if tps:
            bucket[_TYPE_PARAMS_KEY] = frozenset(tps)
            # ...and IN DECLARATION ORDER, for the one consumer that binds them
            # positionally against a receiver's type arguments
            # (`expr_diagnostics._bind_receiver_type_param`, 2026-09-08). A
            # frozenset answers "is this name a type parameter"; it cannot
            # answer "which argument is `V`".
            bucket[_TYPE_PARAMS_ORDER_KEY] = tuple(tps)
        # Structs are flagged, not given members. A struct has no methods by
        # construction, which makes two things decidable that were not: an
        # aggregate initialisation is checked against the FIELDS, and a method
        # call on a struct receiver is wrong no matter what the name is.
        # Test the TYPE, not the attributes. A PRIMITIVE block also carries a
        # `fields` list and no `.init`, so duck-typing on those two flagged
        # `PRIMITIVE opaque` as a struct and turned all 16 `opaque->loaded`
        # calls into "this receiver can never have a method" — the exact
        # opposite of true. `isinstance` is the only honest test here.
        if isinstance(decl, StructDecl):
            bucket[_STRUCT_FIELDS_KEY] = tuple(getattr(decl, "fields", ()) or ())
    # The program the index was built from: `resolve_callee` resolves a
    # candidate's declared parameters against that program's run universe.
    idx[_PROGRAM_KEY] = program
    return idx


# A receiver this pass CAN read but which has no declared method surface yet
# (gh #251/#252 — the array surface is a name-keyed dict in expr_typing, not a
# declaration). Distinct from `None`, which means the receiver was unreadable.
ARRAY_RECEIVER = "\x00array"


def is_array_receiver(t) -> bool:
    """Does this resolved type denote an ARRAY rather than its element type?

    A TypeRef for `String[2,2]` carries the ELEMENT name in `.name` with the
    array-ness recorded BESIDE it, so reading `.name` alone attributes
    `names->dim(0)` to `String` and reports a missing method for one that
    exists on the array. That mis-attribution is gh #251/#252.

    All four spellings count, and missing one is how the bug comes back:
    the dynamic `T[]` (`is_array`), the fixed `T[N]` and SSO `T[N+]` (both
    `fixed_dims`), and the N-D `T[R,C]` (`is_ndarray`). N-D is the one that
    sets NEITHER `is_array` NOR `fixed_dims`, which is exactly how
    `ndObjectArraySmoke` regressed when a blanket receiver skip stopped
    covering for the incomplete test underneath it. A resolved type states every
    spelling as its kind (`is_array_like`)."""
    return is_array_like(t)


def receiver_type_name(call, expr_types) -> str | None:
    """The receiver's declared type name, or None when it cannot be read.

    None is not a failure — it is the honest 'this pass cannot see the receiver
    here', and it tallies as UNDECIDABLE rather than as a missing method.
    """
    recv = getattr(call, "obj", None)
    if recv is None:
        return None
    # `FOREIGN::name(...)` is parsed as MethodCallExpr(VarRef("FOREIGN"), name).
    # The receiver is not a value and types as `?`, which is why FFI calls
    # censused as `?->log`. Their owner is the reserved "FOREIGN" bucket.
    if isinstance(recv, VarRef) and getattr(recv, "name", None) == "FOREIGN":
        return "FOREIGN"
    nid = getattr(recv, "nid", None)
    t = expr_types.get(nid) if (expr_types and nid is not None) else None
    if t is None:
        return None
    name = head_name(t)
    if not name:
        return None
    # A TypeRef keeps the module qualifier in a SEPARATE field, so `.name` alone
    # is the bare name — and a bare name is exactly what lets a local class
    # shadow a dependency's same-named one (Data's own `TextColumn` vs the
    # `mda::TextColumn` its field is actually declared as). Re-join them.
    # An ARRAY receiver's TypeRef carries the ELEMENT name with an array flag
    # beside it, so reading `.name` alone attributes `a->dim(0)` on a
    # `float64[,]` to `float64` — the element — and reports a missing method for
    # one that exists on the array. That mis-attribution IS gh #251/#252. The
    # array method surface is a flat name-keyed dict in expr_typing rather than
    # a declaration, so it cannot be resolved here yet; report it as its own
    # class of unknown instead of blaming the element type.
    if is_array_receiver(t):
        return ARRAY_RECEIVER
    ns = head_namespace(t)
    return f"{ns}::{name}" if ns else name


def receiver_type_key(call, expr_types):
    """The receiver's declared type as the callee index keys it: the bare name, or
    `(name, module)` when the receiver's type is module-qualified — so a
    dependency's class is never answered by a same-named local one (Bug #301).
    None and `ARRAY_RECEIVER` as `receiver_type_name` returns them; `FOREIGN` for
    an FFI call. Phase 8 of 11, step 6b: the key replaces the joined spelling."""
    spelled = receiver_type_name(call, expr_types)
    if spelled is None or spelled is ARRAY_RECEIVER or spelled == "FOREIGN":
        return spelled
    recv = getattr(call, "obj", None)
    t = expr_types.get(getattr(recv, "nid", None)) if expr_types else None
    namespace = head_namespace(t)
    name = head_name(t)
    return (name, namespace) if namespace else name


def owner_spelling(owner) -> str:
    """How a message spells a callee-index owner: the bare name, or
    `module::name` for a `(name, module)` key."""
    if isinstance(owner, tuple):
        name, module = owner
        return f"{module}::{name}" if module else name
    return str(owner)


def call_arg_types(call, expr_types) -> list:
    """The call's argument resolved types, in order, for overload discrimination
    (`expr_types` is the resolved table, `program.expr_resolved_types`).

    A slot this pass cannot type reads as `None`, which the strict matcher
    treats as a WILDCARD — it cannot disqualify a candidate. That is deliberate:
    an unknown argument must never be the thing that rejects an overload, or the
    resolver would turn its own blind spots into other people's errors.
    """
    out = []
    for a in getattr(call, "args", None) or []:
        nid = getattr(a, "nid", None)
        out.append(expr_types.get(nid) if (expr_types and nid is not None) else None)
    return out


def _type_key(t):
    """A resolved type as the hierarchy keys it: `(name, module)` when it was
    written with a module qualifier, else its bare name (Phase 8 of 11, step 6b)."""
    namespace = head_namespace(t)
    name = head_name(t)
    return (name, namespace) if namespace else name


def lens_distance(hier, got, want) -> "int | None":
    """How many EXTENDS / IMPLEMENTS edges lead from class or interface `got` to
    `want` — 0 for the type itself — or None when `want` is not one of its lenses.
    Breadth-first, so the nearest path counts and a diamond's top is reached once.
    What overload resolution ranks a lens argument by (gh #510); the edges are the
    ones `target_is_ancestor` reads, walked on the hierarchy's (name, module) keys."""
    from collections import deque

    if hier is None or not head_name(got) or not head_name(want):
        return None

    def keys(t) -> set:
        out = set()
        for spelling in _ancestor_spellings(hier, _type_key(t)):
            try:
                out.add(hier.key(spelling))
            except CompilerInvariantError:
                continue  # a joined `ns::Name` spelling is no identity
        return out

    goals, starts = keys(want), keys(got)
    seen = set(starts)
    queue = deque((k, 0) for k in starts)
    while queue:
        k, depth = queue.popleft()
        if k in goals:
            return depth
        parent = hier.parent_class(k)
        for nxt in (
            ([parent] if parent is not None else [])
            + list(hier.direct_implements(k) or ())
            + list(hier.parent_interfaces(k) or ())
        ):
            nk = hier.key(nxt)
            if nk not in seen:
                seen.add(nk)
                queue.append((nk, depth + 1))
    return None


def _ancestor_spellings(hier, name) -> list:
    """`name` under every spelling the symbol tables might hold it.

    A dependency's class is registered under BOTH its bare name and its
    module-qualified one (`LinkedListIterator` and `ENVZN::LinkedListIterator`
    are both keys), and an IMPLEMENTS entry may be written either way. Asking
    under one spelling only makes cross-module ancestry look absent when it is
    merely spelled differently (Brian, 2026-09-01)."""
    # MEMOISED on the hierarchy. The scan below walks every class in the symbol
    # tables (hundreds), and this is asked once per ancestry query — which is
    # once per checked slot, per argument, per call site. Recomputing it made a
    # linear scan quadratic across a module.
    cache = getattr(hier, "_spelling_memo", None)
    if cache is None:
        cache = {}
        try:
            hier._spelling_memo = cache
        except Exception:
            pass
    if isinstance(name, tuple):
        return [name]  # a key names one declaration already
    hit = cache.get(name)
    if hit is not None:
        return hit
    # The name itself (its local-first declaration), then the same bare name in
    # every module that declares it, as a `(name, module)` key — a dependency's
    # class a local one shadows (Phase 8 of 11, step 6b; this scanned the joined
    # `module::Name` table keys before).
    out: list = [name]
    _t = getattr(hier, "_t", None)
    by_module = (getattr(_t, "declarations_by_module", None) or {}) if _t is not None else {}
    for kind_table in ("classes", "interfaces"):
        for module, declared_name in by_module.get(kind_table) or {}:
            key = (declared_name, module)
            if declared_name == name and key not in out:
                out.append(key)
    cache[name] = out
    return out


def target_is_ancestor(hier, got_name: str, want_name: str) -> bool:
    """Is `want_name` a supertype of `got_name` — a parent through EXTENDS, or
    an interface through IMPLEMENTS?

    Composed from predicates `TypeHierarchy` already owns; nothing new is
    derived here. `class_implements_interface` deliberately stops at the bare
    IMPLEMENTS entry and does NOT chase interface-EXTENDS (its own docstring
    says so), which is why the interface chain needs `interface_is_or_extends`
    on top: `ArrayIterator IMPLEMENTS BidirectionalIterator`, and
    `ReferenceIterator` is reached only by following BidirectionalIterator's own
    EXTENDS.

    Ancestry is a fact about the CLASS, not about the type arguments it carries:
    `LinkedListIterator[T] IMPLEMENTS ReferenceIterator OF T` says
    LinkedListIterator implements ReferenceIterator, and the `OF T` is not part
    of that question. `direct_implements` already bare-normalizes its entries;
    the spellings loop covers the other half, where the class or the interface
    is reached under a module-qualified name.
    """
    gots = _ancestor_spellings(hier, got_name)
    wants = _ancestor_spellings(hier, want_name)
    for g in gots:
        for w in wants:
            if hier.class_is_or_extends(g, w):
                return True
            if hier.class_implements_interface(g, w):
                return True
    for g in gots:
        names = [g] + list(hier.class_ancestors(g) or ())
        for cn in names:
            for iface in hier.direct_implements(cn) or ():
                for w in wants:
                    if hier.interface_is_or_extends(iface, w):
                        return True
    # `got` may itself be an interface (a method declaring an interface return).
    for g in gots:
        for w in wants:
            if hier.interface_is_or_extends(g, w):
                return True
    # DECLINE when nothing in the tables speaks about the source type at all.
    # "Cannot say" is not "not an ancestor", and judging on uncertainty is what
    # every other arm here refuses to do.
    _t = getattr(hier, "_t", None)
    if _t is not None:
        known = any(
            (hasattr(_t, "lookup_class") and _t.lookup_class(g) is not None)
            or (hasattr(_t, "lookup_interface") and _t.lookup_interface(g) is not None)
            for g in gots
        )
        if not known:
            return True
    return False


def report_refused_conversion(got, want, file: str, line: int, col: int, at=None) -> None:
    """Report a REFUSED implicit conversion from `got` to `want` — the one fire
    site behind the declaration, assignment, argument, return, multi-return,
    pipe-slot and FFI arms.

    E10096 is the generic answer ("may lose or reinterpret the value"), and for
    every numeric pair it is the right one. An OCTET is not a numeric pair: the
    developer who wrote `int32 n = b` did not narrow anything, they read a bit
    pattern as a number without saying so, and a message about widths sends
    them to the wrong remedy. So an octet on either side gets the sentence I.D.i
    actually means (Brian, 2026-09-08 — the five octet refusals):

        binary -> boolean        2149  an octet has no truth value
        binary -> anything else  2139  an octet is not a number
        anything -> binary       2145  a number is not an octet

    ONE door, so the routing cannot drift between the seven arms — and LITERAL
    codes in four branches rather than one computed code, because
    `run_diagnostic_protocol.sh` CHECK E refuses a `report_*` whose code is a
    variable (it can no longer tell whether the code is in the catalog).
    """
    from compiler.common import ces

    if ces._ces is None:
        return
    got_name = primitives.canonical(head_name(got) or "") or ""
    want_name = primitives.canonical(head_name(want) or "") or ""
    got_prim = primitives.get(got_name)
    want_prim = primitives.get(want_name)
    got_octet = got_prim is not None and got_prim.kind == "binary"
    want_octet = want_prim is not None and want_prim.kind == "binary"
    if got_octet and not want_octet:
        if want_name == "boolean":
            ces._ces.report_fatal(2149, file, line, col, at=at)
        else:
            ces._ces.report_fatal(2139, file, line, col, at=at)
    elif want_octet and not got_octet:
        if _is_integer_literal(at):
            # A LITERAL that reached this door failed the by-value fit, so the
            # complaint is its magnitude, not its kind: `binary b = 300`.
            ces._ces.report_fatal(2147, file, line, col, at=at)
        else:
            ces._ces.report_fatal(2145, file, line, col, at=at)
    elif _is_enum_type(got):
        # An enum is a name, not a number: its integer is read with `.value`
        # (I.K.viii(a)), never by an implicit conversion.
        ces._ces.report_fatal(
            10096,
            file,
            line,
            col,
            at=at,
            detail=f"`{head_name(got)}` is an enum, not a number — read its integer with `.value`",
        )
    else:
        ces._ces.report_fatal(10096, file, line, col, at=at)


def _is_enum_type(t) -> bool:
    from compiler.common.resolved_type import TypeKind

    return getattr(t, "kind", None) is TypeKind.ENUM


def _is_integer_literal(node) -> bool:
    """An integer literal in either spelling, optionally under a unary sign."""
    if isinstance(node, UnaryExpr) and node.op in ("-", "+"):
        node = node.expr
    return isinstance(node, INTEGER_LITERALS)


def _instance_head(t) -> "str | None":
    """The template an instance-named type came from, or None for any other."""
    name = head_name(t) or ""
    return template_names.origin(name)[1] if template_names.is_instance_name(name) else None


def _one_spelling(got, want) -> bool:
    """Are `got` and `want` two spellings of one template use — one side an
    instance RETARGET named, the other the generic spelling run 1 compared by
    head (M2/M6, #76 §6.3.1)? `ReferenceIterator OF K`, typed through an
    interface, meets a retargeted `ENVZN:ReferenceIterator[ENVZN:BinaryWord]`;
    run 1 compared `ReferenceIterator` with `ReferenceIterator` and admitted it.
    Two INSTANCES are never one spelling: they are compared exactly."""
    if _native_array_spelling(got, want) or _native_array_spelling(want, got):
        return True
    g, w = _instance_head(got), _instance_head(want)
    if (g is None) == (w is None):
        return False
    return (g or head_name(got)) == (w or head_name(want))


def _native_array_spelling(arr, other) -> bool:
    """Behind the switch gate `T[]` IS `NativeArray[T]` (native-array-primitive-
    design §19.2): an array and the backing class over the same element — the
    template's spelling or its instance's — are one type, two spellings."""
    if not (is_dynamic_array(arr) or is_sso_array(arr)):
        return False
    oname = head_name(other) or ""
    if _instance_head(other) == "NativeArray":
        inner = oname.split("[", 1)[1].rsplit("]", 1)[0] if "[" in oname else ""
    elif oname == "NativeArray":
        params = getattr(other, "params", None) or ()
        inner = (head_name(params[0]) or "") if params else ""
    else:
        return False
    return (inner or "").rsplit(":", 1)[-1] == (head_name(arr) or "").rsplit(":", 1)[-1]


class SlotVerdict(Enum):
    """The admission rule's three answers (Phase 9 of 11, step 4): the value lands
    in the slot, it does not, or the rule declines to judge (an unresolved type, an
    unbound type parameter, a `void` that means "not declared", no hierarchy)."""

    ADMITTED = "admitted"
    REFUSED = "refused"
    UNDECIDABLE = "undecidable"


def _verdict(admitted: bool) -> SlotVerdict:
    return SlotVerdict.ADMITTED if admitted else SlotVerdict.REFUSED


def slot_fits(got, want, hier=None, type_params=(), expr=None) -> bool:
    """May a value of resolved type `got` land in a slot of resolved type `want`?

    THE admission rule for a returned or passed value meeting its receiver,
    shared by the destructure, pipe success-slot, lambda-result and CREATE
    argument checks so the four can never drift apart.

    The order is fixed (Brian, 2026-09-01):

      1. EXACT type match — always admitted, and the default expectation.
      2. Undecidable — an unresolved type, an unbound type parameter (#76), or a
         `void` that means "not declared" (a no-RETURNS method whose real return
         is inferred, e.g. `AUTO METHOD clone()`). Never judged.
      3. Then the source's KIND decides which single question is asked, and the
         other is not asked at all:

         * a PRIMITIVE source skips the ancestor lookup and goes straight to
           WIDENING. `primitives.assignment_admits` is the authority — why an
           int32 lands in an int64 and why a char8 does NOT land in a char32.
           A primitive can never descend from a class, so asking the hierarchy
           about it is meaningless; if the target is not a primitive the answer
           is simply no.
         * an OBJECT source does the ANCESTOR lookup and skips widening. A class
           may land in a slot naming its parent (EXTENDS) or an interface it
           implements (IMPLEMENTS) — that is not a conversion but the same
           object seen through a declared supertype — and there is no such thing
           as widening one class into another.

    Two carve-outs belong to the primitive path only, because both are width
    questions: a LITERAL adopts the slot it lands in, and a C-ABI type is
    widthless by I.D.x so no width comparison against it is answerable.

    FUTURE (lens lowering, docs/c-backend-sketch/LENS_LOWERING_DESIGN.md): once
    EXTENDS/IMPLEMENTS lower to lenses rather than inheritance, the object path
    must check the LENS on the RHS type instead of walking the ancestor chain.

    Both sides are RESOLVED types (Phase 8 of 11, steps 11–16), read through
    `common/type_reading`; the rule reads the facts it read from the TypeRefs.
    """
    return slot_verdict(got, want, hier, type_params, expr) is not SlotVerdict.REFUSED


def slot_admits(got, want, hier=None, type_params=(), expr=None) -> bool:
    """The PROOF's question (design D6): admitted, never merely not refused. A rule
    declines to judge what it cannot and so lets it pass (`slot_fits`); a proof
    that accepted the same would accept what nothing judged."""
    return slot_verdict(got, want, hier, type_params, expr) is SlotVerdict.ADMITTED


def slot_verdict(got, want, hier=None, type_params=(), expr=None) -> SlotVerdict:
    """`slot_fits`'s rule, answered three ways; see `slot_fits` for the order."""
    from compiler.common import primitives

    gname = head_name(got)
    wname = head_name(want)
    # 1 + 2 — exact, and the undecidables.
    if not gname or not wname or gname == "?" or wname == "?":
        return SlotVerdict.UNDECIDABLE
    if gname == wname or _one_spelling(got, want):
        return SlotVerdict.ADMITTED
    if gname == "void":
        return SlotVerdict.UNDECIDABLE
    if gname in (type_params or ()) or wname in (type_params or ()):
        return SlotVerdict.UNDECIDABLE
    # 3 — the source's kind picks the one question that applies.
    if primitives.is_active(gname):
        if not primitives.is_active(wname):
            return SlotVerdict.REFUSED  # a primitive never becomes an object
        if expr is not None and (_is_literal(expr) or _literal_fits(expr, want)):
            return SlotVerdict.ADMITTED  # a literal adopts its slot
        _, gk, _ = primitives._admit_kind_width(gname)
        _, wk, _ = primitives._admit_kind_width(wname)
        if "c_abi" in (gk, wk):
            return SlotVerdict.ADMITTED  # widthless by I.D.x — no answerable comparison
        return _verdict(primitives.assignment_admits(gname, wname))
    if primitives.is_active(wname):
        return SlotVerdict.REFUSED  # an object never narrows into a primitive
    if hier is None:
        return SlotVerdict.UNDECIDABLE  # no hierarchy to ask — decline to judge
    g_head, w_head = _instance_head(got), _instance_head(want)
    if (g_head is None) != (w_head is None):
        # One side is an instance RETARGET named, the other the generic spelling a
        # dependency's declaration still carries — `asArrayReference()` returns
        # `OrderedArray OF DataValue`, bound to `ENVZN:Array[ENVZN:DataValue]`
        # (s09_json). Ancestry is a fact about the class (target_is_ancestor), so
        # ask it of the two heads — the question run 1 asked, as `_one_spelling`
        # does for the exact case.
        return _verdict(target_is_ancestor(hier, g_head or gname, w_head or wname))
    return _verdict(target_is_ancestor(hier, _type_key(got), _type_key(want)))


def slot_kind_fits(got, want, hier=None, type_params=()) -> bool:
    """The KIND half of `slot_fits`, for callers that ask the WIDTH question
    separately through `_conversion_is_implicit`.

    Same source-kind split as `slot_fits`, minus the widening step: two
    PRIMITIVES are admitted here unconditionally, because whether an int64 may
    enter an int32 is a width question and the width rule owns the carve-outs
    that make it answerable — a literal adopting its slot, a provably-bounded
    value (§28.3), and the widthless C-ABI types.

    What it does answer is what no width rule can: may this value land in that
    slot AT ALL. `String -> int32` is not a narrowing, so the width rule says
    yes; a mixed pair is a mismatch by construction, because a primitive cannot
    descend from a class and a class cannot widen into a primitive. Both sides
    are resolved types, as at `slot_fits`.
    """
    from compiler.common import primitives

    gname = head_name(got)
    wname = head_name(want)
    if not gname or not wname or gname == "?" or wname == "?":
        return True
    if gname == wname or gname == "void" or _one_spelling(got, want):
        return True
    if gname in (type_params or ()) or wname in (type_params or ()):
        return True
    if primitives.is_active(gname):
        # width is the other predicate's question; an object target is not.
        return primitives.is_active(wname)
    if primitives.is_active(wname):
        return False  # an object never narrows into a primitive
    if hier is None:
        return True  # no hierarchy to ask — decline to judge
    return target_is_ancestor(hier, _type_key(got), _type_key(want))


def populate_callee_index(program, dep_programs=None) -> None:
    """Build the callee index ONCE per compile and hang it on `program`.

    The index is a whole-program walk (own decls plus every dependency's), so a
    diagnostic arm that built its own per call site would be quadratic. The
    analyzer already has the shape for this: `populate_cloneable`,
    `populate_group_closure` and `populate_blittable_types` are the same
    pattern — a pass that produces a side-table, declared in the pipeline as
    `produces={"callee_index"}` so `pass_registry.validate_pipeline` refuses an
    ordering where a consumer runs first.

    Idempotent: a second call rebuilds, which keeps it safe to invoke from a
    test that hands in a hand-built program.
    """
    program.callee_index = build_callee_index(program, dep_programs)


def resolve_callee(index, owner_name, member_name, arg_types=None, arg_exprs=None):
    """The universal call-site resolution: `(CalleeSignature | None, Resolution)`.

    `owner_name` is the receiver's type name (or the CREATE target); pass
    `member_name="INIT"` for a constructor. `arg_types` are the call-site
    argument TypeRefs, used ONLY to pick among overloads — never to synthesise a
    signature. When resolution fails, the caller gets a REASON, and the signature
    is `None` rather than something reconstructed from those same arguments.

    Returns UNDECIDABLE — never NOT_FOUND — for an owner this index cannot speak
    about (an unbound type parameter inside a template body, a PRIMITIVE block, a
    `_cxx*` builtin). "I cannot see it" and "it does not exist" are different
    answers and only the second is ever a diagnosis.
    """
    if not owner_name or not member_name:
        return None, Resolution.UNDECIDABLE
    # A QUALIFIED receiver (`mda::TextColumn`) names its module explicitly and
    # must resolve THERE, never against a same-named local shadow. Try the
    # qualified key first and fall back to the bare one only for an unqualified
    # receiver, which is where the local-first rule belongs.
    # The owner is a bare name or a `(name, module)` key (`receiver_type_key`);
    # the joined `module::Name` spelling is retired (Phase 8 of 11, step 6b).
    if isinstance(owner_name, tuple) and owner_name[1] is None:
        owner_name = owner_name[0]
    if isinstance(owner_name, str) and "::" in owner_name:
        raise CompilerInvariantError(
            f"resolve_callee: joined owner {owner_name!r} — pass the (name, module) "
            f"key from receiver_type_key"
        )
    owner = owner_name if isinstance(owner_name, tuple) else str(owner_name)
    bucket = index.get(owner)
    if bucket is None:
        if isinstance(owner, tuple):
            # Qualified, but that module is not indexed here — decline rather
            # than silently resolving against the local shadow.
            return None, Resolution.UNDECIDABLE
        bare = _callee_bare_name(owner)
        if not bare:
            return None, Resolution.UNDECIDABLE
        owner = bare
        bucket = index.get(owner)
    if bucket is None:
        return None, Resolution.UNDECIDABLE  # owner not indexable — silent
    fields = bucket.get(_STRUCT_FIELDS_KEY)
    if fields is not None:
        # A STRUCT. It carries no functions, so there is exactly one legal
        # member-shaped thing to ask about — its initialisation — and the
        # answer comes from the field list, in declaration order.
        if member_name != "INIT":
            # Not "this method is missing" but "this receiver can never have
            # one". Definite, and definite for every name at once.
            return None, Resolution.NOT_FOUND
        return (
            CalleeSignature(
                owner=owner,
                name=member_name,
                params=fields,
                return_slots=(),
                variadic=False,
                origin="struct-aggregate",
                decl=None,
            ),
            Resolution.RESOLVED,
        )
    cands = bucket.get(member_name) or []
    # A class argument may reach a parameter typed as one of its lenses (gh #510);
    # the program's hierarchy measures how far.
    program = index.get(_PROGRAM_KEY)
    hier = getattr(getattr(program, "symbols", None), "hierarchy", None)
    decl, why = resolve_overload_strict(
        cands,
        arg_types,
        arg_exprs,
        bucket.get(_TYPE_PARAMS_KEY),
        resolve=_parameter_resolver(index, bucket, cands),
        lens_distance=(
            (lambda got, want: lens_distance(hier, got, want)) if hier is not None else None
        ),
    )
    if decl is None:
        return None, why
    origin = "init" if member_name == "INIT" else "class"
    return _signature_of(decl, owner, member_name, origin), Resolution.RESOLVED


def _parameter_resolver(index, bucket, candidates):
    """The resolver for a candidate's declared parameter types: the operand
    resolver of the index's program, in the CALLEE'S scope — the owner's type
    parameters and each candidate's own."""
    from compiler.analyze.resolve_names import resolve_operand

    program = index.get(_PROGRAM_KEY)
    scope = set(bucket.get(_TYPE_PARAMS_KEY) or ())
    for candidate in candidates:
        for parameter in getattr(candidate, "type_params", None) or ():
            scope.add(parameter if isinstance(parameter, str) else getattr(parameter, "name", ""))
    scope.discard("")
    ordered = tuple(sorted(scope))
    return lambda type_ref: resolve_operand(program, type_ref, ordered)


def lambda_parameter(enclosing, name):
    """The `LAMBDA` parameter of `enclosing` named `name`, or None — a parameter
    of another type is not callable, and a name the method does not declare is
    not its parameter."""
    if enclosing is None or not name:
        return None
    for p in getattr(enclosing, "params", None) or []:
        if (
            getattr(p, "name", None) == name
            and getattr(getattr(p, "type", None), "name", None) == "LAMBDA"
        ):
            return p
    return None


def resolve_lambda_param(enclosing, name, owner_label=None):
    """LAST-RESORT resolution: is `name` a `LAMBDA` PARAMETER of `enclosing`?

    Invoking a lambda parameter — `IF pred(cell) THEN` inside
    `countWhere(LAMBDA pred)` — is syntactically an implicit-SELF method call,
    so it arrives at the resolver looking like `TextColumn->pred`. No method of
    that name exists and none ever will: the callee is a value in scope.

    Deliberately tried ONLY after every declaration-based path has failed
    (Brian, 2026-08-28). A method of the same name must always win — a lambda
    parameter is the narrowest, most local meaning of a name and so is the last
    interpretation reached for, not the first.

    Scope-keyed, not name-keyed: it asks whether THIS method declares that
    parameter. That is what makes a typo — `preds(cell)` where the parameter is
    `pred` — a genuine NOT_FOUND rather than silence, which a program-wide name
    set could never distinguish.

    Returns UNDECIDABLE when the parameter is a bare `LAMBDA` with no inferred
    signature. `expr_typing` exports `lambda_param_types` only when EVERY param
    type resolved ("when any param type is unknown, leave the param bare
    LAMBDA"), so a bare one genuinely carries nothing to check arity or types
    against — but its NAME still resolved, which is check (a) satisfied.
    """
    p = lambda_parameter(enclosing, name)
    if p is not None:
        pt = getattr(p, "type", None)
        ptypes = getattr(pt, "lambda_param_types", None) or []
        rtype = getattr(pt, "lambda_return_type", None)
        if not ptypes:
            # Name resolved (check (a) passes); shape unknown, so (b)-(e) must
            # not be judged. This is the honest half-answer, not a skip.
            return None, Resolution.UNDECIDABLE
        params = tuple(_LambdaSlot(t) for t in ptypes)
        return CalleeSignature(
            owner=owner_label,
            name=name,
            params=params,
            return_slots=(rtype,) if rtype is not None else (),
            variadic=False,
            origin="lambda",
            decl=p,
        ), Resolution.RESOLVED
    return None, Resolution.NOT_FOUND


class _LambdaSlot:
    """A positional lambda parameter presented with the `.type` shape the rest
    of the checker reads. An inferred lambda signature is a list of TYPES with
    no names attached, so this supplies the one attribute consumers need
    without pretending there is a `ParamDecl` behind it."""

    __slots__ = ("type", "name", "variadic")

    def __init__(self, t):
        self.type = t
        self.name = None
        self.variadic = False
