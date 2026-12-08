# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/support.py — shared leaf vocabulary for build_ir: span/kind
# helpers + the small dispatch/contract constant tables. Imports nothing from build_ir.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations


from compiler.common.resolved_type import (
    TypeKind,
    RefShape,
)
from compiler.common.type_universe import (
    TypeUniverse,
)
from .. import nodes as ir

# `_bare_type_name` and `_instance_parents` moved to common/type_resolution.py with the
# resolver; the builders still read them through this module.
from compiler.common.type_resolution import _bare_type_name, _instance_parents  # noqa: F401
from compiler.common.supertype_edges import parent_refs


def _span(node) -> ir.Span:
    """Does:    builds the IR span of an AST node: its file, start line and column, and end
             line and column.
    When:    wherever build_ir stamps a node with its source position: the builder,
             lower_expr, lower_stmt, debug_dump (about 190 call sites).
    Expects: node: an AST node, or anything; every coordinate is read with getattr.
    Returns: an ir.Span. A missing file is ""; a missing line or column is 0; a missing
             end is the start, so an unpopulated span is a zero-width range.
    Mutates: nothing.
    Fails:   never; a node with no coordinates yields a span of zeros.
    Errors:  never.

    Best-effort span, as a RANGE.

    It reads **`col`** — without it every IR span would be born `col == 0`, and
    the `verify/driver.py` sites that pass `span.col` would push a zero through a
    fully plumbed channel. And it carries `end_line`/`end_col`, defaulting to the
    start so an unpopulated span is a ZERO-WIDTH RANGE rather than a different
    kind of thing.

    Most AST nodes still carry no coordinate at all (49 of 103 declare no
    `line`), and filling them is not built yet, so this stays best-effort by
    design — a missing coordinate yields 0, never an exception, because IR
    construction must not depend on which node types the parser has reached yet.
    """
    _line = getattr(node, "line", 0) or 0
    _col = getattr(node, "col", 0) or 0
    return ir.Span(
        file=getattr(node, "source_file", "") or "",
        start_line=_line,
        start_col=_col,
        # The true extent from the token stream is not supplied yet, so
        # end == start, i.e. a point.
        end_line=getattr(node, "end_line", 0) or _line,
        end_col=getattr(node, "end_col", 0) or _col,
    )


def _container_kind(recv_t, universe: TypeUniverse):
    """Does:    classifies a subscript's receiver into a ContainerKind.
    When:    lower_expr's _lower_IndexExpr, building an IrIndex.
    Expects: recv_t: the receiver's ResolvedType, or None. universe: the TypeUniverse, for
             blittability and the class table.
    Returns: for an array (ARRAY, FIXED_ARRAY, SSO_ARRAY): VALUE_ARRAY when the element is
             a blittable declared type or a primitive, else OBJECT_ARRAY. Otherwise STRING
             for String, OP_INDEX for a class declaring __op_index__, else VALUE_ARRAY.
    Mutates: nothing.
    Fails:   answers VALUE_ARRAY for a None type and for any receiver it does not
             recognize.
    Errors:  never.

    Best-effort; the precise kind is confirmed when the emitter consumes it.
    """
    if recv_t is None:
        return ir.ContainerKind.VALUE_ARRAY
    head = recv_t.head
    k = recv_t.kind
    if k in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY):
        elem = recv_t.inner.head
        if elem.decl is not None and universe.is_blittable(universe.type_id(elem.decl.name)):
            return ir.ContainerKind.VALUE_ARRAY
        if elem.kind is TypeKind.PRIMITIVE:
            return ir.ContainerKind.VALUE_ARRAY
        return ir.ContainerKind.OBJECT_ARRAY
    if head is not None and head.decl is not None:
        if head.decl.name == "String":
            return ir.ContainerKind.STRING
        ci = universe.class_of(head.decl.name)
        if ci is not None and ci.has_op_index:
            return ir.ContainerKind.OP_INDEX
    return ir.ContainerKind.VALUE_ARRAY


def _match_subject_kind(subject_t):
    """Does:    chooses a MATCH subject's discriminant from the subject's ResolvedType.
    When:    lower_stmt's _lower_MatchStmt, building an IrMatch.
    Expects: subject_t: the subject's ResolvedType, or None.
    Returns: OPTIONAL_CLASS for an OPTIONAL of a class, value class or interface;
             OPTIONAL_VALUE for any other OPTIONAL; STATUS for a STATUS; WEAK for a WEAK
             REFERENCE; GROUP otherwise.
    Mutates: nothing.
    Fails:   answers GROUP for a None type.
    Errors:  never.

    Best-effort; the precise kind is confirmed when the emitter consumes it.
    """
    if subject_t is None:
        return ir.MatchSubject.GROUP
    k = subject_t.kind
    if k is TypeKind.OPTIONAL:
        inner = subject_t.inner.head
        if inner.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.INTERFACE):
            return ir.MatchSubject.OPTIONAL_CLASS
        return ir.MatchSubject.OPTIONAL_VALUE
    if k is TypeKind.STATUS:
        return ir.MatchSubject.STATUS
    if k is TypeKind.REFERENCE and subject_t.ref_shape is RefShape.WEAK:
        return ir.MatchSubject.WEAK
    return ir.MatchSubject.GROUP


def _extends_parents(decl):
    """Does:    names the EXTENDS targets of a class or interface: a class's one, an
             interface's one or more.
    When:    indexers, each `collect` walk up the EXTENDS chain.
    Expects: decl: a class or interface declaration.
    Returns: the targets' bare names, read from the edge refs (parent_refs), in declaration order;
             an empty list when it extends nothing. An edge RETARGET pointed at a template
             instance keeps its whole instance name, which is its key.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; whatever parent_refs raises propagates.
    """
    return [parent.name for parent in parent_refs(decl)]


_ASSIGN_KIND = {
    "=": ir.AssignKind.VALUE,
    ":=": ir.AssignKind.DEEP,
    "=@": ir.AssignKind.REFBIND,
}


# ── small mapping helpers shared by the expression builders ──────────────────
_STATUS_KIND = {
    "SUCCESS": ir.StatusKind.SUCCESS,
    "FAILURE": ir.StatusKind.FAILURE,
    "PARTIAL_SUCCESS": ir.StatusKind.PARTIAL_SUCCESS,
}


_PIPE_SLOT_KIND = {
    "slot": ir.PipeSlotKind.SLOT,
    "status": ir.PipeSlotKind.STATUS_MSG,
    "errcode": ir.PipeSlotKind.ERRCODE,
}


# `_cxx*` reserved-type receivers whose methods are hand-written kernel-struct
# members (EV_concurrency.hpp) — no Envzn MethodDecl to resolve against.
# POSSIBLE DEAD-CANDIDATE — _CXX_RECEIVER_TYPES, _CXX_VOID_METHODS and _CXX_BOOL_METHODS have no
# reader: their one reader, type_inference._cxx_method_return_type, is retired.
_CXX_RECEIVER_TYPES = frozenset({"_cxxmutex", "_cxxcondvar"})


_CXX_VOID_METHODS = frozenset(
    {
        "lock",
        "unlock",
        "spawn",
        "join",
        "detach",
        "notifyOne",
        "notifyAll",
        "wait",
        "store",
    }
)


_CXX_BOOL_METHODS = frozenset({"tryLock", "isJoinable", "compareExchange", "waitFor"})


# The Comparable/Equatable contract predicates (interfaces.ev) — all RETURNS
# boolean. Provided by the concrete T at instantiation; not declared on the
# interface (only `isLessThan` is), so they resolve only via this convention.
_COMPARISON_CONTRACT_METHODS = frozenset(
    {
        "isEqualTo",
        "equals",
        "isLessThan",
        "isGreaterThan",
        "isLessThanOrEqual",
        "isGreaterThanOrEqual",
    }
)


_OP_METHOD_NAMES = frozenset(
    {
        "__op_plus__",
        "__op_minus__",
        "__op_times__",
        "__op_divide__",
        # The orderings, so a handle class's
        # `a < b` can lower to its declared method.
        "__op_lt__",
        "__op_gt__",
        "__op_lte__",
        "__op_gte__",
    }
)
