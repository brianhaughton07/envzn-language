# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/support.py — Shared leaf vocabulary for build_ir: span/kind helpers + the small dispatch/contract constant tables. No intra-package deps beyond errors.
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
# resolver (Phase 8 of 11, step 1); the builders still read them through this module.
from compiler.common.type_resolution import _bare_type_name, _instance_parents  # noqa: F401
from compiler.common.supertype_edges import parent_refs


def _span(node) -> ir.Span:
    """Best-effort span, now a RANGE (#15 Phase 1).

    Two changes from the point version. It reads **`col`**, which it silently
    dropped before — so every IR span was born `col == 0` and the three
    `verify/driver.py` sites that pass `span.col` were pushing a zero through a
    fully plumbed channel. And it carries `end_line`/`end_col`, defaulting to
    the start so an unpopulated span is a ZERO-WIDTH RANGE rather than a
    different kind of thing.

    Most AST nodes still carry no coordinate at all (49 of 103 declare no
    `line`); Phase 2's `spanned()` factory is what fills them. Until then this
    stays best-effort by design — a missing coordinate yields 0, never an
    exception, because IR construction must not depend on which node types the
    parser has reached yet.
    """
    _line = getattr(node, "line", 0) or 0
    _col = getattr(node, "col", 0) or 0
    return ir.Span(
        file=getattr(node, "source_file", "") or "",
        start_line=_line,
        start_col=_col,
        # Phase 2 supplies the true extent from the token stream;
        # until then end == start, i.e. a point.
        end_line=getattr(node, "end_line", 0) or _line,
        end_col=getattr(node, "end_col", 0) or _col,
    )


def _container_kind(recv_t, universe: TypeUniverse):
    """Classify an IndexExpr receiver into a ContainerKind. Best-effort in 46b:
    array element blittability → VALUE_ARRAY vs OBJECT_ARRAY; a class declaring
    __op_index__ → OP_INDEX; String → STRING. The precise kind is confirmed when
    the emitter consumes it (step 49)."""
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
    """Best-effort MATCH subject discriminant from the subject's ResolvedType.
    The precise kind is confirmed when the emitter consumes it (step 49)."""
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
    """The bare names of a class/interface's EXTENDS targets — a class's one, an
    interface's one or more — read from the edge refs. An edge RETARGET pointed at
    a template instance keeps its whole instance name, which is its key."""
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
# DEAD-CANDIDATE 2026-11-06 — `_cxxrawthread` retired (RawThread holds an UNSAFE.HANDLE to a
# C thread box; native-array-primitive-design §12.3, as built). Remove after a clean full run.
# _CXX_RECEIVER_TYPES = frozenset({"_cxxmutex", "_cxxcondvar", "_cxxrawthread"})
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
        # gh #399 — the orderings, so a handle class's
        # `a < b` can lower to its declared method.
        "__op_lt__",
        "__op_gt__",
        "__op_lte__",
        "__op_gte__",
    }
)
