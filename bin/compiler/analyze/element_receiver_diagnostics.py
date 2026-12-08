# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/element_receiver_diagnostics.py — E2179: a member of an
# object-array element is reached only where the element is proven present.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.element_receiver_diagnostics
#
# A slot of a native object array — 1-D or N-D — may be EMPTY: an unwritten
# cell, or one written EMPTY. So `ws[i]->m()` and `ws[i].f` are refused unless
# an `IS VALID` test on the same element still covers the read: no write to the
# array, no rebinding of the index, and no call
# between the test and the read (path_validity_proofs._proven, the rule that
# proves a guarded field path). An element whose type has no EMPTY state — a
# primitive, a STRUCT, a VALUE CLASS, String and the other always-present
# types — needs no test, nor does an element of an `Array[T]`, whose store
# refuses EMPTY (I.L(f)). A generic body is judged where it is written, with its
# element a type parameter, never in an instance.
#
# The FOR-IN half — a loop variable over such an array is possibly EMPTY — is
# E2080's, in field_validity_diagnostics.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.common import ces

_NATIVE_ARRAYS = ("ARRAY", "FIXED_ARRAY", "SSO_ARRAY", "NDARRAY", "FIXED_NDARRAY")


def emptyable_element(resolved) -> bool:
    """Does:    tests whether an element type is a handle that can be EMPTY.
    When:    diagnose_element_receivers, on an indexed element; field_validity_diagnostics, for the
             element of a FOR-IN's array (E2080).
    Expects: resolved: the element's resolved type, possibly unproven.
    Returns: True for a proven CLASS or INTERFACE type that is not one of the always-present types;
             False otherwise.
    Mutates: nothing.
    Fails:   returns False for an unproven type.
    Errors:  never.
    """
    from compiler.analyze.ownership_proofs import _always_present
    from compiler.analyze.acceptance.proof import is_proven
    from compiler.common.resolved_type import TypeKind

    if not is_proven(resolved):
        return False
    return resolved.kind in (TypeKind.CLASS, TypeKind.INTERFACE) and not _always_present(resolved)


def native_array(resolved) -> bool:
    """Does:    tests whether a type is one of the native arrays: ARRAY, FIXED_ARRAY, SSO_ARRAY,
             NDARRAY or FIXED_NDARRAY.
    When:    diagnose_element_receivers, on an indexed receiver; field_validity_diagnostics.
    Expects: resolved: a resolved type, possibly unproven.
    Returns: True for a proven native array type; False otherwise, `Array[T]` included.
    Mutates: nothing.
    Fails:   returns False for an unproven type.
    Errors:  never.
    """
    from compiler.analyze.acceptance.proof import is_proven

    return is_proven(resolved) and resolved.kind.name in _NATIVE_ARRAYS


def _in_instance(entry) -> bool:
    """Does:    tests whether a node sits inside a template instance's class.
    When:    diagnose_element_receivers, so a generic body is judged once, where it is written.
    Expects: entry: a node-index entry.
    Returns: True when the innermost enclosing ClassDecl carries `instantiated_from` or
             `template_args`; False otherwise, or with no enclosing class.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    cls = next(
        (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
    )
    return cls is not None and bool(
        getattr(cls, "instantiated_from", None) or getattr(cls, "template_args", None)
    )


def diagnose_element_receivers(program, context) -> None:
    """Does:    refuses a member read (`ws[i]->m()`, `ws[i].f`) on a native-array element that may
             be EMPTY unless an IS VALID test on the same element still covers it.
    When:    the analyzer pipeline's `element_receivers` pass (pipeline_definition).
    Expects: program: the analyzed Program, with expr_resolved_types. context: the pass context; its
             node_index is read.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine or no node index, and skips reads inside a template
             instance and reads the IS VALID proof covers.
    Errors:  E2179 at the first unproven read; the error stops the pass, so the build fails.
    """
    if not ces._ces:
        return
    from compiler.analyze.acceptance.proof import proven_type
    from compiler.analyze.path_validity_proofs import ProgramFacts, _proven, path_of

    index = getattr(context, "node_index", None)
    if index is None:
        return
    src = getattr(program, "source_file", "") or ""
    facts = ProgramFacts(program)
    for kind in ("MethodCallExpr", "FieldAccess"):
        for entry in index.nodes_of_kind(kind):
            node = entry.node
            element = getattr(node, "obj", None)
            if element is None or type(element).__name__ != "IndexExpr":
                continue
            if not (
                native_array(proven_type(program, element.obj))
                and emptyable_element(proven_type(program, element))
            ):
                continue
            if _in_instance(entry):
                continue
            path = path_of(element)
            if path is not None and _proven(index, entry, path, facts):
                continue
            member = f"->{node.method}()" if kind == "MethodCallExpr" else f".{node.field}"
            ces._ces.report_error(
                2179,
                getattr(node, "source_file", "") or src,
                getattr(node, "line", 0) or 0,
                getattr(node, "col", 0) or 0,
                at=node,
                detail=f"the element may be EMPTY where `{member}` reaches it; test it "
                f"with IS VALID first",
            )
