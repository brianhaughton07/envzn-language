# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/guarantor_key.py — the one key for `program.handle_guarantors`
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""`guarantor_key` — the one key for `program.handle_guarantors`. Read by the analyzer
and by build_ir's facts, so it lives in common/."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    pass


def guarantor_key(cls_name: str, decl) -> tuple:
    """Does:    builds THE key for `program.handle_guarantors`: class, member name and each
             parameter's type spelling plus mode marker.
    When:    analyze/lifetime_analysis.analyze_program, writing the table;
             analyze/reference_field_diagnostics._validate_reference_returns and
             evir/build_ir/facts_build._guarantors, reading it. One definition, three callers.
    Expects: cls_name: the owning class's name. decl: a MethodDecl or InitDecl node.
    Returns: `(cls_name, name, param_spellings)`; the name is "INIT" for a declaration with
             no name, and param_spellings is a tuple, empty for no parameters.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    STRUCTURAL, not `id()`, and not `(class, name)` either.

    `(class, name)` was the original and it COLLIDES: Envzn overloads by argument
    type, so one name can be several methods — 131 of 1,103 kernel entries could not
    be routed to a full `MethodId` because of it, and multiple INITs merged onto one
    key with "last writer wins". That is a silent miscompile waiting: one
    constructor's lifetime facts bound to another's.

    `id(decl)` would be exact and was tried. It is REJECTED: `test_nid_grep_zero`
    bans `id()`-keyed tables, and the ban is right — `ast_nodes.py` (the step-11
    caveat above `_nid_counter`) records that
    the emit-time rewrite/deepcopy sites produce copies, and a copy has a new `id()`,
    so the table would miss silently on exactly the path that is hardest to notice.
    Declarations carry no `nid` (that is an expression-node field), so neither
    escape hatch applies.

    What is left is a signature the AST can state directly and any walk of the same
    Program recomputes identically, copies included. Parameter TYPE SPELLING is
    enough to separate overloads because that is what Envzn overloads ON, and the
    marker is folded in so `f(T)` and `f(REFERENCE T)` stay distinct.
    """

    def _ty(pm) -> str:
        """Does:    spells one parameter for the key: its type, then its mode marker.
        When:    guarantor_key, once per parameter of `decl`.
        Expects: pm: a Param node.
        Returns: the type name, `ns::`-qualified when it has a namespace, then `[a,b]` for
                 generic arguments, `[]` for an array, `{d1,d2}` for fixed dimensions, then
                 "M" (owns), "R" (MUTABLE REFERENCE), "r" (REFERENCE) or nothing; "?"
                 stands in for a missing type or name.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        type_reference = getattr(pm, "type", None)
        # An untyped parameter still needs a stable spelling, so it gets a placeholder.
        if type_reference is None:
            return "?"
        spelling = getattr(type_reference, "name", "") or "?"
        type_namespace = getattr(type_reference, "namespace", None)
        # A qualified type must not collide with a same-named type from another namespace.
        if type_namespace:
            spelling = f"{type_namespace}::{spelling}"
        type_arguments = getattr(type_reference, "params", None) or ()
        # Generic arguments separate `List[int]` from `List[String]` overloads.
        if type_arguments:
            spelling += (
                "["
                + ",".join(
                    getattr(type_argument, "name", "?") or "?" for type_argument in type_arguments
                )
                + "]"
            )
        # An array of T is a different overload from a T.
        if getattr(type_reference, "is_array", False):
            spelling += "[]"
        fixed_dimensions = getattr(type_reference, "fixed_dims", None)
        # Fixed-size arrays of different shapes are different parameter types.
        if fixed_dimensions:
            spelling += "{" + ",".join(str(dimension) for dimension in fixed_dimensions) + "}"
        mode_marker = (
            "M"
            if getattr(pm, "owns", False)
            else "R"
            if getattr(pm, "is_mutable_reference", False)
            else "r"
            if getattr(pm, "is_reference", False)
            else ""
        )
        return spelling + mode_marker

    method_name = getattr(decl, "name", None) or "INIT"
    return (
        cls_name,
        method_name,
        tuple(_ty(parameter) for parameter in (getattr(decl, "params", None) or ())),
    )
