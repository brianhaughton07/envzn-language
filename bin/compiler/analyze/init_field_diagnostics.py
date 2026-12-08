# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/init_field_diagnostics.py — INIT field null-safety (E2079)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.init_field_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The INIT half of the null-safety analyzer. Fire E2079
#   when a class-typed instance field on `C` is never assigned in some
#   INIT body of `C`. The first method call on an unassigned field
#   crashes at runtime; catching the missing assignment at compile
#   time eliminates the silent null-deref class.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Tracked-field universe — class-typed instance fields whose declared
#   type names a known class in the local program or any dep module.
#   Skipped: primitives (auto-zero / auto-false), REFERENCE fields
#   (EMPTY is the valid observer state), storage-shorthand `T[]` /
#   `{T}` / `{K: V}` (default-empty), CONSTANT (class-level, not
#   instance), FOREIGN_TYPE (opaque payload), String (kernel auto-
#   inits `""` before INIT per §Class Field Initialization).
#
#   `is_optional` is not a skip: under the
#   "EMPTY allowed on class fields without ?" model, `T` and `T?`
#   carry the same set of states for class T — the dev must make the
#   intent explicit in INIT, even when "leave it EMPTY" is the
#   intention (`.field = EMPTY`). The explicit assignment feeds the
#   (E2080) flow-sensitive read-enforcement.
#
#   The check is not flow-sensitive: any `.f` assignment anywhere in
#   the INIT body counts (including inside an IF branch). A future
#   pass could tighten this to "assigned along every path"; for now
#   the "at least one assignment exists" rule catches the common
#   silent-crash case (Stack[T] / Queue[T] INIT-missing-CREATE
#   pattern). Diagnostics route through `ces._ces.report_fatal(2079)`
#   when CES is live; pass-unit tests see the ValueError. The detail
#   stderr line names class + field + type so the offending site is
#   obvious before the fatal exit.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Public entry
#       diagnose_init_field_assignment(program, dep_programs)
#
#   ─ Tracked-field selection
#       _fields_requiring_init(c, class_names)
#       _type_name(t)                       — display helper
# ─────────────────────────────────────────────────────────────────────────────
"""INIT field-initialization diagnostic (E2079).

Catches the silent null-deref bug where a class-typed instance field is
declared but never assigned in INIT. Class-typed fields default to a
null/EMPTY state at construction time; the first method call on an
unassigned field crashes at runtime.

Rule: every instance field `f` on class `C` must have at least one
assignment in every INIT body, when `f` is class-typed and not in any
of the exempt categories:

  - Primitive type — auto-zero / auto-false at construction.
  - Optional class type — null is the valid EMPTY state.
  - REFERENCE field — EMPTY is the valid initial observer state.
  - Storage shorthand (T[], {T}, {K: V}) — default-initializes empty.
  - CONSTANT — class-level constant, not an instance member.
  - FOREIGN_TYPE — opaque payload, init is FOREIGN-side concern.

The check is **not** flow-sensitive: we accept any assignment to `.f`
anywhere in the INIT body (including inside an IF branch, after a
guard, etc.). A future analyzer pass could tighten this to "assigned
along every path"; for now the "at least one assignment exists" rule
catches the common silent-crash case (Stack[T] / Queue[T] / etc.
INIT-missing-CREATE pattern).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common import primitives
from compiler.analyze.control_flow_scope import index_for, owned

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_init_field_assignment(
    program: "Program", dep_programs: "dict[str, object] | None" = None, index=None
) -> None:
    """Does:    rejects an INIT that never assigns a field which must be initialized: a
             class-typed (or interface-typed), non-REFERENCE, non-storage instance field.
    When:    the analyzer pipeline's init-field pass (pipeline_definition, given the
             dependencies' Programs from compile_module's wiring); also test_oop_family_reach.
    Expects: program: the analyzed Program. dep_programs: the dependencies' Programs by name,
             or None; their classes join the tracked handle and VALUE CLASS names. index: the
             node index, or None to build one.
    Returns: nothing.
    Mutates: the verdict ledger, through _vouch_initialized, for a class with no field to
             track, and for one whose every INIT assigns every tracked field. Prints a
             `[E2079]` context line naming class, field and type to stderr before reporting.
    Fails:   skips a class that tracks fields but declares no INIT at all (an auto-default
             constructor is synthesized), and does not vouch it.
    Errors:  E2079 for the first tracked field an INIT never assigns, anchored at the field's
             declaration; fatal, so the build fails. With no CES engine, a ValueError.

    Not flow-sensitive: any `.f` assignment anywhere in the INIT body counts, inside an IF
    branch included; a write inside a LAMBDA does not, because a lambda declared in an INIT
    does not run there. The writes are read off the shared node index, so
    every statement form is covered (VALUE MATCH, REPEAT, UNTIL, DO, the C-style FOR,
    SYNCHRONIZED); a form left out would report a field assigned in the INIT as never
    assigned. The tracked names include the dependency
    modules' classes; without them, fields like `String name` outside ENVZN were silently
    skipped. The tracked set is every nullable handle type: a non-VALUE class or an interface.
    """
    # Every nullable handle type: a non-VALUE class or an interface.
    from compiler.analyze.field_validity_diagnostics import handle_type_names

    class_names = handle_type_names(program, dep_programs)
    value_class_names = {
        c.name
        for p in [program, *(dep_programs or {}).values()]
        for c in getattr(p, "classes", []) or []
        if getattr(c, "is_value_class", False)
    }
    program_src = getattr(program, "source_file", "")
    # Every `.field = …` in an executable body, off the shared node index, so
    # every statement form is covered; a write inside a LAMBDA is left out,
    # because a lambda declared in an INIT does not run there.
    self_assigns = owned(index_for(program, index, program_src), "SelfAssignStmt", lambdas=False)
    # DEAD-CANDIDATE 2026-12-08 the AUTO-clone template exemption below let a
    # zero-argument INIT leave a type-parameter field EMPTY, but a plain T field reads
    # as always present, so nothing asks for IS VALID and `e.held->bump()` on such an
    # instance faults at a null address. Remove after a clean full run:
    # templates = {
    #     t.name: t
    #     for p in [program, *(dep_programs or {}).values()]
    #     for t in list(getattr(p, "classes", []) or [])
    #     + list(getattr(p, "published_templates", []) or [])
    #     if getattr(t, "type_params", None)
    # }
    for c in program.classes:
        target_fields = _fields_requiring_init(c, class_names, value_class_names)
        if not target_fields:
            _vouch_initialized(program, c)  # no class-typed field to assign
            continue
        all_inits = []
        if c.init is not None:
            all_inits.append(c.init)
        all_inits.extend(getattr(c, "extra_inits", []) or [])
        if not all_inits:
            # No INITs at all but has must-init fields — that's also a
            # violation, but most kernel paths land here legitimately
            # (auto-default ctor synthesized). Skip to avoid false
            # positives on class definitions that never instantiate.
            continue
        for init in all_inits:
            assigned = {e.node.field for e, owner, _c in self_assigns if owner is init}
            for f in target_fields:
                if f.name in assigned:
                    continue
                # Prefer the field's source file (most reliable in multi-
                # file modules); fall back to the class's, then program's.
                src = getattr(f, "source_file", "") or getattr(c, "source_file", "") or program_src
                # Anchor at the field decl (where the missing init is)
                # rather than the INIT (which may be in a different
                # file in multi-file modules).
                line = getattr(f, "line", 0) or getattr(init, "line", 0) or getattr(c, "line", 0)
                # Print class+field context BEFORE the CES report so the
                # dev sees which one fired (report_fatal sys.exits, so
                # the raise text below is never reached).
                import sys as _sys

                print(
                    f"\n[E2079] class '{c.name}' INIT does not assign field "
                    f"'{f.name}' (type '{_type_name(f.type)}')",
                    file=_sys.stderr,
                )
                if ces._ces:
                    ces._ces.report_fatal(2079, src, line, 0)
                raise ValueError(
                    f"line {line}: class '{c.name}' INIT does not assign "
                    f"field '{f.name}' (type '{_type_name(f.type)}'). "
                    f"Every class-typed field must be assigned in every "
                    f"INIT. See E2079."
                )
        _vouch_initialized(program, c)  # every INIT assigned every one


# DEAD-CANDIDATE 2026-12-08 the exemption let a zero-argument INIT of an AUTO-clone
# template leave a type-parameter field EMPTY; a plain T field reads as always present,
# so a later `e.held->bump()` faults at a null address. Remove after a clean full run:
# def _auto_clone_template_slot(cls, init, field, templates=None) -> bool:
#     """Does:    tells whether a field may stay EMPTY after one INIT because the class's
#              generated clone() fills it: a type-parameter field of a template with an
#              `AUTO METHOD clone()`, left by its zero-argument INIT.
#     When:    diagnose_init_field_assignment, for each tracked field an INIT does not assign.
#     Expects: cls: the ClassDecl, a template or an instantiation of one. init: one of its
#              INITs. field: the unassigned field. templates: the generic declarations by bare
#              name, which an instantiation's `template_id` is looked up in, or None.
#     Returns: True only when all hold: the class is a template, or an instantiation of one;
#              the field is declared, in the template, with one of its type parameters as its
#              type; the INIT takes no parameter; and the class declares
#              `AUTO METHOD clone()`. False otherwise.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#
#     That INIT is the one the generated clone() constructs through before it overwrites
#     every field with a clone of the source's, so the EMPTY it leaves is never observed
#     through a clone. Every other INIT, field and class keeps E2079.
#     """
#     generic = cls
#     tid = getattr(cls, "template_id", None)
#     if tid and not getattr(cls, "type_params", None):
#         bare = str(tid).rsplit(":", 1)[-1]
#         generic = (templates or {}).get(bare)
#         if generic is None:
#             return False
#     tparams = set(getattr(generic, "type_params", None) or [])
#     declared = next(
#         (g for g in getattr(generic, "fields", None) or [] if g.name == field.name), None
#     )
#     ftype = getattr(declared, "type", None)
#     if not tparams or getattr(ftype, "name", None) not in tparams:
#         return False
#     if getattr(ftype, "is_array", False) or getattr(init, "params", None):
#         return False
#     return any(
#         getattr(m, "is_auto", False) and getattr(m, "name", None) == "clone"
#         for m in getattr(cls, "methods", None) or []
#     )


def _vouch_initialized(program, cls) -> None:
    """Does:    vouches CLASS_FIELDS_INITIALIZED on a class: E2079 found every tracked field
             assigned in every INIT, or the class has none.
    When:    diagnose_init_field_assignment, on both positive branches.
    Expects: program: the Program, possibly carrying a verdict_ledger. cls: the ClassDecl.
    Returns: nothing.
    Mutates: the verdict ledger, recording the claim with source "init_field_assignment".
    Fails:   does nothing when there is no ledger, the class has no entry, or the entry does
             not owe the claim.
    Errors:  none of its own; an error from vouch propagates.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(cls)
        or not ledger.entry_of(cls).owes("CLASS_FIELDS_INITIALIZED")
    ):
        return
    from compiler.analyze.acceptance.obligations import CLASS_FIELDS_INITIALIZED
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, cls, CLASS_FIELDS_INITIALIZED, "init_field_assignment")


def _fields_requiring_init(
    c, class_names: set[str], value_class_names: "frozenset[str] | set[str]" = frozenset()
) -> list:
    """Does:    picks the fields of a class that every INIT must assign.
    When:    diagnose_init_field_assignment, once per class.
    Expects: c: a ClassDecl. class_names: the nullable handle type names (non-VALUE classes and
             interfaces). value_class_names: the VALUE CLASS names.
    Returns: the fields whose type names a member of class_names, in declaration order;
             CONSTANT, REFERENCE, FOREIGN_TYPE, untyped and array fields are left out, as are
             the always-present containers (I.D.vii.b, auto-initialized before INIT runs,
             I.E.e.i) and VALUE CLASS fields (they auto-default-construct). Empty when none
             qualify.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    There is no `is_optional` skip: under
    the "EMPTY allowed on class fields without ?" model, `T` and `T?` carry the same states
    for class T, so the developer writes `.field = EMPTY` rather than relying on the
    implicit default. That puts the intent in the source and feeds the per-INIT initial
    state that the flow-sensitive read-enforcement pass (E2080) consumes. The
    always-present test reads the shared set: it was a bare `t.name == "String"`, and the
    missing ByteBuffer half made I.E(e.i)'s own example uncompilable.
    """
    out = []
    for f in getattr(c, "fields", []) or []:
        if getattr(f, "is_constant", False):
            continue
        if getattr(f, "is_reference", False):
            continue
        if getattr(f, "foreign_cpp_type", None) is not None:
            continue
        t = f.type
        if t is None:
            continue
        if getattr(t, "is_array", False):
            continue
        # The ALWAYS-PRESENT containers (I.D.vii.b) are auto-initialized to
        # their default before INIT runs (I.E.e.i), so requiring an INIT
        # assignment would contradict the auto-init guarantee. Read the shared
        # set: this was a bare `t.name == "String"`, and the missing ByteBuffer
        # half made I.E(e.i)'s own example uncompilable.
        if t.name in primitives.always_present_type_names():
            continue
        # Class-typed test: the type's name is in the class catalog
        # (local + dep modules, via dep_programs).
        if t.name not in class_names:
            continue
        # A VALUE CLASS field auto-default-constructs (it is value-semantics, never
        # EMPTY — like a STRUCT/primitive field), so it is exempt exactly as those
        # are. Driven by the parser's `is_value_class` tag (class_kind=VALUE_CLASS).
        if t.name in value_class_names:
            continue
        out.append(f)
    return out


def _type_name(t) -> str:
    """Does:    reads a TypeRef's name for display.
    When:    diagnose_init_field_assignment, in the E2079 context line and message.
    Expects: t: a TypeRef, or None.
    Returns: its name; "?" for None or a TypeRef with no name attribute.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None:
        return "?"
    return getattr(t, "name", "?")
