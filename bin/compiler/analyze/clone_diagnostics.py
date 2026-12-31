# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/clone_diagnostics.py — Cloneable cascade + AUTO clone validation
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.clone_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Validate the Cloneable cascade. Two related checks:
#   (1) every class declaring `AUTO METHOD clone()` must be transitively
#   Cloneable, expose a zero-arg INIT, hold no REFERENCE fields, and have
#   every field be a Cloneable type; (2) every `<receiver>->clone()`
#   call site whose static receiver type can be resolved must target a
#   Cloneable class. Both fire as raw `ValueError` (no E-codes assigned).
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   `_validate_auto_clones(program, dep_programs)` performs the AUTO-clone
#   precondition pass. It reads the Cloneable closure populated by the
#   symbol-table phase (`program.symbols.cloneable_classes`) and the
#   direct-IMPLEMENTS set returned by `_collect_cloneable_classes`. For
#   each AUTO clone host, it enforces: class must be transitively in the
#   closure; method must have no `RETURNS` clause (the emitter infers
#   the covariant return type); a zero-arg INIT must exist on some
#   overload; no REFERENCE field may be present; every owning field's
#   type must be Cloneable per `_is_cloneable_field_type`.
#
#   `_validate_clone_call_sites(program, cloneable_classes)` walks every
#   method body and inspects `->clone()` calls; when the receiver is a
#   typed VarRef or a `.field` SelfRef-chain whose static type resolves
#   to a known class, the receiver's class is checked against the
#   Cloneable set. Built-in `String->clone()` is exempt. Receivers whose
#   type can't be statically resolved are skipped (MVP scope).
#
#   `_validate_clone_call_sites` raises E6058 (a copy of a class that is
#   not Cloneable; situations "duplicate" and "field-return") and E3055 (a
#   DUPLICATE of an `opaque`, which is move-only, I.D.v (c)).
#
#   `_CLONEABLE_BUILTINS` is the implicit floor — every active primitive
#   plus STATUS — and is re-exported for `analyze/driver.py`'s
#   `populate_cloneable` pass. `_COLLECTION_CLASSES` is the
#   GROUP-Collectable set: kernel collections are guaranteed Cloneable
#   for value-shaped element types; class-element collections fall
#   through to the deferred-cascade message (L-13).
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Module constants
#       _CLONEABLE_BUILTINS                    — primitives + STATUS
#       _COLLECTION_CLASSES                    — GROUP Collectable members
#
#   ─ Helpers
#       _collect_cloneable_classes(program, dep_programs)
#                                              — direct-IMPLEMENTS gathering
#       _is_cloneable_field_type(field_type, cloneable_classes,
#                                 enum_names, struct_names)
#                                              — per-field cascade decision
#
#   ─ Public entries (called from `analyze/pipeline_definition.build_pipeline()`)
#       _validate_auto_clones(program, dep_programs)
#                                              — AUTO clone preconditions
#       _validate_clone_call_sites(program, cloneable_classes)
#                                              — call-site receiver-type rule
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.clone_diagnostics — the Cloneable cascade + AUTO clone.

Validates `AUTO METHOD clone()`: the host class must be transitively
Cloneable, declare a zero-arg INIT, hold no REFERENCE fields, and have
every field be Cloneable (the cascade check). Also checks that every
`<receiver>->clone()` call site has a Cloneable static receiver type.

Wired into the pipeline by `analyze/pipeline_definition.build_pipeline()`.
`_CLONEABLE_BUILTINS` is re-exported for `analyze/driver.py`'s
`populate_cloneable` call.
"""

from __future__ import annotations

from dataclasses import fields as dc_fields, is_dataclass
from typing import TYPE_CHECKING, Any

from compiler.common import ces
from compiler.common.auto_clone_init import field_loaded_init, needed_init_signature
from compiler.common import primitives
from compiler.analyze.control_flow_scope import (
    executable_bodies,
    index_for,
    member_name,
    owner_params,
)
from compiler.analyze.support import (
    _all_inits,
    _iter_method_calls,
    _iter_vardecls,
)
from compiler.common.ast_nodes import (
    VarRef,
    FieldAccess,
    SelfRef,
    DuplicateExpr,
    LambdaExpr,
    MethodDecl,
    ReturnStmt,
)
from compiler.common.supertype_edges import interface_names
from compiler.analyze.acceptance.proof import proven_type
from compiler.common import template_names

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program, TypeRef


# Built-in types that satisfy Cloneable without an explicit IMPLEMENTS
# declaration. Primitives, STATUS, enum cases, and STRUCTs are value-typed
# (memberwise copy works); Box[T] inherits Cloneable from T (handled
# separately). Class-typed fields must IMPLEMENTS Cloneable explicitly.
#
# `String` is not in this set:
# `String.ev:47` already declares `IMPLEMENTS Cloneable, Hashable,
# Equatable[String]`, and `populate_cloneable` (symbols.py) picks the
# direct-IMPLEMENTS up. Primitives stay as the hard-floor implicit
# Cloneables — they have no class declaration to attach an IMPLEMENTS to.
_CLONEABLE_BUILTINS: frozenset[str] = frozenset(p.name for p in primitives.all_active()) | {
    "STATUS"
}

# Kernel collection classes that are guaranteed to
# expose a clone() method (with an AUTO METHOD body or equivalent). The
# compiler recognises members of this set as auto-Cloneable for AUTO
# clone synthesis, even when the class itself isn't compiled in the
# current module's class list. This is the *Cloneable* subset of
# `GROUP Collectable` in interfaces.ev — it deliberately omits members
# like `HeterogeneousQueue` whose source declares NOT IMPLEMENTS
# Cloneable.


def _collection_classes(cloneable: "set | frozenset | None" = None) -> frozenset:
    """Does:    lists the kernel collections guaranteed to expose `clone()`.
    When:    _is_cloneable_field_type, with no argument.
    Expects: cloneable: the Cloneable closure to filter by, or None.
    Returns: the members of the kernel's `GROUP Collectors`, filtered to `cloneable` when one
             is given and non-empty; empty when no kernel inventory is active.
    Mutates: nothing.
    Fails:   returns empty as above.
    Errors:  never.

    A DERIVATION, which is what the old list always was in prose: the comment called it "the
    Cloneable subset of GROUP Collectable", and then enumerated a snapshot of it.
    `Collectors` comes from the kernel; the Cloneable filter comes from the computed closure
    when the caller has one.
    """
    from compiler.common.kernel_inventory import active_group

    g = active_group("Collectors")
    return frozenset(n for n in g if n in cloneable) if cloneable else g


def _collect_cloneable_classes(program: "Program", dep_programs: list | None = None) -> set[str]:
    """Does:    collects every class that names Cloneable in its IMPLEMENTS, in this
             program and its dependencies.
    When:    _validate_auto_clones, for the set it returns to the caller.
    Expects: program: the Program.
             dep_programs: an iterable of dependency Programs, or None. The pipeline passes
             its name -> Program dict, whose iteration yields names, so nothing is read from
             the dependencies on that path.
    Returns: the class names; empty when none implements Cloneable directly.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: set[str] = set()
    for c in program.classes:
        if "Cloneable" in interface_names(c):
            out.add(c.name)
    if dep_programs:
        for dp in dep_programs:
            for c in getattr(dp, "classes", []):
                if "Cloneable" in interface_names(c):
                    out.add(c.name)
    return out


def _qualifier_makes_cloneable(c, field_type, cloneable_closure) -> bool:
    """Does:    decides whether a field typed by one of the class's own type parameters can be
             copied by an AUTO clone(), from the TEMPLATE qualifier's promise about it.
    When:    _validate_auto_clones, for a field _is_cloneable_field_type refused.
    Expects: c: the class. field_type: the field's TypeRef. cloneable_closure: the Cloneable
             class and interface names.
    Returns: True when the field is a bare type parameter `T` of `c` and every alternative of
             its constraint names `Cloneable` (or a Cloneable type), `PRIMITIVE`, `BLITTABLE`
             or a primitive type: each instantiation is then cloned or bit-copied. False
             otherwise.
    Mutates: nothing.
    Fails:   returns False for an array, a parameterized type, a name that is not one of the
             class's type parameters, and a parameter the qualifier does not constrain.
    Errors:  never.

    I.K.ix: the qualifier is the contract a template body is checked against, so the
    cascade reads it instead of refusing every `T` field.
    """
    if field_type is None or field_type.params or getattr(field_type, "is_array", False):
        return False
    if getattr(field_type, "fixed_dims", None) or getattr(field_type, "is_ndarray", False):
        return False
    if field_type.name not in [str(t) for t in (getattr(c, "type_params", None) or [])]:
        return False
    qual = getattr(c, "qualifier", None)
    tc = None
    for constraint in getattr(qual, "constraints", None) or []:
        if getattr(constraint, "type_param", None) == field_type.name:
            tc = constraint
    alternatives = getattr(tc, "alternatives", None) or []
    if not alternatives:
        return False

    def copies(atom_name: str) -> bool:
        """Does:    tests whether one atom guarantees a copyable instantiation.
        When:    _qualifier_makes_cloneable, for each atom of each alternative.
        Expects: atom_name: the atom's name, template arguments included.
        Returns: True for Cloneable, a Cloneable type, PRIMITIVE, BLITTABLE or a primitive.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        bare = template_names.declaration_key(atom_name)
        return (
            bare in ("Cloneable", "PRIMITIVE", "BLITTABLE")
            or bare in cloneable_closure
            or primitives.get(bare) is not None
        )

    return all(
        any(copies(str(getattr(a, "name", ""))) for a in (getattr(alt, "atoms", None) or []))
        for alt in alternatives
    )


def _is_cloneable_field_type(
    field_type: "TypeRef", cloneable_classes: set[str], enum_names: set[str], struct_names: set[str]
) -> tuple[bool, str | None]:
    """Does:    decides whether one field type can be copied by an AUTO clone() (the
             Cloneable cascade).
    When:    _validate_auto_clones, for each owning, non-FOREIGN_TYPE field.
    Expects: field_type: the field's TypeRef, or None. cloneable_classes: the Cloneable names.
             enum_names, struct_names: the known enums and STRUCTs.
    Returns: (True, None) for None, a primitive or STATUS, an enum, a STRUCT, a Cloneable
             class, or a kernel collection whose every type parameter is a primitive, STATUS,
             enum or STRUCT; (False, reason) for a collection with any other element (deferred,
             L-13) and for any other type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    String is not a built-in here: it passes as a class
    in the Cloneable closure. REFERENCE and FOREIGN_TYPE fields never reach this function;
    _validate_auto_clones rejects them first. L-13 sub-item 1: an
    Optional class-typed field is accepted like any other field of its class.
    """
    if field_type is None:
        return True, None
    if field_type.name in _CLONEABLE_BUILTINS:
        return True, None
    if field_type.name in enum_names:
        return True, None
    if field_type.name in struct_names:
        return True, None
    if field_type.name in cloneable_classes:
        # L-13 sub-item 1: Optional class-typed
        # fields are supported. The AUTO body (evir/build_ir/auto_clone.py
        # `synthesize_auto_clone_body`) generates an
        # IS-VALID-guarded clone — `if (this->f) { _ev_copy->f =
        # std::unique_ptr<T>(this->f->clone()); }`. Both Cloneable
        # and non-Cloneable Optional class fields go through this
        # branch; for Cloneable T the cascade naturally resolves
        # because T is in cloneable_classes; non-Cloneable T falls
        # through to the unknown-class rejection below as before.
        return True, None
    # GROUP Collectable — kernel collection classes
    # are guaranteed Cloneable. For value-shaped element types (primitive,
    # String, enum, STRUCT), the AUTO body's default copy-assignment of
    # the underlying C++ container does the right deep-copy. Class-element
    # collections need the kernel collection's own clone() to handle
    # per-element unique_ptr cloning; that lands when the kernel previews
    # compile (L-13).
    if field_type.name in _collection_classes():
        for param in field_type.params or []:
            value_shaped = (
                param.name in _CLONEABLE_BUILTINS
                or param.name in enum_names
                or param.name in struct_names
            )
            if not value_shaped:
                return False, (
                    f"AUTO clone on a `{field_type.name}` field "
                    f"with class-typed element `{param.name}` is "
                    f"deferred (compiler-bugs.md L-13). The "
                    f"kernel's `{field_type.name}` class isn't "
                    f"yet compiled with its own clone() method. "
                    f"Replace AUTO with a hand-written clone() "
                    f"body, or change the element type to a "
                    f"primitive / String / enum / STRUCT."
                )
        return True, None
    # Unknown class — not Cloneable.
    return False, (
        f"type `{field_type.name}` does not implement Cloneable. "
        f"Either add IMPLEMENTS Cloneable to `{field_type.name}` "
        f"(plus AUTO METHOD clone() RETURNS {field_type.name} {{ }}), "
        f"or replace AUTO with a hand-written clone() body."
    )


def _validate_auto_clones(
    program: "Program", dep_programs: list | None = None, src: str = ""
) -> set[str]:
    """Does:    validates every class with an AUTO method: the class must be transitively
             Cloneable, declare no RETURNS on it, have a zero-arg INIT, hold no REFERENCE or
             FOREIGN_TYPE field, and have every field Cloneable.
    When:    the analyzer pipeline's clone-validation step (pipeline_definition
             _clone_validation), before _validate_clone_call_sites; also test_passes.
    Expects: program: the analyzed Program; its `symbols.cloneable_classes` closure, when
             present, decides Cloneable-ness.
             dep_programs: an iterable of dependency Programs, or None. The pipeline passes
             its name -> Program dict, whose iteration yields names, so nothing is read from
             the dependencies on that path.
             src: the source file for the reports.
    Returns: the direct-IMPLEMENTS Cloneable set from _collect_cloneable_classes.
    Mutates: the verdict ledger, through _vouch_auto_clone, for a class with no AUTO method and
             for one whose every AUTO method passed.
    Fails:   never quietly.
    Errors:  E6066 for a class not in the Cloneable closure; E7029 for a declared non-void
             RETURNS; E6056 for no INIT to build the copy through (the zero-argument one, or
             for a template with type-parameter fields the one that loads exactly them); E3027 for a REFERENCE field; E3028 for a
             FOREIGN_TYPE field; E6057 for a field that is not Cloneable. Each is fatal, so the
             build fails, at line 0 of `src`, anchored on the class, method or field. With no
             CES engine, a ValueError.

    Every method marked AUTO is held to these rules, whatever its name. The closure, not the
    direct-IMPLEMENTS set, is used because a subclass of a Cloneable parent may not redeclare
    IMPLEMENTS Cloneable and still inherits the contract (L-14 revision). The
    canonical AUTO form has NO `RETURNS` clause (burn-the-ships slice 2): the parser leaves
    `void` there and the emitter infers the return type. AUTO clone synthesises
    `CREATE C()`, so one INIT overload must take no arguments. A cloned REFERENCE would point
    at the original's targets, so topology is left to a hand-written clone().
    """
    # L-14 revision: use the symbol-table's Cloneable closure
    # rather than the direct-IMPLEMENTS-only `_collect_cloneable_classes`.
    # The new closure covers subclasses of a Cloneable parent (which the
    # revised L-14 forbids from redeclaring IMPLEMENTS Cloneable directly)
    # — those classes inherit the contract transitively and are still
    # valid AUTO clone hosts. cloneable_classes returned to the caller
    # is still the direct-IMPLEMENTS set for cascade-failure clarity.
    cloneable_classes = _collect_cloneable_classes(program, dep_programs)
    tables = getattr(program, "symbols", None)
    cloneable_closure = getattr(tables, "cloneable_classes", set()) if tables else cloneable_classes
    enum_names = {e.name for e in program.enums}
    struct_names = {s.name for s in program.structs}
    if dep_programs:
        for dp in dep_programs:
            enum_names.update(e.name for e in getattr(dp, "enums", []))
            struct_names.update(s.name for s in getattr(dp, "structs", []))

    for c in program.classes:
        auto_clones = [m for m in c.methods if getattr(m, "is_auto", False)]
        if not auto_clones:
            _vouch_auto_clone(program, c)  # no AUTO clone(), nothing to validate
            continue
        for m in auto_clones:
            if c.name not in cloneable_closure:
                if ces._ces:
                    ces._ces.report_fatal(6066, src, 0, 0, at=c)
                raise ValueError(
                    f"class '{c.name}': AUTO METHOD clone() requires the "
                    f"class to be transitively Cloneable — either declare "
                    f"`IMPLEMENTS Cloneable` directly, or extend a parent "
                    f"class that does. Otherwise remove the AUTO modifier "
                    f"and provide an explicit clone() body."
                )
            # Burn-the-ships slice 2: the canonical form for AUTO clone()
            # has NO `RETURNS` clause. The emitter infers the C++
            # return type as `Self*` (covariant-return polymorphism on
            # raw pointer); spelling out the return type adds nothing
            # and risks the user picking the interface name (e.g.
            # `RETURNS Cloneable`) which would lose static type at
            # call sites if the emitter trusted it. The parser leaves
            # `return_type` set to TypeRef("void") for a no-RETURNS
            # method body; treat that as the canonical AUTO clone()
            # form here. Any non-void declared return is rejected.
            ret = m.return_type
            if ret is not None and ret.name != "void":
                if ces._ces:
                    ces._ces.report_fatal(7029, src, 0, 0, at=m)
                raise ValueError(
                    f"class '{c.name}': AUTO METHOD clone() must NOT "
                    f"declare a `RETURNS` clause; got `RETURNS "
                    f"{ret.name}`. The emitter infers the return "
                    f"type from the class. Canonical form: "
                    f"`AUTO METHOD clone() {{ }}`."
                )
            # Precondition: AUTO clone synthesises `CREATE C()` to allocate
            # the fresh instance, so the class must declare a zero-arg
            # INIT() in *some* overload. Multi-INIT classes only need one
            # of the overloads to be zero-arg; the AUTO body always uses
            # the zero-arg path.
            # A template with type-parameter fields builds its copy through the INIT that
            # takes exactly those fields and assigns each from its parameter instead; no
            # other INIT will do, and none is guessed at. That one is checked after the
            # fields below.
            generic = _generic_of(c, program)
            t_fields, loaded = field_loaded_init(generic)
            has_zero_arg_init = bool(t_fields) or any(len(ii.params) == 0 for ii in _all_inits(c))
            if not has_zero_arg_init:
                if ces._ces:
                    ces._ces.report_fatal(6056, src, 0, 0, at=c, situation="no_zero_arg_init")
                raise ValueError(
                    f"class '{c.name}': AUTO METHOD clone() requires a "
                    f"zero-arg INIT() — the synthesised body allocates "
                    f"a fresh instance via `CREATE {c.name}()` and then "
                    f"copies fields. Add `INIT() {{ ... }}`, or remove "
                    f"AUTO and write clone() by hand."
                )
            # Precondition: REFERENCE fields cannot be safely cloned by
            # per-field cascade — for self-referential graphs (LinkedList
            # tail_ref, node prev_refs, etc.) the cloned REFERENCE would
            # point at the *original*'s nodes, not the copies. Topology
            # is the user's problem; force a hand-written clone() body.
            ref_field = next((f for f in c.fields if getattr(f, "is_reference", False)), None)
            if ref_field is not None:
                if ces._ces:
                    ces._ces.report_fatal(3027, src, 0, 0, at=c)
                raise ValueError(
                    f"class '{c.name}': AUTO METHOD clone() cannot "
                    f"synthesise a deep copy for a class with REFERENCE "
                    f"field(s) (e.g. `.{ref_field.name}`) — per-field "
                    f"cascade would leave the cloned REFERENCEs pointing "
                    f"at the original instance's targets. Remove AUTO "
                    f"and write clone() by hand to rewire the REFERENCEs "
                    f"in the cloned topology."
                )
            for f in c.fields:
                # REFERENCE fields are rejected by the precondition above,
                # so this loop only sees owning fields.
                if getattr(f, "is_reference", False):
                    continue
                # FOREIGN_TYPE fields are opaque — the AUTO body cannot
                # reason about their copy semantics. Emit a clear
                # diagnostic now rather than letting clang fail later.
                if getattr(f, "foreign_cpp_type", None) is not None:
                    if ces._ces:
                        ces._ces.report_fatal(3028, src, 0, 0, at=f)
                    raise ValueError(
                        f"class '{c.name}': AUTO METHOD clone() cannot "
                        f"copy FOREIGN_TYPE field `.{f.name}` — the "
                        f"compiler cannot reason about the underlying "
                        f"C++ type's copy semantics. Replace AUTO with a "
                        f"hand-written clone() body that explicitly "
                        f"copies the FOREIGN_TYPE state."
                    )
                # L-14 revision: cascade check uses the closure too — a
                # subclass of a Cloneable parent is itself Cloneable
                # (transitively).
                ok, reason = _is_cloneable_field_type(
                    f.type, cloneable_closure, enum_names, struct_names
                )
                if not ok and _qualifier_makes_cloneable(c, f.type, cloneable_closure):
                    ok = True
                if not ok:
                    if ces._ces:
                        ces._ces.report_fatal(6057, src, 0, 0, at=f)
                    raise ValueError(
                        f"class '{c.name}': AUTO METHOD clone() requires "
                        f"field `.{f.name}` to be Cloneable — {reason}"
                    )
            # Reported after the field checks: a field that cannot be cloned (E6057) is
            # the deeper fault, and no INIT could build its copy.
            if t_fields:
                if loaded is None:
                    if ces._ces:
                        ces._ces.report_fatal(
                            6056,
                            src,
                            0,
                            0,
                            at=c,
                            situation="no_field_init",
                            detail=(
                                f"AUTO clone on `{generic.name}` needs "
                                f"`{needed_init_signature(t_fields)}` to build the copy "
                                f"through: one parameter per type-parameter field, in "
                                f"field order, each assigned to its field"
                            ),
                        )
                    raise ValueError(
                        f"class '{c.name}': AUTO METHOD clone() needs "
                        f"{needed_init_signature(t_fields)} to build the copy through."
                    )
        _vouch_auto_clone(program, c)  # every AUTO clone() passed every check
    return cloneable_classes


def _generic_of(cls, program):
    """Does:    finds the template declaration a class is, or is an instantiation of.
    When:    _validate_auto_clones, before choosing the INIT an AUTO clone() builds through.
    Expects: cls: a ClassDecl. program: the Program whose classes hold the template.
    Returns: cls itself when it declares type parameters; for an instantiation (it carries a
             `template_id`), the program's template of that bare name; otherwise None.
    Mutates: nothing.
    Fails:   returns None when the template is not in the program (a dependency's).
    Errors:  never.
    """
    if getattr(cls, "type_params", None):
        return cls
    tid = getattr(cls, "template_id", None)
    if not tid:
        return None
    bare = str(tid).rsplit(":", 1)[-1]
    return next(
        (
            t
            for t in getattr(program, "classes", None) or []
            if t.name == bare and getattr(t, "type_params", None)
        ),
        None,
    )


def _vouch_auto_clone(program, c) -> None:
    """Does:    vouches AUTO_CLONE_VALID on a class: the positive branch of the AUTO clone()
             rules (E6066 / E6056 / E6057 / E3027 / E3028 / E7029).
    When:    _validate_auto_clones, for a class with no AUTO method or whose AUTO methods
             all passed.
    Expects: program: the Program, possibly carrying a verdict_ledger. c: the ClassDecl.
    Returns: nothing.
    Mutates: the verdict ledger, recording the claim with source "clone".
    Fails:   does nothing when there is no ledger or the class has no entry.
    Errors:  none of its own; an error from vouch propagates.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(c):
        return
    from compiler.analyze.acceptance.obligations import AUTO_CLONE_VALID
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, c, AUTO_CLONE_VALID, "clone")


def _validate_clone_call_sites(
    program: "Program", cloneable_classes: set[str], src: str = "", index=None
) -> None:
    """Does:    rejects a `->clone()` call or a `DUPLICATE` whose operand's type is an
             owning class that is not Cloneable, and vouches each DUPLICATE
             proven sound.
    When:    the analyzer pipeline's clone-validation step (pipeline_definition
             _clone_validation), after _validate_auto_clones and after the expression types
             are resolved; also test_passes.
    Expects: program: the analyzed Program. cloneable_classes: the Cloneable names (the
             pipeline passes the symbol tables' closure). src: the fallback source file.
             index: the node index, or None to build one.
    Returns: nothing.
    Mutates: the verdict ledger, through _vouch_duplicate.
    Fails:   a `->clone()` receiver is judged only when it is a typed local, parameter or
             `.field`; String, enums, STRUCTs, unknown names and a PRIMITIVE's backing class
             that declares clone() (`NativeArray[T]`)
             pass. A DUPLICATE in a template instance's body is not refused by its
             resolved type: the call that reaches it is that rule's to judge.
    Errors:  E6058, fatal, so the build fails, in the class's own file; a DUPLICATE reports
             with situation "duplicate", and a by-value `RETURN (.field)` of an owning class
             with situation "field-return". E3055, fatal, for a DUPLICATE whose operand is
             an `opaque` (Constitution I.D.v (c): move-only, `clone()` its only copy), in
             code the module wrote; a DUPLICATE of a type parameter that may be `opaque` is
             E2178's, at the template's definition (qualifier_licence). With no CES engine,
             a ValueError.

    Every executable body is walked off the node index: METHOD, INIT,
    CONVERSIONS operator and CLEANUP — the list this replaced stopped at INIT + METHOD, and
    its local-type map came from a statement walk that missed VALUE MATCH arms and every
    block statement it did not name. `DUPLICATE x` is the same deep copy spelled as an
    operator: it lowers to `_ev_duplicate`, which calls `->clone()` on an owning handle, but
    value-copies a VALUE CLASS. Its operand is judged by its resolved type first,
    any operand included: an element, a chained field, a call's result, a dependency's class; a type
    that does not resolve falls back to the local / `.field` lookup.
    """
    enum_names = {e.name for e in program.enums}
    struct_names = {s.name for s in program.structs}
    class_names = {c.name for c in program.classes}
    # `_ev_duplicate` value-copies a VALUE CLASS (no clone() involved),
    # so only an owning-handle class needs Cloneable for DUPLICATE.
    value_class_names = {c.name for c in program.classes if c.is_value_class}
    # A PRIMITIVE's backing class that declares `clone()` (`NativeArray[T]`): a
    # PRIMITIVE takes no IMPLEMENTS, and its declared clone() IS its copy.
    primitive_cloners = {
        c.name
        for c in program.classes
        if getattr(c, "is_primitive", False) and any(m.name == "clone" for m in (c.methods or []))
    }
    # Every executable body off the node index: METHOD, INIT,
    # CONVERSIONS operator and CLEANUP — the list this replaces stopped at INIT
    # + METHOD, and its local-type map came from a statement walk that missed
    # VALUE MATCH arms and every block statement it did not name.
    for owner, c, mbody in executable_bodies(index_for(program, index, src)):
        mname = member_name(c, owner)
        owning_field_types = {f.name: f.type for f in c.fields}
        local_types: dict[str, "TypeRef"] = {p.name: p.type for p in owner_params(owner)}
        for stmt in _iter_vardecls(mbody):
            if stmt.type is not None:
                local_types[stmt.name] = stmt.type
        for mc in _iter_method_calls(mbody):
            if mc.method != "clone" or mc.args:
                continue
            # Resolve receiver type: typed VarRef or self-field.
            recv_type = None
            if isinstance(mc.obj, VarRef):
                recv_type = local_types.get(mc.obj.name)
            elif isinstance(mc.obj, FieldAccess) and isinstance(mc.obj.obj, SelfRef):
                recv_type = owning_field_types.get(mc.obj.field)
            if recv_type is None:
                continue  # MVP: skip unresolvable receivers
            # Built-in exemptions.
            if recv_type.name == "String":
                continue
            if recv_type.name in enum_names or recv_type.name in struct_names:
                continue  # value-typed; clone() is not the right call but not our error
            if recv_type.name not in class_names:
                continue  # primitive or unknown — let clang flag it
            if recv_type.name in cloneable_classes or recv_type.name in primitive_cloners:
                continue
            if ces._ces:
                ces._ces.report_fatal(
                    6058,
                    getattr(c, "source_file", "") or src,
                    getattr(mc, "line", 0) or 0,
                    0,
                    at=mc,
                )
            raise ValueError(
                f"class '{c.name}' / {mname}: receiver of `->clone()` "
                f"has type `{recv_type.name}` which does not implement "
                f"Cloneable. Add IMPLEMENTS Cloneable to "
                f"`{recv_type.name}` (plus AUTO METHOD clone() {{ }}), "
                f"or change the call site to copy by other means. "
                f"See ENVZN_CONSTITUTION.md §Cloneable Interface."
            )
        # `DUPLICATE x` is the same deep copy spelled as an operator: it
        # lowers to `_ev_duplicate`, which calls `->clone()` on an owning handle.
        # Same receiver resolution, same exemptions, same code.
        for dup in _iter_duplicates(mbody):
            # `opaque` is move-only (I.D.v (c)): clone() is its only copy, so a
            # DUPLICATE of one is refused, not lowered as a bit copy that leaves
            # two owners of one box. In a template instance's body the DUPLICATE
            # is the generic body's, which E2178 judges at the definition.
            if _duplicates_opaque(program, dup.value) and not template_names.is_instance_name(
                c.name
            ):
                if ces._ces:
                    ces._ces.report_fatal(
                        3055,
                        getattr(c, "source_file", "") or src,
                        getattr(dup, "line", 0) or 0,
                        getattr(dup, "col", 0) or 0,
                        at=dup,
                    )
                raise ValueError(
                    f"class '{c.name}' / {mname}: `DUPLICATE` of an `opaque`, which is "
                    f"move-only; use `->clone()`, the only copy of an opaque. "
                    f"See ENVZN_CONSTITUTION.md §I.D.v."
                )
            # any operand, by its resolved type — an element, a chained
            # field, a call's result, a dependency's class.
            verdict = _duplicate_verdict(program, dup.value, cloneable_classes, primitive_cloners)
            if verdict is True:
                _vouch_duplicate(program, dup)
                continue
            dup_type: Any = None
            if verdict is False and not template_names.is_instance_name(c.name):
                # Refused in code the module wrote. In a template instance's body the
                # copy is reached only by a call the instance may never receive
                # (`appendRange` on a non-Cloneable element): that is the call's
                # rule to judge, not the unreached body's — so it is left unproven.
                dup_type = _NOT_CLONEABLE
            elif isinstance(dup.value, VarRef):
                dup_type = local_types.get(dup.value.name)
            elif isinstance(dup.value, FieldAccess) and isinstance(dup.value.obj, SelfRef):
                dup_type = owning_field_types.get(dup.value.field)
            if dup_type is _NOT_CLONEABLE:
                dup_type = _named(proven_type(program, dup.value))
            elif (
                dup_type is None
                or getattr(dup_type, "is_array", False)
                or getattr(dup_type, "fixed_dims", None)
                or dup_type.name not in class_names
                or dup_type.name in value_class_names
                or dup_type.name in cloneable_classes
            ):
                continue
            if ces._ces:
                ces._ces.report_fatal(
                    6058,
                    getattr(c, "source_file", "") or src,
                    getattr(dup, "line", 0) or 0,
                    0,
                    at=dup,
                    situation="duplicate",
                )
            raise ValueError(
                f"class '{c.name}' / {mname}: `DUPLICATE` of type "
                f"`{dup_type.name}`, which does not implement Cloneable. "
                f"Add IMPLEMENTS Cloneable to `{dup_type.name}` (plus AUTO "
                f"METHOD clone() {{ }}), or move the value instead of copying it. "
                f"See ENVZN_CONSTITUTION.md §Cloneable Interface."
            )
        # `RETURN (.field)` from a method that returns the field's class by value
        # leaves the field where it is and hands back a copy of it. That copy is a
        # deep copy like DUPLICATE's, so it needs the class's clone(); a class
        # without one had no copy the language could name, and the C++ backend
        # quietly used the copy constructor C++ writes for itself, which LLVM does
        # not have (translate/REQUEST_synthesized_clone, item 2). It is refused,
        # under the same code and by the same verdict as DUPLICATE: the language
        # never inserts a copy the class does not declare (I.G(d)).
        if not _returns_by_value(owner) or template_names.is_instance_name(c.name):
            continue
        for ret in _iter_returns(mbody):
            v = ret.expr
            if not (isinstance(v, FieldAccess) and isinstance(v.obj, SelfRef)):
                continue
            if _duplicate_verdict(program, v, cloneable_classes, primitive_cloners) is not False:
                continue
            type_name = _named(proven_type(program, v)).name
            if ces._ces:
                ces._ces.report_fatal(
                    6058,
                    getattr(c, "source_file", "") or src,
                    getattr(ret, "line", 0) or 0,
                    0,
                    at=ret,
                    situation="field-return",
                )
            raise ValueError(
                f"class '{c.name}' / {mname}: `RETURN (.{v.field})` copies a "
                f"`{type_name}`, which does not implement Cloneable. Add IMPLEMENTS "
                f"Cloneable to `{type_name}` (plus AUTO METHOD clone() {{ }}), return "
                f"a REFERENCE to the field, or move it out with `:=`. "
                f"See ENVZN_CONSTITUTION.md §Cloneable Interface."
            )


def _returns_by_value(owner) -> bool:
    """Does:    tests whether an executable body is a METHOD that returns one value by value.
    When:    _validate_clone_call_sites, before judging its `RETURN (.field)` statements.
    Expects: owner: the body's owner (a MethodDecl, an InitDecl, a CLEANUP, an operator).
    Returns: True for a MethodDecl whose single return is neither a REFERENCE nor a pipe-XOR
             or multi-value shape; False for anything else.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not isinstance(owner, MethodDecl):
        return False
    rt = owner.return_type
    return not (
        rt is None
        or owner.returns_is_reference
        or owner.returns_is_mutable_reference
        or getattr(rt, "is_reference", False)
        or owner.return_is_pipe
        or owner.extra_returns
    )


def _iter_returns(obj):
    """Does:    yields every ReturnStmt of a body, leaving out a lambda's own returns.
    When:    _validate_clone_call_sites, once per method body that returns by value.
    Expects: obj: any AST value: a node, a list, a scalar or None.
    Returns: a generator of ReturnStmts in source order; none from inside a LambdaExpr, whose
             RETURN answers the lambda, not the method.
    Mutates: nothing.
    Fails:   yields nothing for a scalar or None.
    Errors:  never.
    """
    if isinstance(obj, ReturnStmt):
        yield obj
    if isinstance(obj, (str, int, float, bool, LambdaExpr)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_returns(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_returns(getattr(obj, f.name))


_NOT_CLONEABLE = object()


class _named:
    """The `.name` the E6058 report reads, for a type found by resolution."""

    def __init__(self, resolved):
        """Does:    builds a stand-in carrying the `.name` the E6058 report reads, for a type
                 found by resolution.
        When:    _validate_clone_call_sites, for a DUPLICATE refused by its resolved type.
        Expects: resolved: a ResolvedType, possibly a REFERENCE to the type, or None.
        Returns: nothing; sets `self.name` to the declaration's name, or "?" when there is none.
        Mutates: self.name.
        Fails:   never.
        Errors:  never.
        """
        decl = getattr(_strip(resolved), "decl", None)
        self.name = decl.name if decl is not None else "?"


def _strip(resolved):
    """Does:    unwraps a REFERENCE type to its referent.
    When:    _duplicate_verdict and _named.__init__.
    Expects: resolved: a ResolvedType, or None.
    Returns: the first argument of a REFERENCE that has one; the input unchanged otherwise,
             None included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.resolved_type import TypeKind

    if resolved is not None and resolved.kind is TypeKind.REFERENCE and resolved.args:
        return resolved.args[0]
    return resolved


def _duplicate_verdict(program, value, cloneable_classes, primitive_cloners):
    """Does:    judges whether `DUPLICATE value` may copy its operand, by the operand's
             resolved type.
    When:    _validate_clone_call_sites, for each DUPLICATE.
    Expects: program: the Program. value: the operand. cloneable_classes: the Cloneable
             names. primitive_cloners: PRIMITIVE backing classes that declare clone().
    Returns: True for a value type, String / ByteBuffer, a Cloneable class, or a Cloneable
             interface; False for an owning class that is not Cloneable (E6058); None when the
             type is not proven, or is an array, an interface or a type parameter this rule
             does not judge.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    from compiler.analyze.acceptance.proof import is_proven

    resolved = _strip(proven_type(program, value))
    if not is_proven(resolved):
        return None
    return _copy_verdict(program, resolved, cloneable_classes, primitive_cloners)


def _copy_verdict(program, resolved, cloneable_classes, primitive_cloners):
    """Does:    judges a resolved type for _duplicate_verdict.
    When:    _duplicate_verdict, and itself for an array's element.
    Expects: program: the Program, for its symbol tables. resolved: a proven ResolvedType.
             cloneable_classes, primitive_cloners: as for _duplicate_verdict.
    Returns: None for `opaque`, which has no DUPLICATE (E3055 refuses one directly). True
             for any other primitive, an enum, STRUCT or VALUE CLASS; for an array whose element is
             True; for an interface that is or EXTENDS Cloneable (I.K.iv(c)); for an
             always-present container, a Cloneable class or a primitive cloner; and for a
             class the tables mark VALUE. False for any other class the tables find. None for
             an array whose element is not True, any other interface, a class the tables do
             not find, and every other kind.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    from compiler.common.resolved_type import TypeKind, is_move_only_value

    if resolved.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY) and resolved.args:
        element = _copy_verdict(program, resolved.args[0], cloneable_classes, primitive_cloners)
        return True if element is True else None
    if is_move_only_value(resolved):
        # `opaque` has no DUPLICATE (I.D.v (c)): E3055 refuses one directly, and an
        # array of them is not this rule's to prove.
        return None
    if resolved.kind in (TypeKind.PRIMITIVE, TypeKind.ENUM, TypeKind.STRUCT, TypeKind.VALUE_CLASS):
        return True
    if resolved.kind is TypeKind.INTERFACE and resolved.decl is not None:
        # An interface that EXTENDS Cloneable declares the copy every implementer
        # gives (I.K.iv(c)): DUPLICATE dispatches clone() through it.
        return True if _interface_is_cloneable(program, resolved.decl) else None
    if resolved.kind is not TypeKind.CLASS or resolved.decl is None:
        return None
    name = resolved.decl.name
    if (
        name in primitives.always_present_type_names()
        or name in cloneable_classes
        or name in primitive_cloners
    ):
        return True
    tables = getattr(program, "symbols", None)
    declaration = tables.lookup_class((name, resolved.decl.module)) if tables is not None else None
    if declaration is None:
        return None
    return True if declaration.is_value_class else False


def _interface_is_cloneable(program, decl) -> bool:
    """Does:    tests whether an interface is Cloneable or EXTENDS it.
    When:    _copy_verdict, for an interface-typed DUPLICATE operand.
    Expects: program: the Program, for its symbol tables. decl: the interface's type
             declaration, with `name` and `module`.
    Returns: True when the interface or one of its ancestors is named Cloneable (qualifier and
             type arguments stripped); False when there are no tables or the tables do not
             hold the interface.
    Mutates: nothing.
    Fails:   returns False as above.
    Errors:  never.
    """
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    tables = getattr(program, "symbols", None)
    if tables is None:
        return False
    key = (decl.name, decl.module)
    if tables.lookup_interface(key) is None:
        return False
    ancestors = build_type_hierarchy(tables).interface_ancestors(key)
    names = {key[0]} | {ancestor[0] for ancestor in ancestors}
    return any(name.rsplit(":", 1)[-1].split("[", 1)[0] == "Cloneable" for name in names)


def _duplicates_opaque(program, value) -> bool:
    """Does:    tests whether a DUPLICATE's operand is an `opaque`, by its resolved type.
    When:    _validate_clone_call_sites, before judging each DUPLICATE (E3055).
    Expects: program: the Program. value: the DUPLICATE's operand.
    Returns: True when the operand's proven type, or the referent of a REFERENCE to it, is a
             move-only primitive (`opaque`, I.D.v (c)); False otherwise, an unproven type,
             an array of opaque and a type parameter included (E2178 judges T).
    Mutates: nothing.
    Fails:   returns False as above.
    Errors:  never.
    """
    from compiler.common.resolved_type import is_move_only_value

    return is_move_only_value(_strip(proven_type(program, value)))


def _vouch_duplicate(program, dup) -> None:
    """Does:    vouches DUPLICATE_SOURCE_CLONEABLE on a DUPLICATE, from E6058's positive
             branch.
    When:    _validate_clone_call_sites, when _duplicate_verdict returns True.
    Expects: program: the Program, possibly carrying a verdict_ledger. dup: the
             DuplicateExpr.
    Returns: nothing.
    Mutates: the verdict ledger, recording the claim with source "clone".
    Fails:   does nothing when there is no ledger, the node has no entry, or the entry does
             not owe the claim.
    Errors:  none of its own; an error from vouch propagates.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(dup)
        or not ledger.entry_of(dup).owes("DUPLICATE_SOURCE_CLONEABLE")
    ):
        return
    from compiler.analyze.acceptance.obligations import DUPLICATE_SOURCE_CLONEABLE
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, dup, DUPLICATE_SOURCE_CLONEABLE, "clone")


def _iter_duplicates(obj):
    """Does:    yields every DuplicateExpr inside an AST value, recursing through lists,
             tuples and dataclass fields.
    When:    _validate_clone_call_sites, once per executable body.
    Expects: obj: any AST value: a node, a list, a scalar or None.
    Returns: a generator of DuplicateExprs, outermost first; a nested DUPLICATE is yielded
             too.
    Mutates: nothing.
    Fails:   yields nothing for a scalar or None.
    Errors:  never.
    """
    if isinstance(obj, DuplicateExpr):
        yield obj
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_duplicates(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_duplicates(getattr(obj, f.name))
