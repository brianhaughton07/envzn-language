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
#   Validate the Bug #23 Cloneable cascade. Two related checks:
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
"""compiler.clone_diagnostics — Bug #23 Cloneable cascade + AUTO clone.

Validates `AUTO METHOD clone()`: the host class must be transitively
Cloneable, declare a zero-arg INIT, hold no REFERENCE fields, and have
every field be Cloneable (the cascade check). Also checks that every
`<receiver>->clone()` call site has a Cloneable static receiver type.

Extracted from `module_driver.py` (analyzer-pass / diagnostic-module
split). Wired into the pipeline by `analyze/pipeline_definition.build_pipeline()`.
`_CLONEABLE_BUILTINS` is re-exported for `analyze/driver.py`'s
`populate_cloneable` call.
"""

from __future__ import annotations

from dataclasses import fields as dc_fields, is_dataclass
from typing import TYPE_CHECKING, Any

from compiler.common import ces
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
from compiler.common.ast_nodes import VarRef, FieldAccess, SelfRef, DuplicateExpr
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
# DEMAGIC Phase A (2026-05-01): `String` was removed from this set.
# `String.ev:47` already declares `IMPLEMENTS Cloneable, Hashable,
# Equatable[String]`, and `populate_cloneable` (symbols.py) picks the
# direct-IMPLEMENTS up. Primitives stay as the hard-floor implicit
# Cloneables — they have no class declaration to attach an IMPLEMENTS to.
_CLONEABLE_BUILTINS: frozenset[str] = frozenset(p.name for p in primitives.all_active()) | {
    "STATUS"
}

# Bug #23 Phase 2 — kernel collection classes that are guaranteed to
# expose a clone() method (with an AUTO METHOD body or equivalent). The
# compiler recognises members of this set as auto-Cloneable for AUTO
# clone synthesis, even when the class itself isn't compiled in the
# current module's class list. This is the *Cloneable* subset of
# `GROUP Collectable` in interfaces.ev — it deliberately omits members
# like `HeterogeneousQueue` whose source declares NOT IMPLEMENTS
# Cloneable.
# DEAD-CANDIDATE 2026-09-15 — hand-copied from `GROUP Collectors`
# (kernel/src/interfaces.ev), now read rather than mirrored. See
# `kernel_inventory.active_group`.
# _COLLECTION_CLASSES: frozenset[str] = frozenset({
#     "Array", "LinkedList", "Stack", "Queue", "Deque",
#     "SortedList", "Set", "Dictionary", "Box",
# })


def _collection_classes(cloneable: "set | frozenset | None" = None) -> frozenset:
    """Kernel collections guaranteed to expose `clone()`.

    A DERIVATION, which is what the old list always was in prose: the comment
    called it "the Cloneable subset of GROUP Collectable", and then enumerated
    a snapshot of it. `Collectors` comes from the kernel; the Cloneable filter
    comes from the computed closure when the caller has one.
    """
    from compiler.common.kernel_inventory import active_group

    g = active_group("Collectors")
    return frozenset(n for n in g if n in cloneable) if cloneable else g


def _collect_cloneable_classes(program: "Program", dep_programs: list | None = None) -> set[str]:
    """Bug #23 — every class with `IMPLEMENTS Cloneable` (this program +
    dependencies). Used by the cascade-failure rule and by `.clone()` call-
    site resolution."""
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


def _is_cloneable_field_type(
    field_type: "TypeRef", cloneable_classes: set[str], enum_names: set[str], struct_names: set[str]
) -> tuple[bool, str | None]:
    """Bug #23 cascade-failure check on a single field type.

    Returns (is_cloneable, reason_if_not). A field is Cloneable when:
      - It's a built-in (primitive / STATUS / String) — always.
      - It's an enum or STRUCT — value-typed, memberwise copy works.
      - It's an array of a Cloneable element type — element check recurses.
      - It's a class type whose name is in `cloneable_classes`.
      - It's REFERENCE-typed — the AUTO clone skips the field (REFERENCE
        doesn't own; the clone doesn't transfer the reference). Treated as
        Cloneable for the purpose of the cascade check; emitter omits it
        from the body.
      - It's FOREIGN_TYPE — out of scope (compiler can't reason about
        the underlying C++ type's copy semantics). Marked non-Cloneable
        with a clear diagnostic.

    Optional class-typed fields are deferred to L-13 — the storage shape
    interaction with class-typed Optional fields needs Bug #32's Optional
    work to mature first.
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
        # L-13 sub-item 1 (closed 2026-05-02): Optional class-typed
        # fields are now supported. The emit (emitter.py
        # `_emit_auto_clone_body` Optional-class branch) generates an
        # IS-VALID-guarded clone — `if (this->f) { _ev_copy->f =
        # std::unique_ptr<T>(this->f->clone()); }`. Both Cloneable
        # and non-Cloneable Optional class fields go through this
        # branch; for Cloneable T the cascade naturally resolves
        # because T is in cloneable_classes; non-Cloneable T falls
        # through to the unknown-class rejection below as before.
        return True, None
    # Bug #23 Phase 2 / GROUP Collectable — kernel collection classes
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
    """Bug #23 — for every class with `AUTO METHOD clone()`:
      - The class must declare `IMPLEMENTS Cloneable`.
      - The method's return type must be the class's own name (covariant
        return is allowed: a class implementing `Cloneable` may return
        either itself or any other class implementing `Cloneable`; for
        AUTO V1 we accept the class's own name as the canonical shape).
      - Each field on the class must be Cloneable per
        `_is_cloneable_field_type`. Cascade failures emit a precise
        diagnostic anchored at the field/class.

    Returns the cloneable_classes set so the caller can pass it to
    `_validate_clone_call_sites`.
    """
    # L-14 revision (2026-04-30): use the symbol-table's Cloneable closure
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
            has_zero_arg_init = any(len(ii.params) == 0 for ii in _all_inits(c))
            if not has_zero_arg_init:
                if ces._ces:
                    ces._ces.report_fatal(6056, src, 0, 0, at=c)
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
                if not ok:
                    if ces._ces:
                        ces._ces.report_fatal(6057, src, 0, 0, at=f)
                    raise ValueError(
                        f"class '{c.name}': AUTO METHOD clone() requires "
                        f"field `.{f.name}` to be Cloneable — {reason}"
                    )
        _vouch_auto_clone(program, c)  # every AUTO clone() passed every check
    return cloneable_classes


def _vouch_auto_clone(program, c) -> None:
    """The positive branch (Phase 9 of 11, step 4) of the AUTO clone() rules
    (E6066 / E6056 / E6057 / E3027 / E3028 / E7029)."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(c):
        return
    from compiler.analyze.acceptance.obligations import AUTO_CLONE_VALID
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, c, AUTO_CLONE_VALID, "clone")


def _validate_clone_call_sites(
    program: "Program", cloneable_classes: set[str], src: str = "", index=None
) -> None:
    """Bug #23 — `<receiver>->clone()` requires the receiver's static type
    to implement Cloneable. MVP scope: checks only typed VarRef receivers
    where the var's declared type is a class. Skips method-call results,
    chained accesses, and any receiver whose type can't be statically
    resolved (same MVP boundary as L-7 / L-10's receiver-class-aware
    dispatch — when richer per-scope type tracking lands, this validator
    extends with it).

    Built-in `String->clone()` is exempt — String is a kernel-guaranteed
    Cloneable per the spec, even without an explicit IMPLEMENTS declaration.
    """
    enum_names = {e.name for e in program.enums}
    struct_names = {s.name for s in program.structs}
    class_names = {c.name for c in program.classes}
    # gh #350 — `_ev_duplicate` value-copies a VALUE CLASS (no clone() involved),
    # so only an owning-handle class needs Cloneable for DUPLICATE.
    value_class_names = {c.name for c in program.classes if c.is_value_class}
    # A PRIMITIVE's backing class that declares `clone()` (`NativeArray[T]`): a
    # PRIMITIVE takes no IMPLEMENTS, and its declared clone() IS its copy
    # (native-array-primitive-design §2.1, §19.2).
    primitive_cloners = {
        c.name
        for c in program.classes
        if getattr(c, "is_primitive", False) and any(m.name == "clone" for m in (c.methods or []))
    }
    # Every executable body off the node index (Phase 7 step 5): METHOD, INIT,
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
        # gh #350 — `DUPLICATE x` is the same deep copy spelled as an operator: it
        # lowers to `_ev_duplicate`, which calls `->clone()` on an owning handle.
        # Same receiver resolution, same exemptions, same code.
        for dup in _iter_duplicates(mbody):
            # gh #559: any operand, by its resolved type — an element, a chained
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


_NOT_CLONEABLE = object()


class _named:
    """The `.name` the E6058 report reads, for a type found by resolution."""

    def __init__(self, resolved):
        decl = getattr(_strip(resolved), "decl", None)
        self.name = decl.name if decl is not None else "?"


def _strip(resolved):
    from compiler.common.resolved_type import TypeKind

    if resolved is not None and resolved.kind is TypeKind.REFERENCE and resolved.args:
        return resolved.args[0]
    return resolved


def _duplicate_verdict(program, value, cloneable_classes, primitive_cloners):
    """True when `DUPLICATE value` copies a value type, String / ByteBuffer, or a
    Cloneable class; False when it copies an owning class that is not Cloneable
    (E6058); None when the type is not resolved, or is an array, an interface or a
    type parameter this rule does not judge."""
    from compiler.analyze.acceptance.proof import is_proven

    resolved = _strip(proven_type(program, value))
    if not is_proven(resolved):
        return None
    return _copy_verdict(program, resolved, cloneable_classes, primitive_cloners)


def _copy_verdict(program, resolved, cloneable_classes, primitive_cloners):
    """`_duplicate_verdict` for a resolved type. An array copies each element: it is
    proven when its element is; any other array verdict is left unjudged."""
    from compiler.common.resolved_type import TypeKind

    if resolved.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY) and resolved.args:
        element = _copy_verdict(program, resolved.args[0], cloneable_classes, primitive_cloners)
        return True if element is True else None
    if resolved.kind in (TypeKind.PRIMITIVE, TypeKind.ENUM, TypeKind.STRUCT, TypeKind.VALUE_CLASS):
        return True
    if resolved.kind is TypeKind.INTERFACE and resolved.decl is not None:
        # An interface that EXTENDS Cloneable declares the copy every implementer
        # gives (I.K.iv(c), §11.4): DUPLICATE dispatches clone() through it.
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
    """`decl` (an interface's type declaration) is Cloneable or EXTENDS it."""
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


def _vouch_duplicate(program, dup) -> None:
    """DUPLICATE_SOURCE_CLONEABLE, from E6058's positive branch (Phase 9 of 11, step 4)."""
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
    """Recursively walk any AST value; yield every DuplicateExpr encountered."""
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


# ── DEAD-CANDIDATE 2026-10-07 — the INIT+METHOD body list E6058 used before the node index
# (Phase 7 step 5). Replaced by `executable_bodies`; remove after a clean full-suite run.
# for c in program.classes:
#     # Build a per-method local-var type map (parameters + simple VarDecls).
#     method_contexts = []
#     for ii in _all_inits(c):
#         method_contexts.append(("INIT", ii.body, ii.params))
#     for m in c.methods:
#         method_contexts.append((m.name, m.body, m.params))
#     owning_field_types = {f.name: f.type for f in c.fields}
#     for mname, mbody, mparams in method_contexts:
#         local_types: dict[str, "TypeRef"] = {p.name: p.type for p in mparams}
#         for stmt in _iter_method_stmts_in_order(mbody):
#             if isinstance(stmt, VarDecl) and stmt.type is not None:
#                 local_types[stmt.name] = stmt.type
