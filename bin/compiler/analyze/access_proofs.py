# compiler/analyze/access_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Names, fields, calls and CREATE targets, proven (Phase 9 of 11, step 4,
object-oriented).

Each proof is the positive condition of the rule behind the claim, read off facts
the analyzer has already settled: a name the typer bound to a value is not a type
read as one (E6093); a field read the typer resolved exists (E6076/E6084); a field
or method is visible when it is public, or private and reached from its own class
(E6009/E6088); a call to a NAMESPACE uses `.` and any other call `->` (E1106/E1124);
a CREATE names a concrete class (E6029). A class this module cannot look up — and
any claim whose fact is not settled — stays owed.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import (
    is_discard_slot_type,
    is_proven,
    names_a_type,
    proven_type,
    vouch,
    written_type,
)
from compiler.common import primitives
from compiler.common.resolved_type import TypeKind
from compiler.common.supertype_edges import parent_declaration

_RULE = "access_proofs"
_NOT_CONSTRUCTIBLE = frozenset({"Identity", "Future"})
_ARRAYS = frozenset(
    {
        TypeKind.ARRAY,
        TypeKind.FIXED_ARRAY,
        TypeKind.SSO_ARRAY,
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
    }
)


def _strip(resolved):
    if resolved is not None and resolved.kind is TypeKind.REFERENCE and resolved.args:
        return resolved.args[0]
    return resolved


def prove_access(program, context) -> None:
    """Vouch for every name, field, call and CREATE whose rule's positive condition holds."""
    node_index = context.node_index
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    type_names = tables.type_name_varrefs

    def class_of(resolved):
        """The ClassDecl a proven class type names, or None."""
        resolved = _strip(resolved)
        if (
            not is_proven(resolved)
            or resolved.kind not in (TypeKind.CLASS, TypeKind.VALUE_CLASS)
            or resolved.decl is None
        ):
            return None
        return tables.lookup_class((resolved.decl.name, resolved.decl.module))

    def enclosing_class(entry):
        return next(
            (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
        )

    def is_value(expr) -> bool:
        """A receiver or name that denotes a value, not a type."""
        if expr is None or type(expr).__name__ == "SelfRef":
            return True
        if type(expr).__name__ == "VarRef" and expr.name == "__super__":
            return True  # SUPER: SELF's own parent part, a value (I.K.vi)
        if type(expr).__name__ == "VarRef" and getattr(expr, "nid", None) in type_names:
            return False
        return is_proven(proven_type(program, expr))

    def singleton_or_namespace(expr) -> bool:
        """A type name E6093 admits as a receiver: a SINGLETON or a NAMESPACE."""
        if type(expr).__name__ != "VarRef":
            return False
        declaration = tables.lookup_class(expr.name)
        return bool(
            declaration is not None and (declaration.is_singleton or declaration.is_namespace)
        )

    def namespace_named(expr) -> bool:
        if type(expr).__name__ != "VarRef" or getattr(expr, "nid", None) not in type_names:
            return False
        declaration = tables.lookup_class(expr.name)
        return bool(declaration is not None and declaration.is_namespace)

    # A name: a value, or a type name standing as a call's or field read's receiver.
    for entry in node_index.nodes_of_kind("VarRef"):
        name = entry.node
        receiver = entry.field_name == "obj" and type(entry.parent).__name__ in (
            "FieldAccess",
            "MethodCallExpr",
        )
        if (
            (getattr(name, "nid", None) not in type_names and is_proven(proven_type(program, name)))
            or (receiver and getattr(name, "nid", None) in type_names)
            or (receiver and name.name == "FOREIGN")
            or names_a_type(program, entry) is not None
        ):
            vouch(program, name, owed.NAME_IS_VALUE, _RULE)

    for entry in node_index.nodes_of_kind("FieldAccess"):
        access = entry.node
        if is_proven(proven_type(program, access)):
            vouch(program, access, owed.FIELD_RESOLVED, _RULE)
        if not (
            type(access.obj).__name__ == "VarRef" and access.obj.qualifier
        ) or not _names_a_namespace(tables, access.obj.qualifier):
            # `Data::Agg.SUM`: `::` qualifies by module, and the member is reached
            # with `.`. Only a NAMESPACE named before `::` is E1109's.
            vouch(program, access, owed.NAMESPACE_SEPARATOR, _RULE)
        receiver_entry = node_index.entry_of(access.obj)
        _held = _strip(proven_type(program, access.obj))
        if access.field == "value" and is_proven(_held) and _held.kind is TypeKind.ENUM:
            vouch(program, access, owed.FIELD_VISIBLE, _RULE)  # an enum's integer is public
            continue
        named = names_a_type(program, receiver_entry) if receiver_entry is not None else None
        if named is not None and named.kind is TypeKind.ENUM:
            vouch(program, access, owed.FIELD_VISIBLE, _RULE)  # an enum's cases are public
            continue
        if named is not None and named.kind in (
            TypeKind.CLASS,
            TypeKind.VALUE_CLASS,
            TypeKind.NAMESPACE,
        ):
            holder = (
                tables.lookup_class((named.decl.name, named.decl.module))  # `Class.CONSTANT`
                if named.decl is not None
                else None
            )
            constant = next(
                (f for f in (holder.fields if holder else ()) if f.name == access.field), None
            )
            if constant is not None and _visible(
                constant.modifiers, constant.is_internal, holder, enclosing_class(entry), tables
            ):
                vouch(program, access, owed.FIELD_VISIBLE, _RULE)
            continue
        if (
            _strip(proven_type(program, access.obj)) is not None
            and is_proven(proven_type(program, access))
            and _strip(proven_type(program, access.obj)).kind in _ARRAYS
        ):
            vouch(program, access, owed.FIELD_VISIBLE, _RULE)  # an array's built-in fields
            continue
        receiver_type = _strip(proven_type(program, access.obj))
        if (
            is_proven(receiver_type)
            and receiver_type.kind is TypeKind.PRIMITIVE
            and receiver_type.decl is not None
        ):
            # A primitive's own components, read inside its PRIMITIVE backing class.
            backing = primitives.backing_class(receiver_type.decl.name)
            holder = tables.lookup_class(backing) if backing else None
            field = next(
                (f for f in (holder.fields if holder else ()) if f.name == access.field), None
            )
            if field is not None and _visible(
                field.modifiers, field.is_internal, holder, enclosing_class(entry), tables
            ):
                vouch(program, access, owed.FIELD_VISIBLE, _RULE)
            continue
        if _struct_has_field(
            tables, proven_type(program, access.obj), access.field, enclosing_class(entry)
        ):
            # A STRUCT's fields are all public (they take no visibility modifier).
            vouch(program, access, owed.FIELD_VISIBLE, _RULE)
            continue
        owner = (
            enclosing_class(entry)
            if type(access.obj).__name__ == "SelfRef"
            else class_of(proven_type(program, access.obj))
            or class_of(_strip(proven_type(program, access.obj)))
        )
        field, holder = _find_field(owner, access.field, tables)
        if field is not None and _visible(
            field.modifiers,
            field.is_internal,
            holder,
            _accessor(entry, tables) or enclosing_class(entry),
            tables,
        ):
            vouch(program, access, owed.FIELD_VISIBLE, _RULE)

    records = getattr(program, "call_resolutions", None) or {}
    for entry in node_index.nodes_of_kind("MethodCallExpr"):
        call = entry.node
        receiver = call.obj
        if type(receiver).__name__ == "VarRef" and receiver.name == "FOREIGN":
            # The sentinel is no type name (E6093), the parser marks the call as an
            # arrow call (E1106/E1124 pass it), and a BIND is no class member (the
            # visibility rules E6088/E6096/E6034).
            vouch(program, call, owed.CALL_RECEIVER_IS_VALUE, _RULE)
            vouch(program, call, owed.CALL_ARROW_FORM, _RULE)
            vouch(program, call, owed.CALL_VISIBLE, _RULE)
            continue
        if is_value(receiver) or singleton_or_namespace(receiver):
            vouch(program, call, owed.CALL_RECEIVER_IS_VALUE, _RULE)
        # `.` on a NAMESPACE; `->` on a value or a SINGLETON instance (E1106 refuses
        # `->` only on a NAMESPACE; `printline(…)` desugars to `Stdio->printline`).
        if (namespace_named(receiver) and not call.used_arrow) or (
            call.used_arrow
            and (
                is_value(receiver)
                or (singleton_or_namespace(receiver) and not namespace_named(receiver))
            )
        ):
            vouch(program, call, owed.CALL_ARROW_FORM, _RULE)
        decl = getattr(records.get(call.nid), "decl", None)
        if type(decl).__name__ in ("Param", "ForeignDecl", "MethodSig"):
            # A function value, a BIND, or an interface method — which an interface
            # publishes to everyone holding the lens (I.H(b)); an interface is never
            # INTERNAL (I.N).
            vouch(program, call, owed.CALL_VISIBLE, _RULE)
        if decl is not None and type(decl).__name__ == "MethodDecl":
            holder = _holder_of(decl, tables)
            access = ["PRIVATE"] if decl.is_private else ["PROTECTED"] if decl.is_protected else []
            if holder is not None and _visible(
                access, decl.is_internal, holder, enclosing_class(entry), tables
            ):
                vouch(program, call, owed.CALL_VISIBLE, _RULE)

    for entry in node_index.nodes_of_kind("CreateExpr"):
        create = entry.node
        created = _strip(proven_type(program, create))
        if is_proven(created) and created.kind is TypeKind.STRUCT:
            # A STRUCT (a module's or one nested in a class) is built from its field
            # list: concrete, and never a VALUE CLASS.
            vouch(program, create, owed.CREATE_TARGET_RESOLVED, _RULE)
            vouch(program, create, owed.VALUE_CLASS_NOT_BEHIND_INTERFACE, _RULE)
            continue
        target = class_of(proven_type(program, create))
        if target is None or create.class_name in _NOT_CONSTRUCTIBLE:
            continue
        if not (target.is_abstract or target.is_singleton or target.is_namespace):
            vouch(program, create, owed.CREATE_TARGET_RESOLVED, _RULE)
        if not target.is_value_class:
            vouch(program, create, owed.VALUE_CLASS_NOT_BEHIND_INTERFACE, _RULE)

    # A CREATE whose target is an array or a primitive-backed value (`decimal128`)
    # names no class at all: no abstract, singleton or namespace target can arise.
    for entry in node_index.nodes_of_kind("CreateExpr"):
        created = _strip(proven_type(program, entry.node))
        # `CREATE(n)` names no class either: it allocates the array slot it lands in.
        if not entry.node.class_name or (
            is_proven(created) and created.kind in (_ARRAYS | {TypeKind.PRIMITIVE})
        ):
            vouch(program, entry.node, owed.CREATE_TARGET_RESOLVED, _RULE)

    # E1133 judges only a CREATE that initializes a local declared with an interface
    # type; any other CREATE sits behind no interface.
    for entry in node_index.nodes_of_kind("CreateExpr"):
        parent = entry.parent
        behind = (
            type(parent).__name__ == "VarDecl"
            and entry.field_name == "init"
            and getattr(parent.type, "name", None) is not None
            and tables.lookup_interface(parent.type.name) is not None
        )
        if not behind:
            vouch(program, entry.node, owed.VALUE_CLASS_NOT_BEHIND_INTERFACE, _RULE)

    for entry in node_index.nodes_of_kind("AssignStmt"):
        if not entry.node.chain or _chain_reachable(
            program, entry, tables, class_of, enclosing_class(entry)
        ):
            # No chain names no field; a chain whose every hop is a visible field
            # of a class or STRUCT, never an array's (E6084/E6009/E6095/E6034/E6085).
            vouch(program, entry.node, owed.TARGET_FIELD_EXISTS, _RULE)

    # A written type names no HIDDEN class: every class it names, its arguments'
    # included, is found and is not HIDDEN (E1131).
    declared = getattr(program, "resolved_declared_types", None) or {}

    def names_no_hidden(resolved) -> bool:
        if not is_proven(resolved):
            return False
        if resolved.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS):
            target = class_of(resolved)
            if target is None or target.is_hidden:
                return False
        return all(names_no_hidden(argument) for argument in (resolved.args or ()))

    for entry in node_index.nodes_of_kind("TypeRef"):
        if names_no_hidden(written_type(program, entry)) or is_discard_slot_type(entry):
            vouch(program, entry.node, owed.TYPE_NOT_HIDDEN, _RULE)

    # A field write through SELF: the field exists along the class's EXTENDS line
    # and is visible from it (E6084/E6009/E6095); the write sits in an INIT or a
    # MODIFY method (E1098); it writes a class's own field, not a UNION arm (E6111).
    for entry in node_index.nodes_of_kind("SelfAssignStmt"):
        write = entry.node
        owner = enclosing_class(entry)
        field, holder = _find_field(owner, write.field, tables)
        member = next(
            (
                d
                for d in reversed(entry.declaration_chain)
                if type(d).__name__ in ("MethodDecl", "InitDecl")
            ),
            None,
        )
        # INIT and CLEANUP write fields by definition (I.H); a MODIFY method may (E1098).
        if (
            type(member).__name__ == "InitDecl"
            or getattr(member, "is_modify", False)
            or (member is None and _in_cleanup(node_index, entry, owner))
        ):
            vouch(program, write, owed.MODIFY_CONTEXT, _RULE)
        if write.chain:
            # `.a.b = v`: each link exists and is visible from here, and a UNION arm
            # written is not an owning one (E6111 judges only those).
            links = _self_chain(program, owner, write)
            if links is not None and all(
                _visible(f.modifiers, f.is_internal, h, owner, tables) if h is not None else True
                for f, h in links
            ):
                vouch(program, write, owed.FIELD_EXISTS_AND_VISIBLE, _RULE)
            if links is not None and (
                _arm_not_owning(program, links) or type(write.expr).__name__ == "NoneLit"
            ):
                # Or `.store.obj = EMPTY`: a RELEASE of the live arm, not a write,
                # always legal (E6111 — how CLEANUP drops the payload).
                vouch(program, write, owed.UNION_ARM_NOT_LIVE, _RULE)
            continue
        if field is not None and _visible(
            field.modifiers, field.is_internal, holder, owner, tables
        ):
            vouch(program, write, owed.FIELD_EXISTS_AND_VISIBLE, _RULE)
        if owner is not None and not any(
            type(d).__name__ == "UnionDecl" for d in entry.declaration_chain
        ):
            vouch(program, write, owed.UNION_ARM_NOT_LIVE, _RULE)

    # A field declaration: a name not reserved (E1020), and a type no field rule
    # can refuse — a primitive or a String, not an array (E1112/E8024/E2054/E6003/
    # E1134/E2064 each concern a class, a `_cxx`, a STRUCT member or a shorthand).
    from compiler.analyze.iterator_diagnostics import holds_iterator, iterator_classes

    iterators = iterator_classes(program, context.dep_programs)
    for entry in node_index.nodes_of_kind("FieldDecl"):
        field = entry.node
        if not field.name.startswith("_"):
            vouch(program, field, owed.FIELD_NAME_FRESH, _RULE)
        resolved = _strip(declared.get(getattr(field.type, "nid", None)))
        if (
            resolved is not None
            and resolved.kind
            in (
                TypeKind.ARRAY,
                TypeKind.SSO_ARRAY,
                TypeKind.FIXED_ARRAY,
                TypeKind.NDARRAY,
                TypeKind.FIXED_NDARRAY,
            )
            and resolved.args
        ):
            resolved = resolved.args[0]  # an array, of any rank: judge its element
        # E2064 asks a CLASS's storage field to be INTERNAL or PRIVATE; a STRUCT is data.
        storage_ok = (
            type(entry.parent).__name__ != "ClassDecl"
            or not getattr(field.type, "is_storage", False)
            or field.is_internal
            or "PRIVATE" in (field.modifiers or [])
        )
        if (
            is_proven(resolved)
            and storage_ok
            and _field_type_legal(entry, field, resolved, iterators, holds_iterator)
        ):
            vouch(program, field, owed.FIELD_TYPE_LEGAL, _RULE)


# E1134: what a VALUE CLASS field may not hold (blittability_diagnostics).
_UNCOPYABLE = frozenset({"_cxxmutex", "_cxxcondvar", "opaque"})


def _field_type_legal(entry, field, resolved, iterators, holds_iterator) -> bool:
    """None of the field-type rules can refuse this field: a primitive, a type
    parameter or text anywhere; in a class, also an object — unless it is an
    iterator (E1112), a FormatArgument (E8024), a `_cxx` type (E2054), or a type no
    copy can keep inside a VALUE CLASS (E1134). A STRUCT member is a primitive,
    text, an enum or another STRUCT (E6003)."""
    owner = entry.parent
    plain = (
        resolved.kind in (TypeKind.PRIMITIVE, TypeKind.TYPE_PARAM)
        or getattr(resolved.decl, "name", "") in primitives.always_present_type_names()
    )
    if type(owner).__name__ == "StructDecl":
        return plain or resolved.kind in (TypeKind.ENUM, TypeKind.STRUCT)  # E6003
    # A UNION arm meets the field rules as a class field does; whether its arms can
    # be held at all is UNION_ARMS_HOLDABLE's question, not this one.
    if type(owner).__name__ not in ("ClassDecl", "UnionDecl"):
        return False
    name = getattr(resolved.decl, "name", "") or ""
    if holds_iterator(field.type, iterators) or name == "FormatArgument" or name.startswith("_cxx"):
        return False
    if (
        type(owner).__name__ == "ClassDecl"
        and owner.is_value_class
        and field.type.name in _UNCOPYABLE
    ):
        return False
    return plain or resolved.kind in (
        TypeKind.CLASS,
        TypeKind.INTERFACE,
        TypeKind.ENUM,
        TypeKind.STRUCT,
        TypeKind.VALUE_CLASS,
        TypeKind.FOREIGN_OPAQUE,
    )


def _chain_reachable(program, entry, tables, class_of, accessor) -> bool:
    """Every hop of `root.f.g = …` is a field the hop's type declares and the
    accessor may see. The root is a parameter or the method's one local of the name."""
    from compiler.analyze.resolve_names import _scope_of, resolve_operand
    from compiler.common.ces import CompilerInvariantError

    statement = entry.node
    method = next(
        (
            d
            for d in reversed(entry.declaration_chain)
            if type(d).__name__ in ("MethodDecl", "InitDecl")
        ),
        None,
    )
    if method is None:
        return False
    from compiler.analyze.ownership_proofs import _declarations_in

    roots = [p.type for p in (getattr(method, "params", None) or ()) if p.name == statement.name]
    roots += [d.type for d in _declarations_in(method) if d.name == statement.name]
    if type(method).__name__ == "MethodDecl":
        # A named result slot is a root too: `RETURNS (FormatSpec spec, …)`.
        if method.return_name == statement.name:
            roots.append(method.return_type)
        roots += [p.type for p in method.extra_returns if p.name == statement.name]
    if len(roots) != 1 or roots[0] is None:
        return False
    try:
        current = resolve_operand(program, roots[0], _scope_of(entry))
    except CompilerInvariantError:
        return False
    for name in statement.chain:
        current = _strip(current)
        if current is None or not is_proven(current) or current.kind in _ARRAYS:
            return False
        backing = (
            primitives.get(current.decl.name)
            if current.kind is TypeKind.PRIMITIVE and current.decl is not None
            else None
        )
        if current.kind is TypeKind.STRUCT:
            # A UNION is typed as a STRUCT; neither takes a visibility modifier.
            declaration = (
                (
                    tables.declaration("structs", current.decl.name, current.decl.module)
                    or tables.unions.get(current.decl.name)
                    or _nested_struct(accessor, current.decl.name)
                )
                if current.decl is not None
                else None
            )
            field = next(
                (f for f in (declaration.fields if declaration else ()) if f.name == name), None
            )
        elif current.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS) or (
            backing is not None and backing.backing_class
        ):
            # A primitive with a backing class (`opaque` → `PRIMITIVE Opaque`) holds that
            # block's fields, read inside the block that declares them.
            owner = (
                tables.lookup_class(backing.backing_class)
                if backing is not None and backing.backing_class
                else class_of(current)
            )
            field, holder = _find_field(owner, name, tables)
            if field is not None and not _visible(
                field.modifiers, field.is_internal, holder, accessor, tables
            ):
                return False
        else:
            return False
        if field is None:
            return False
        try:
            current = resolve_operand(program, field.type, ())
        except CompilerInvariantError:
            return False
    return True


def _struct_has_field(tables, resolved, name: str, reader=None) -> bool:
    """The receiver is a STRUCT (or a UNION, typed as one) this module can read, and
    declares field `name`. Neither takes a visibility modifier on its members. A
    class's own PRIVATE STRUCT is in no module table: it is read inside the class
    (`reader`) that declares it."""
    resolved = _strip(resolved)
    if not is_proven(resolved) or resolved.kind is not TypeKind.STRUCT or resolved.decl is None:
        return False
    declaration = (
        tables.declaration("structs", resolved.decl.name, resolved.decl.module)
        or tables.unions.get(resolved.decl.name)
        or _nested_struct(reader, resolved.decl.name)
    )
    return declaration is not None and any(f.name == name for f in declaration.fields)


def _self_chain(program, owner, write):
    """[(field, declaring class or None)] for each link of `.f.a.b`, or None where a
    link does not resolve. A STRUCT or UNION member's holder is None: neither takes
    a visibility modifier."""
    tables = getattr(program, "symbols", None)
    if owner is None or tables is None:
        return None
    field, holder = _find_field(owner, write.field, tables)
    if field is None:
        return None
    links = [(field, holder)]
    for name in write.chain:
        if not isinstance(name, str):
            return None  # an index in the chain: not a field link
        type_name = getattr(field.type, "name", None)
        if field.type.is_array or field.type.fixed_dims or not type_name:
            return None
        cls = tables.lookup_class(type_name)
        if cls is not None:
            field, holder = _find_field(cls, name, tables)
        else:
            record = tables.structs.get(type_name) or tables.unions.get(type_name)
            field = next((f for f in (record.fields if record else ()) if f.name == name), None)
            holder = None
        if field is None:
            return None
        links.append((field, holder))
    return links


def chained_self_field(program, owner, write):
    """The field a chained SELF write ends at, or None."""
    links = _self_chain(program, owner, write)
    return links[-1][0] if links else None


def _arm_not_owning(program, links) -> bool:
    """No link of the chain is an owning UNION arm (E6111)."""
    from compiler.analyze.union_diagnostics import _owning_arms

    tables = getattr(program, "symbols", None)
    owning = _owning_arms(program)
    for (parent, _h), (field, _h2) in zip(links, links[1:]):
        union = (
            tables.unions.get(getattr(parent.type, "name", None)) if tables is not None else None
        )
        if union is None:
            continue
        if union.name not in owning or field.name in owning[union.name]:
            return False  # a dependency's union, or an owning arm
    return True


def _in_cleanup(node_index, entry, owner) -> bool:
    """The statement sits in the class's CLEANUP block."""
    if owner is None or not owner.cleanup:
        return False
    child, parent = entry.node, entry.parent
    while parent is not None and parent is not owner:
        above = node_index.entry_of(parent)
        child, parent = parent, (above.parent if above is not None else None)
    return parent is owner and any(child is s for s in owner.cleanup)


def _find_field(owner, name: str, tables):
    """(the field `name`, the class declaring it) along `owner`'s EXTENDS line."""
    current = owner
    while current is not None:
        for field in current.fields:
            if field.name == name:
                return field, current
        current = parent_declaration(current, tables)
    return None, None


def _accessor(entry, tables):
    """The class a host function's body speaks for: a generic method lifted out of a
    dependency's class instance names that instance in `member_of`, so the body's
    visibility is the class's (templates/methods `_lift_to_host`)."""
    method = next(
        (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "MethodDecl"), None
    )
    owner = getattr(method, "member_of", None)
    return tables.lookup_class(owner) if isinstance(owner, str) and tables is not None else None


def _holder_of(method, tables):
    """The class whose METHODS list holds `method`, found by identity."""
    owner = getattr(method, "member_of", None)
    declaration = tables.lookup_class(owner) if isinstance(owner, str) else None
    if declaration is not None and any(m is method for m in declaration.methods):
        return declaration
    for declaration in tables.classes.values():
        if any(m is method for m in getattr(declaration, "methods", ()) or ()):
            return declaration
    # Two modules may declare the same class name (`Data::TextColumn` beside
    # `mda::TextColumn`); the bare table holds one, so search every module's own.
    for declaration in (
        (getattr(tables, "declarations_by_module", None) or {}).get("classes", {}).values()
    ):
        if any(m is method for m in getattr(declaration, "methods", ()) or ()):
            return declaration
    return None


def _nested_struct(cls, name: str):
    """`cls`'s own PRIVATE STRUCT `name` (I.K.i(a.ii)), which no module table holds."""
    return next(
        (
            d
            for d in (getattr(cls, "nested_decls", None) or [])
            if type(d).__name__ == "StructDecl" and d.name == name
        ),
        None,
    )


def _names_a_namespace(tables, head: str) -> bool:
    declaration = tables.lookup_class(head) if tables is not None else None
    return bool(declaration is not None and declaration.is_namespace)


def _hosted_by(accessor, holder) -> bool:
    """`accessor` is the host of `holder`'s generic-member instances, which carries
    its home's identity (`template_id = home:Owner`, templates/methods.host) so its
    code is read as the home's own."""
    template_id = getattr(accessor, "template_id", None)
    if not template_id or ":" not in template_id or getattr(accessor, "type_params", None):
        return False
    home, owner = template_id.split(":", 1)
    module = getattr(holder, "module_name", None)
    return owner == holder.name and (not module or module == home)


def _visible(modifiers, internal: bool, holder, accessor, tables) -> bool:
    """Public; PRIVATE from the declaring class; PROTECTED from it or a subclass;
    INTERNAL from a class this module declares. Anything else is not proven."""
    if "PRIVATE" in modifiers:
        return accessor is not None and (accessor is holder or _hosted_by(accessor, holder))
    if "PROTECTED" in modifiers:
        current = accessor
        while current is not None:
            if current is holder:
                return True
            current = parent_declaration(current, tables)
        return False
    if internal:
        return accessor is not None and tables.classes.get(holder.name) is holder
    return True
