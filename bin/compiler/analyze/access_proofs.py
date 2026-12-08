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
    """Does:    looks through a REFERENCE type to the type it refers to.
    When:    throughout prove_access and its helpers (_chain_reachable,
             _struct_has_field), before reading a receiver's or a field's kind.
    Expects: resolved: a ResolvedType, or None.
    Returns: the referent (the first type argument) of a REFERENCE that carries one;
             otherwise `resolved` unchanged, None included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if resolved is not None and resolved.kind is TypeKind.REFERENCE and resolved.args:
        return resolved.args[0]
    return resolved


def prove_access(program, context) -> None:
    """Does:    vouches for every name, field, call and CREATE whose rule's positive
             condition holds, read off facts the analyzer has already settled.
    When:    the analyzer pipeline's `access_proofs` pass (pipeline_definition, check ·
             object-oriented, after object_shape_proofs); tests/test_access_proofs.
    Expects: program: the analyzed Program, carrying its symbol tables, verdict ledger,
             resolved expression types, resolved declared types and call resolutions.
             context: the pass context, for its `node_index` and `dep_programs`.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch: NAME_IS_VALUE, FIELD_RESOLVED,
             NAMESPACE_SEPARATOR, FIELD_VISIBLE, CALL_RECEIVER_IS_VALUE, CALL_ARROW_FORM,
             CALL_VISIBLE, CREATE_TARGET_RESOLVED, VALUE_CLASS_NOT_BEHIND_INTERFACE,
             TARGET_FIELD_EXISTS, TYPE_NOT_HIDDEN, MODIFY_CONTEXT,
             FIELD_EXISTS_AND_VISIBLE, UNION_ARM_NOT_LIVE, FIELD_NAME_FRESH and
             FIELD_TYPE_LEGAL, each for the node it holds of.
    Fails:   does nothing when the program has no symbol tables; a claim whose condition
             is not proven, or whose class this module cannot look up, stays owed for
             the rule behind it to judge.
    Errors:  none of its own; it reports no diagnostic. An exception raised by a resolver
             or by iterator_classes propagates.
    """
    node_index = context.node_index
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    type_names = tables.type_name_varrefs

    def class_of(resolved):
        """Does:    finds the class declaration a proven class type names.
        When:    prove_access: field reads, CREATE targets and names_no_hidden; handed to
                 _chain_reachable for each class hop.
        Expects: resolved: a ResolvedType, or None; a REFERENCE is looked through.
        Returns: the ClassDecl the symbol tables hold under the type's `(name, module)`.
        Mutates: nothing.
        Fails:   returns None when the type is unproven, not a CLASS or VALUE CLASS, carries no
                 declaration, or names a class the tables do not hold.
        Errors:  never.
        """
        resolved = _strip(resolved)
        if (
            not is_proven(resolved)
            or resolved.kind not in (TypeKind.CLASS, TypeKind.VALUE_CLASS)
            or resolved.decl is None
        ):
            return None
        return tables.lookup_class((resolved.decl.name, resolved.decl.module))

    def enclosing_class(entry):
        """Does:    finds the innermost class a node is declared inside.
        When:    prove_access, as the accessor a visibility check reads from, and as the owner
                 of a SELF write.
        Expects: entry: an IndexedNode.
        Returns: the nearest ClassDecl in the entry's declaration chain.
        Mutates: nothing.
        Fails:   returns None when no class encloses the node.
        Errors:  never.
        """
        return next(
            (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
        )

    def is_value(expr) -> bool:
        """Does:    tests whether a receiver or name denotes a value, not a type.
        When:    prove_access's call loop, for CALL_RECEIVER_IS_VALUE and CALL_ARROW_FORM.
        Expects: expr: a call's receiver expression, or None.
        Returns: True for None (no receiver), SELF, and SUPER (`__super__`: SELF's own parent
                 part, a value, I.K.vi); False for a name the symbol tables record as naming a
                 type; otherwise True exactly when the expression's type is proven.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if expr is None or type(expr).__name__ == "SelfRef":
            return True
        if type(expr).__name__ == "VarRef" and expr.name == "__super__":
            return True  # SUPER: SELF's own parent part, a value (I.K.vi)
        if type(expr).__name__ == "VarRef" and getattr(expr, "nid", None) in type_names:
            return False
        return is_proven(proven_type(program, expr))

    def singleton_or_namespace(expr) -> bool:
        """Does:    tests whether a receiver is a type name E6093 admits: a SINGLETON or a
                 NAMESPACE.
        When:    prove_access's call loop, for CALL_RECEIVER_IS_VALUE and CALL_ARROW_FORM.
        Expects: expr: a call's receiver expression, or None.
        Returns: True for a bare name whose class, looked up by name, is a SINGLETON or a
                 NAMESPACE; False for anything else.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if type(expr).__name__ != "VarRef":
            return False
        declaration = tables.lookup_class(expr.name)
        return bool(
            declaration is not None and (declaration.is_singleton or declaration.is_namespace)
        )

    def namespace_named(expr) -> bool:
        """Does:    tests whether a receiver is a name, used as a type name, that names a
                 NAMESPACE.
        When:    prove_access's call loop, deciding the call form CALL_ARROW_FORM asks for
                 (`.` on a NAMESPACE, `->` elsewhere).
        Expects: expr: a call's receiver expression, or None.
        Returns: True for a name the symbol tables record as naming a type whose class is a
                 NAMESPACE; False for anything else.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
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
        """Does:    tests whether a written type names no HIDDEN class: every class it names,
                 its type arguments' included, is found and is not HIDDEN (E1131).
        When:    prove_access's TypeRef loop, for TYPE_NOT_HIDDEN; it recurses into each type
                 argument.
        Expects: resolved: a ResolvedType, or None.
        Returns: True when the type is proven and every CLASS or VALUE CLASS in it resolves to
                 a declaration that is not HIDDEN.
        Mutates: nothing.
        Fails:   returns False for an unproven type and for a class this module cannot look up.
        Errors:  never.
        """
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
    """Does:    tests whether no field-type rule can refuse a field.
    When:    prove_access's FieldDecl loop, for FIELD_TYPE_LEGAL.
    Expects: entry: the field's IndexedNode (its parent is the declaring CLASS, UNION or
             STRUCT). field: the FieldDecl. resolved: its proven type, an array already
             replaced by its element. iterators: the iterator type names
             (iterator_classes). holds_iterator: iterator_diagnostics' test of a written
             type against them.
    Returns: in a STRUCT, True for a primitive, a type parameter, text, an enum or another
             STRUCT (E6003). In a CLASS or UNION, the same plus a class, interface, VALUE
             CLASS or FOREIGN opaque type, except an iterator (E1112), a FormatArgument
             (E8024), a `_cxx` type (E2054), and in a VALUE CLASS a type no copy can keep
             (`_cxxmutex`, `_cxxcondvar`, `opaque`: E1134). False in any other declaration.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A UNION arm meets the field rules as a class field does; whether its arms can be held
    at all is UNION_ARMS_HOLDABLE's question, not this one.
    """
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
    """Does:    tests whether every hop of `root.f.g = …` is a field the hop's type
             declares and the accessor may see.
    When:    prove_access's AssignStmt loop, for TARGET_FIELD_EXISTS on a statement with
             a chain.
    Expects: program: the analyzed Program. entry: the AssignStmt's IndexedNode. tables:
             the symbol tables. class_of: prove_access's class lookup. accessor: the class
             the statement is written in, or None.
    Returns: True when the root resolves and every hop is a field of a class or STRUCT
             (or of a primitive's backing class), each class field visible from
             `accessor`. The root is a parameter, a local of the method, or a named result
             slot (`RETURNS (FormatSpec spec, …)`), and must be the only one of its name.
    Mutates: nothing.
    Fails:   returns False outside a METHOD or INIT, when the root is not exactly one
             declaration with a written type, when a type does not resolve (the resolver's
             CompilerInvariantError is caught), and at a hop that is unproven, an array,
             another kind of type, a missing field or a field the accessor may not see.
    Errors:  never.
    """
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
    """Does:    tests whether a receiver is a STRUCT (or a UNION, typed as one) this module
             can read, and declares a field of the name.
    When:    prove_access's field reads, for FIELD_VISIBLE: neither a STRUCT nor a UNION
             takes a visibility modifier on its members.
    Expects: tables: the symbol tables. resolved: the receiver's type, or None; a REFERENCE
             is looked through. name: the field read. reader: the class the read is
             written in, or None.
    Returns: True when the declaration is found, as the module's STRUCT, a UNION by name,
             or `reader`'s own PRIVATE STRUCT (in no module table), and it declares `name`.
    Mutates: nothing.
    Fails:   returns False for an unproven or non-STRUCT type, one with no declaration, or
             a STRUCT no table or reader holds.
    Errors:  never.
    """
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
    """Does:    resolves each link of a chained SELF write `.f.a.b` to its field.
    When:    prove_access's SELF-write loop, for FIELD_EXISTS_AND_VISIBLE and
             UNION_ARM_NOT_LIVE; chained_self_field.
    Expects: program: the analyzed Program. owner: the class the write is in, or None.
             write: the SelfAssignStmt.
    Returns: `[(field, declaring class or None), ...]`, the first link found along the
             owner's EXTENDS line. A STRUCT or UNION member's holder is None: neither takes
             a visibility modifier.
    Mutates: nothing.
    Fails:   returns None when there is no owner or symbol table, at an index in the
             chain, at a link typed as an array or with no type name, and at a field its
             class, STRUCT or UNION does not declare.
    Errors:  never.
    """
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
    """Does:    finds the field a chained SELF write ends at.
    When:    ownership_proofs.prove_field_ownership, judging a chained SELF write.
    Expects: program: the analyzed Program. owner: the class the write is in, or None.
             write: the SelfAssignStmt.
    Returns: the last link's FieldDecl.
    Mutates: nothing.
    Fails:   returns None when _self_chain does not resolve the chain.
    Errors:  never.
    """
    links = _self_chain(program, owner, write)
    return links[-1][0] if links else None


def _arm_not_owning(program, links) -> bool:
    """Does:    tests that no link of a SELF-write chain is an owning UNION arm (E6111).
    When:    prove_access's SELF-write loop, for UNION_ARM_NOT_LIVE.
    Expects: program: the analyzed Program. links: _self_chain's result.
    Returns: True when no link goes through a UNION arm, or every UNION arm it goes through
             is a non-owning arm of a UNION this program declares.
    Mutates: nothing.
    Fails:   returns False for a link through a dependency's UNION or an owning arm.
    Errors:  never.
    """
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
    """Does:    tests whether a statement sits in its class's CLEANUP block.
    When:    prove_access's SELF-write loop, for MODIFY_CONTEXT on a write in no METHOD or
             INIT.
    Expects: node_index: the NodeIndex. entry: the statement's IndexedNode. owner: the
             enclosing class, or None.
    Returns: True when climbing from the statement reaches `owner` through one of the
             statements of its CLEANUP block.
    Mutates: nothing.
    Fails:   returns False when there is no owner, the owner has no CLEANUP, or the climb
             does not reach the owner.
    Errors:  never.
    """
    if owner is None or not owner.cleanup:
        return False
    child, parent = entry.node, entry.parent
    while parent is not None and parent is not owner:
        above = node_index.entry_of(parent)
        child, parent = parent, (above.parent if above is not None else None)
    return parent is owner and any(child is s for s in owner.cleanup)


def _find_field(owner, name: str, tables):
    """Does:    finds a field along a class's EXTENDS line, the class first.
    When:    prove_access's field reads and SELF writes; _chain_reachable; _self_chain.
    Expects: owner: a ClassDecl, or None. name: the field name. tables: the symbol tables,
             for each parent's lookup.
    Returns: `(field, the class declaring it)` for the first match.
    Mutates: nothing.
    Fails:   returns `(None, None)` when there is no owner or no class on the line declares
             the name.
    Errors:  none of its own; parent_declaration's CompilerInvariantError propagates.
    """
    current = owner
    while current is not None:
        for field in current.fields:
            if field.name == name:
                return field, current
        current = parent_declaration(current, tables)
    return None, None


def _accessor(entry, tables):
    """Does:    finds the class a host function's body speaks for: a generic method lifted
             out of a dependency's class instance names that instance in `member_of`, so
             the body's visibility is the class's (templates/methods `_lift_to_host`).
    When:    prove_access's field reads, ahead of the enclosing class as the accessor.
    Expects: entry: the read's IndexedNode. tables: the symbol tables, or None.
    Returns: the ClassDecl the innermost enclosing METHOD's `member_of` names.
    Mutates: nothing.
    Fails:   returns None with no enclosing METHOD, no `member_of` string, no tables, or a
             name the tables do not hold.
    Errors:  never.
    """
    method = next(
        (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "MethodDecl"), None
    )
    owner = getattr(method, "member_of", None)
    return tables.lookup_class(owner) if isinstance(owner, str) and tables is not None else None


def _holder_of(method, tables):
    """Does:    finds the class whose METHODS list holds a method, by identity.
    When:    prove_access's call loop, for CALL_VISIBLE on a call to a MethodDecl.
    Expects: method: the MethodDecl. tables: the symbol tables.
    Returns: the ClassDecl, tried in order: the class `member_of` names, every class in the
             bare table, then every module's own classes (two modules may declare the same
             name, `Data::TextColumn` beside `mda::TextColumn`, and the bare table holds
             one).
    Mutates: nothing.
    Fails:   returns None when no class holds the method.
    Errors:  never.
    """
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
    """Does:    finds a class's own PRIVATE STRUCT of a name (I.K.i(a.ii)), which no
             module table holds.
    When:    _chain_reachable and _struct_has_field, after the module tables miss.
    Expects: cls: a ClassDecl, or None. name: the STRUCT's name.
    Returns: the first StructDecl of that name among the class's nested declarations.
    Mutates: nothing.
    Fails:   returns None when `cls` is None or declares no such STRUCT.
    Errors:  never.
    """
    return next(
        (
            d
            for d in (getattr(cls, "nested_decls", None) or [])
            if type(d).__name__ == "StructDecl" and d.name == name
        ),
        None,
    )


def _names_a_namespace(tables, head: str) -> bool:
    """Does:    tests whether the name before `::` names a NAMESPACE.
    When:    prove_access's field reads, for NAMESPACE_SEPARATOR: only a NAMESPACE named
             before `::` is E1109's (`Data::Agg.SUM` qualifies by module).
    Expects: tables: the symbol tables, or None. head: the qualifier.
    Returns: True when the class the name looks up is a NAMESPACE.
    Mutates: nothing.
    Fails:   returns False with no tables, or when no class or a non-NAMESPACE answers.
    Errors:  never.
    """
    declaration = tables.lookup_class(head) if tables is not None else None
    return bool(declaration is not None and declaration.is_namespace)


def _hosted_by(accessor, holder) -> bool:
    """Does:    tests whether a class is the host of another class's generic-member
             instances, which carries its home's identity (`template_id = home:Owner`,
             templates/methods.host) so its code is read as the home's own.
    When:    _visible, for a PRIVATE member read from a class other than its holder.
    Expects: accessor: the reading class. holder: the class declaring the member.
    Returns: True when the accessor has no type parameters, its `template_id` reads
             `home:Owner` with Owner the holder's name, and the holder's module is unset or
             is `home`.
    Mutates: nothing.
    Fails:   returns False when the accessor carries no such `template_id`.
    Errors:  never.
    """
    template_id = getattr(accessor, "template_id", None)
    if not template_id or ":" not in template_id or getattr(accessor, "type_params", None):
        return False
    home, owner = template_id.split(":", 1)
    module = getattr(holder, "module_name", None)
    return owner == holder.name and (not module or module == home)


def _visible(modifiers, internal: bool, holder, accessor, tables) -> bool:
    """Does:    tests whether a member is visible from the accessing class.
    When:    prove_access (field reads, `Class.CONSTANT`, a primitive's backing fields,
             method calls, SELF writes) and _chain_reachable.
    Expects: modifiers: the member's modifier words (`PRIVATE`, `PROTECTED`). internal:
             whether it is INTERNAL. holder: the class declaring it. accessor: the class
             the reading code speaks for, or None. tables: the symbol tables.
    Returns: True for PRIVATE read from the holder or its host (_hosted_by); PROTECTED from
             the holder or a class EXTENDing it; INTERNAL when there is an accessor and the
             holder is the class this module's table holds under its name; otherwise
             (public) True.
    Mutates: nothing.
    Fails:   returns False where none of these holds: the member stays unproven.
    Errors:  none of its own; parent_declaration's CompilerInvariantError propagates.
    """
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
