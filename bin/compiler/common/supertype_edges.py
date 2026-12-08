# ────────────────────────────────────────────────────────────────────────────
# compiler/common/supertype_edges.py — the reader of a declaration's EXTENDS /
# IMPLEMENTS edges, from the parser's structured refs.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Phase 8 of 11 of the compiler stage restructure, step 5. Every ClassDecl carries
# its supertype edges twice: as strings (`extends`, `implements`) and as TypeRefs
# (`extends_ref`, `implements_refs`); an InterfaceDecl carries `extends` and
# `extends_refs`. The strings fuse what the refs keep apart — a templated parent is
# `Holder<T>`, a qualified one `columns::IColumn` — so an edge minted from a string
# named no declared type and carried no module (1,508 of them corpus-wide,
# experiment W4-5). The universe, the analyzer's hierarchy and the IR builder read
# the edges through this module instead.
#
# No string fallback. W4-5 measured zero declarations whose string edge lacked a
# matching ref, so a missing ref is a compiler defect: it is raised, naming the
# declaration and its place, rather than answered from the string.
#
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from compiler.common.ces import CompilerInvariantError

if TYPE_CHECKING:
    from compiler.common.ast_nodes import ClassDecl, InterfaceDecl, TypeRef


# A type's identity in the analyzer (Phase 8 of 11, step 6b): its bare name and the
# module that declares it, or None when no module is known (an unresolved or
# forward-declared name). It replaces the joined `ns::Name` spelling as a key.
TypeKey = tuple[str, "str | None"]


def _missing_reference(declaration, edge_kind: str, edges: list) -> CompilerInvariantError:
    """Does:    builds the error for a declaration whose string edges have no matching
             structured refs.
    When:    class_parent_ref, class_interface_refs and interface_parent_refs, which raise it.
    Expects: declaration: the ClassDecl or InterfaceDecl. edge_kind: "EXTENDS" or
             "IMPLEMENTS". edges: the edges as the strings spell them.
    Returns: a CompilerInvariantError naming the declaration's kind and name, its `file:line`
             (`<unknown>:0` when neither was recorded), the clause and its edges. It is
             returned, not raised.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    where = f"{getattr(declaration, 'source_file', '') or '<unknown>'}:{getattr(declaration, 'line', 0)}"
    return CompilerInvariantError(
        f"{type(declaration).__name__} `{declaration.name}` at {where} records "
        f"`{edge_kind} {', '.join(edges)}` without a matching structured ref; every "
        f"supertype edge is read from its ref, so the parser or a rewriter that "
        f"produced this declaration dropped one"
    )


def _usable(reference) -> bool:
    """Does:    tests whether an edge can be read from a ref: present, and naming something.
    When:    class_parent_ref, class_interface_refs and interface_parent_refs.
    Expects: reference: a TypeRef, or None.
    Returns: True when `reference` is not None and its `name` is non-empty.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return reference is not None and bool(getattr(reference, "name", None))


def class_parent_ref(declaration: "ClassDecl") -> "TypeRef | None":
    """Does:    reads the class's EXTENDS parent as the parser's structured ref.
    When:    parent_name, parent_key and parent_refs; kernel_inventory.inventory_from_program;
             oop_diagnostics, expr_typing, receiver_diagnostics, object_shape_proofs,
             driver/headers_writer and build_ir (builder, indexers).
    Expects: declaration: a ClassDecl, read through getattr.
    Returns: its `extends_ref`.
    Mutates: nothing.
    Fails:   answers None when the class declares no parent.
    Errors:  CompilerInvariantError when the `extends` string records a parent the ref does
             not: a compiler bug (the parser or a rewriter dropped the ref), never a user error.
    """
    parent = getattr(declaration, "extends", None)
    if not parent:
        return None
    reference = getattr(declaration, "extends_ref", None)
    if not _usable(reference):
        raise _missing_reference(declaration, "EXTENDS", [parent])
    return reference


def class_interface_refs(declaration: "ClassDecl") -> "list[TypeRef]":
    """Does:    reads the class's IMPLEMENTS interfaces as structured refs, in declaration
             order.
    When:    supertype_interface_refs; driver/headers_writer, receiver_diagnostics,
             type_resolution, type_hierarchy, dict_key_diagnostics, entry_options and build_ir
             (builder, indexers).
    Expects: declaration: a ClassDecl, read through getattr.
    Returns: a new list of its `implements_refs`; empty when it implements nothing.
    Mutates: nothing.
    Fails:   never quietly; a mismatch is raised.
    Errors:  CompilerInvariantError when the strings name interfaces the refs do not match one
             for one (a count differs, or a ref names nothing): a compiler bug, never a user
             error.
    """
    interfaces = list(getattr(declaration, "implements", None) or [])
    if not interfaces:
        return []
    references = list(getattr(declaration, "implements_refs", None) or [])
    if len(references) != len(interfaces) or not all(_usable(r) for r in references):
        raise _missing_reference(declaration, "IMPLEMENTS", interfaces)
    return references


def interface_parent_refs(declaration: "InterfaceDecl") -> "list[TypeRef]":
    """Does:    reads the interface's EXTENDS parents as structured refs, in declaration
             order.
    When:    parent_refs and supertype_interface_refs; type_hierarchy.parent_interfaces,
             receiver_diagnostics._iface_extends_closure, iterator_diagnostics,
             dict_key_diagnostics, param_mutation_diagnostics, driver/headers_writer and build_ir
             (builder, indexers).
    Expects: declaration: an InterfaceDecl, read through getattr. Its `extends` may still be a
             single string, from a declaration built before the field became a list.
    Returns: a new list of its `extends_refs`; empty when it extends nothing. Empty parent
             strings are dropped before counting.
    Mutates: nothing.
    Fails:   never quietly; a mismatch is raised.
    Errors:  CompilerInvariantError when the strings name parents the refs do not match one for
             one: a compiler bug, never a user error.
    """
    parents = getattr(declaration, "extends", None) or []
    if isinstance(parents, str):  # a declaration built before the field became a list
        parents = [parents]
    parents = [parent for parent in parents if parent]
    if not parents:
        return []
    references = list(getattr(declaration, "extends_refs", None) or [])
    if len(references) != len(parents) or not all(_usable(r) for r in references):
        raise _missing_reference(declaration, "EXTENDS", parents)
    return references


def qualified_edge_name(reference: "TypeRef") -> str:
    """Does:    spells an edge as the analyzer hierarchy does.
    When:    kernel_inventory.inventory_from_program, for each supertype; receiver_diagnostics,
             build_ir/indexers, dict_key_diagnostics, iterator_diagnostics, oop_diagnostics,
             value_class_diagnostics and cxx_emit/kernel_headers.
    Expects: reference: a TypeRef with a name.
    Returns: the instance's own key when RETARGET pointed the ref at a template instance
             (`origin` set), else `namespace::name` when the ref is qualified, else the bare
             name. Type arguments are never part of it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(reference, "origin", None) is not None:
        return reference.name
    namespace = getattr(reference, "namespace", None)
    return f"{namespace}::{reference.name}" if namespace else reference.name


# ── Phase 8 of 11, step 6a: the readers every other module uses ──────────────
# Step 6a moved every remaining reader of the fused strings onto the refs; these
# are the shared shapes those readers needed, one definition each.


def render_edge(reference: "TypeRef", brackets: str = "<>") -> str:
    """Does:    renders an edge ref as text, every argument rendered the same way at every
             depth.
    When:    driver/headers_writer (`.headers`), support._iter_class_name_refs,
             receiver_diagnostics, value_class_diagnostics, singleton_diagnostics,
             oop_diagnostics._render_ref, expr_diagnostics._resolve_super_init and
             templates/substitute._edge_str; itself, for each argument.
    Expects: reference: a TypeRef. brackets: the opening and closing characters, "<>" by
             default or "[]".
    Returns: by default the parser's fused spelling (`decl_method._consume_parent_generic_args`),
             `ns::Base<arg, arg>`; with `brackets="[]"` the ENVZN spelling a diagnostic quotes,
             `ns::Base[arg, arg]`. A ref RETARGET pointed at an instance has no namespace and no
             arguments, so it renders as its instance name.
    Mutates: nothing.
    Fails:   never.
    Errors:  IndexError when `brackets` has fewer than two characters: a compiler bug, never a
             user error.

    The one renderer for diagnostics, `.headers` and messages.
    """
    opening, closing = brackets[0], brackets[1]
    namespace = getattr(reference, "namespace", None)
    head = f"{namespace}::{reference.name}" if namespace else reference.name
    params = getattr(reference, "params", None) or ()
    if not params:
        return head
    return f"{head}{opening}{', '.join(render_edge(param, brackets) for param in params)}{closing}"


def parent_name(declaration: "ClassDecl") -> str | None:
    """Does:    names the class's EXTENDS parent, bare: no namespace, no arguments.
    When:    object_shape_proofs, method_sig_diagnostics, multi_return_diagnostics,
             receiver_diagnostics._lookup, expr_diagnostics._class_exposes_iterator,
             recovery_diagnostics._extends_error and verify/loan_flow.
    Expects: declaration: a ClassDecl.
    Returns: the parent ref's name. An instance ref keeps its instance name, which is its
             whole key.
    Mutates: nothing.
    Fails:   answers None when the class declares no parent.
    Errors:  none of its own; class_parent_ref's CompilerInvariantError propagates.
    """
    reference = class_parent_ref(declaration)
    return reference.name if reference is not None else None


def interface_names(declaration: "ClassDecl | InterfaceDecl") -> list[str]:
    """Does:    names the interfaces a declaration names as supertypes, bare, in declaration
             order: a class's IMPLEMENTS, an interface's EXTENDS.
    When:    expr_diagnostics, value_class_diagnostics, template_qualifier_diagnostics,
             oop_diagnostics, object_shape_proofs, clone_diagnostics, iterator_diagnostics,
             entry_options, symbols.all_declared_names and type_resolution.
    Expects: declaration: a ClassDecl or InterfaceDecl.
    Returns: the refs' names. An instance ref keeps its instance name.
    Mutates: nothing.
    Fails:   answers an empty list for a declaration of any other kind.
    Errors:  none of its own; the readers' CompilerInvariantError propagates.
    """
    return [reference.name for reference in supertype_interface_refs(declaration)]


def supertype_interface_refs(declaration: "ClassDecl | InterfaceDecl") -> "list[TypeRef]":
    """Does:    reads the interface edges of either declaration kind: a class's IMPLEMENTS
             refs, an interface's EXTENDS refs.
    When:    interface_names; kernel_inventory.inventory_from_program;
             entry_point_diagnostics._validate_entry_class.
    Expects: declaration: a ClassDecl or InterfaceDecl.
    Returns: the refs, in declaration order.
    Mutates: nothing.
    Fails:   answers an empty list for a declaration of any other kind.
    Errors:  none of its own; the readers' CompilerInvariantError propagates.
    """
    from compiler.common.ast_nodes import ClassDecl, InterfaceDecl

    if isinstance(declaration, ClassDecl):
        return class_interface_refs(declaration)
    if isinstance(declaration, InterfaceDecl):
        return interface_parent_refs(declaration)
    return []


def parent_refs(declaration: "ClassDecl | InterfaceDecl") -> "list[TypeRef]":
    """Does:    reads the EXTENDS edges of either declaration kind: an interface's one or more
             parents (I.K.ii(a)), a class's one or none.
    When:    expr_typing, symbols.names_cloneable, support.collect,
             receiver_diagnostics._extends_targets, oop_diagnostics._supertype_refs,
             cxx_restriction_diagnostics, symbol_json and build_ir/type_inference.
    Expects: declaration: a ClassDecl or InterfaceDecl; any other declaration is read as a
             class.
    Returns: the refs, in declaration order.
    Mutates: nothing.
    Fails:   answers an empty list when there is no parent, which is every declaration of
             another kind (a STRUCT, a UNION) that carries no `extends`.
    Errors:  none of its own; the readers' CompilerInvariantError propagates.
    """
    from compiler.common.ast_nodes import InterfaceDecl

    if isinstance(declaration, InterfaceDecl):
        return interface_parent_refs(declaration)
    parent = class_parent_ref(declaration)
    return [parent] if parent is not None else []


def edge_table_key(declaration, reference: "TypeRef", tables) -> TypeKey:
    """Does:    names the `(name, module)` key an edge ref points at, by the analyzer hierarchy's
             rule, which is the universe's (`supertype_edge_id`).
    When:    parent_key; type_hierarchy._edge_key, symbols.names_cloneable, type_resolution,
             pipe_caller_diagnostics and param_mutation_diagnostics.
    Expects: declaration: the declaration that carries the edge; its `nid` finds its declaring
             module. reference: the edge's TypeRef. tables: the SymbolTables, or anything whose
             `declared_in`, `module_of_declaration` and `names_declared_by_module` are read
             through getattr, a missing one read as empty.
    Returns: an instance ref names the instance, a qualified ref the module its namespace
             names, an unqualified ref its declaring module's declaration first (a dependency
             naming its own `IColumn` inside a build that declares another).
    Mutates: nothing.
    Fails:   answers a module of None when the tables carry no declaring-module facts and
             `declared_in` does not know the name.
    Errors:  none of its own; an error in supertype_edge_id propagates.

    Before Phase 8 step 6b this returned a joined `ns::Name` table key.
    """
    # Imported here: type_resolution imports this module at its top.
    from compiler.common.type_resolution import supertype_edge_id

    declared_in = getattr(tables, "declared_in", None) or {}
    module_of_declaration = getattr(tables, "module_of_declaration", None) or {}
    node_id: int | None = getattr(declaration, "nid", None)  # every AST declaration has one
    declaring_module = module_of_declaration.get(node_id) if node_id is not None else None
    edge = supertype_edge_id(
        reference,
        declaring_module,
        declared_in,
        getattr(tables, "names_declared_by_module", None) or {},
    )
    return (edge.name, edge.module)


def parent_key(declaration: "ClassDecl", tables) -> "TypeKey | None":
    """Does:    names the `(name, module)` key of the class's EXTENDS parent
             (`edge_table_key`), for walkers that carry the chain as keys and resolve each
             through `SymbolTables.lookup_class`.
    When:    parent_declaration; receiver_diagnostics (_field_owner, _method_owner,
             _is_class_or_subclass, ...), immutable_class_diagnostics, symbols,
             recovery_diagnostics, multi_return_diagnostics and move_rhs_diagnostics.
    Expects: declaration: a ClassDecl. tables: as edge_table_key expects.
    Returns: the key.
    Mutates: nothing.
    Fails:   answers None when the class declares no parent.
    Errors:  none of its own; class_parent_ref's CompilerInvariantError propagates.
    """
    reference = class_parent_ref(declaration)
    return edge_table_key(declaration, reference, tables) if reference is not None else None


def parent_declaration(declaration: "ClassDecl", tables) -> "ClassDecl | None":
    """Does:    finds the ClassDecl the class EXTENDS.
    When:    object_shape_proofs, expr_typing, oop_diagnostics, expr_diagnostics,
             access_proofs, auto_codec, move_analysis and evir/build_ir/auto_clone.
    Expects: declaration: a ClassDecl. tables: the SymbolTables (resolved by `lookup_class` on
             the key), a BareNameTable (resolved by `declared_by`, by module unless
             `declared_in` maps the bare name to the parent's module), or a plain name ->
             ClassDecl mapping
             (resolved by the parent's bare name).
    Returns: the parent's declaration.
    Mutates: nothing.
    Fails:   answers None when the class declares no parent or the parent is not a class
             `tables` holds.
    Errors:  none of its own; class_parent_ref's CompilerInvariantError propagates.
    """
    key = parent_key(declaration, tables)
    if key is None:
        return None
    if isinstance(tables, Mapping) and not hasattr(tables, "declared_by"):
        return tables.get(key[0])
    if hasattr(tables, "declared_by"):
        # A bare-name table handed in place of the SymbolTables.
        declared_in = getattr(tables.owner, "declared_in", None) or {}
        module = None if declared_in.get(key[0]) == key[1] else key[1]
        return tables.declared_by(key[0], module)
    return tables.lookup_class(key)


def display_key(key: "str | TypeKey", tables) -> str:
    """Does:    spells a key for a message, or for a walker that compares spellings.
    When:    receiver_diagnostics (_check_internal, _field_owner, _method_owner, ...) and
             type_hierarchy.display_name.
    Expects: key: a `(name, module)` TypeKey, or a bare string. tables: anything whose
             `declared_in` is read through getattr.
    Returns: a string key unchanged, as it is already its own spelling; the bare name when
             the module is None or the bare name reaches it; else `module::name`, a
             dependency's type a local one shadows.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    That is exactly the spelling the retired joined table keys carried, so text built from it
    is unchanged.
    """
    if not isinstance(key, tuple):
        return key
    name, module = key
    declared_in = getattr(tables, "declared_in", None) or {}
    if module is None or declared_in.get(name) == module:
        return name
    return f"{module}::{name}"
