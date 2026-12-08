# compiler/analyze/object_shape_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Declaration shapes, proven.

Each claim here is a fact about a declaration's own shape — a SINGLETON with no
data field, a NAMESPACE of constants, fields that are never declared twice — and
the declaration carries all of it. So the proof reads the declaration whole and
vouches when the shape holds; the rule that refuses a broken shape still fails
the build, and a shape that reaches past this module (a parent declared in a
dependency) stays owed.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import vouch
from compiler.common.supertype_edges import interface_names, parent_declaration, parent_name

_RULE = "object_shape_proofs"


def prove_object_shapes(program, context) -> None:
    """Does:    vouches for every class, enum, INIT, method and SELF whose declaration shape holds.
    When:    the analyzer pipeline's `object_shape_proofs` pass (pipeline_definition);
             tests/test_object_shape_proofs.py.
    Expects: program: the analyzed Program, its verdict ledger open. context: the analysis context,
             carrying `node_index`, `dep_programs` and `module_name`.
    Returns: nothing.
    Mutates: the verdict ledger: ITERATOR_SHAPE, FIELDS_UNIQUE, SINGLETON_SHAPE, NAMESPACE_SHAPE and
             HIDDEN_SHAPE (ClassDecl); SUPER_CALLED_WHEN_REQUIRED (an INIT of a class with no
             EXTENDS that calls no SUPER); ABSTRACT_PLACEMENT and, with no supertype declaring the
             name and no OVERRIDE, the four override claims (MethodDecl); ENUM_WELLFORMED
             (EnumDecl); SELF_IN_INSTANCE_CONTEXT (SelfRef).
    Fails:   leaves a claim owed when the shape does not hold, or reaches past this module (a parent
             the tables do not hold).
    Errors:  none of its own; the ledger's CompilerInvariantError propagates on a misuse (a compiler
             bug).

    The kernel's state singleton — INTERNAL, of ENVZN, every field PRIVATE — is
    held to rule (d) alone: it proves SINGLETON_SHAPE with no EXTENDS.
    """
    node_index = context.node_index
    classes = {entry.node.name: entry.node for entry in node_index.nodes_of_kind("ClassDecl")}
    from compiler.analyze.iterator_diagnostics import iterator_classes

    iterators = iterator_classes(program, context.dep_programs)
    for entry in node_index.nodes_of_kind("ClassDecl"):
        declaration = entry.node
        if declaration.name not in iterators:
            # ITERATOR_SHAPE is an iterator class's claim (E1113 / E1112); a class
            # that implements no iterator interface has none to keep.
            vouch(program, declaration, owed.ITERATOR_SHAPE, _RULE)
        if _fields_unique(declaration, getattr(program, "symbols", None) or classes):
            vouch(program, declaration, owed.FIELDS_UNIQUE, _RULE)
        data_fields = [f for f in declaration.fields if not f.is_constant]
        modifies = any(m.is_modify for m in declaration.methods)
        if (
            declaration.is_singleton
            and not data_fields
            and not modifies
            and declaration.init is None
            and not declaration.extra_inits
        ):
            vouch(program, declaration, owed.SINGLETON_SHAPE, _RULE)
        elif declaration.is_singleton and _kernel_state_singleton(declaration, context):
            # The kernel's state singleton: INTERNAL, of ENVZN,
            # every field PRIVATE, so it is held to rule (d) alone — no EXTENDS.
            from compiler.common.supertype_edges import class_parent_ref

            if class_parent_ref(declaration) is None:
                vouch(program, declaration, owed.SINGLETON_SHAPE, _RULE)
        if declaration.is_namespace and not data_fields and not modifies:
            vouch(program, declaration, owed.NAMESPACE_SHAPE, _RULE)
        if declaration.is_hidden and (
            interface_names(declaration) or _extends_abstract(declaration, classes)
        ):
            vouch(program, declaration, owed.HIDDEN_SHAPE, _RULE)
        tables = getattr(program, "symbols", None)
        _prove_standalone_class(program, declaration, classes)
        # A class with no EXTENDS whose INITs call no SUPER(): there is no parent INIT
        # to call first (E6011) or to fit (E6098).
        if parent_name(declaration) is None:
            for init in [declaration.init, *(getattr(declaration, "extra_inits", None) or [])]:
                if init is not None and not _calls_super(init):
                    vouch(program, init, owed.SUPER_CALLED_WHEN_REQUIRED, _RULE)
        inherited = _supertype_method_names(declaration, tables)
        for method in declaration.methods:
            if not method.is_abstract or declaration.is_abstract:
                vouch(program, method, owed.ABSTRACT_PLACEMENT, _RULE)
            # Nothing to match: no supertype declares the name, and no OVERRIDE.
            if inherited is not None and method.name not in inherited and not method.is_override:
                for claim in (
                    owed.OVERRIDE_SIGNATURE_MATCHES,
                    owed.SLOT_MODIFY_MATCHES,
                    owed.SLOT_ACCESS_KEPT,
                    owed.OVERRIDE_KEYWORD_FITS,
                ):
                    vouch(program, method, claim, _RULE)
    for entry in node_index.nodes_of_kind("EnumDecl"):
        cases = list(entry.node.cases)
        if len(set(cases)) == len(cases) and not any(c.startswith("_") for c in cases):
            vouch(program, entry.node, owed.ENUM_WELLFORMED, _RULE)
    from compiler.analyze.acceptance.obligations import inside_concurrent_body

    for entry in node_index.nodes_of_kind("SelfRef"):
        # E4101 is the rule behind the claim, and it fires only in a CONCURRENT body.
        if _in_instance_context(entry) or not inside_concurrent_body(entry):
            vouch(program, entry.node, owed.SELF_IN_INSTANCE_CONTEXT, _RULE)


def _fields_unique(declaration, classes) -> bool:
    """Does:    tells whether no field is named twice in the class, nor again along its EXTENDS
             line.
    When:    prove_object_shapes, judging FIELDS_UNIQUE.
    Expects: declaration: a ClassDecl. classes: the symbol tables, so a parent another module
             declares is read too, or this module's classes by name when there are none.
    Returns: True when every field name is unique along the line.
    Mutates: nothing.
    Fails:   returns False when a parent cannot be found, which leaves the claim owed.
    Errors:  never.
    """
    names = [f.name for f in declaration.fields]
    if len(set(names)) != len(names):
        return False
    seen, current = set(names), declaration
    while _declares_parent(current):
        base = parent_declaration(current, classes)
        if base is None:
            return False
        if seen & {f.name for f in base.fields}:
            return False
        current = base
    return True


def _declares_parent(declaration) -> bool:
    """Does:    tells whether a declaration names an EXTENDS parent.
    When:    _fields_unique, walking the EXTENDS line.
    Expects: declaration: a ClassDecl.
    Returns: True when parent_name finds one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return parent_name(declaration) is not None


def _extends_abstract(declaration, classes) -> bool:
    """Does:    tells whether a class's parent is an ABSTRACT class.
    When:    prove_object_shapes, judging HIDDEN_SHAPE.
    Expects: declaration: a ClassDecl. classes: this module's classes by name.
    Returns: True when the parent resolves and is abstract.
    Mutates: nothing.
    Fails:   returns False when there is no parent or it cannot be found.
    Errors:  never.
    """
    base = parent_declaration(declaration, classes)
    return base is not None and bool(base.is_abstract)


def _in_instance_context(entry) -> bool:
    """Does:    tells whether a SELF sits inside an INIT or a method of a class that has instances.
    When:    prove_object_shapes, judging SELF_IN_INSTANCE_CONTEXT.
    Expects: entry: the SelfRef's node index entry.
    Returns: True when the nearest enclosing ClassDecl is not a NAMESPACE and a MethodDecl or
             InitDecl encloses the SELF.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    chain = entry.declaration_chain
    owner = next((d for d in reversed(chain) if type(d).__name__ == "ClassDecl"), None)
    member = any(type(d).__name__ in ("MethodDecl", "InitDecl") for d in chain)
    return owner is not None and member and not owner.is_namespace


def _supertype_method_names(declaration, tables) -> "set[str] | None":
    """Does:    collects every method name a supertype declares: the EXTENDS line and every
             interface it and they name, transitively.
    When:    prove_object_shapes, before judging the override claims.
    Expects: declaration: a ClassDecl. tables: the symbol tables, or None.
    Returns: the set of names, not counting the class's own methods; None when tables is None or a
             parent or interface cannot be read.
    Mutates: nothing.
    Fails:   returns None when a supertype cannot be read, which leaves the override claims owed.
    Errors:  never.
    """
    from compiler.common.supertype_edges import interface_names

    if tables is None:
        return None
    names: set = set()
    seen: set = set()
    pending = [declaration]
    while pending:
        current = pending.pop()
        if current.nid in seen:
            continue
        seen.add(current.nid)
        if current is not declaration:
            names |= {m.name for m in (getattr(current, "methods", None) or [])}
        for interface in interface_names(current):
            found = tables.lookup_interface(interface)
            if found is None:
                return None
            pending.append(found)
        if type(current).__name__ == "ClassDecl" and parent_name(current) is not None:
            parent = parent_declaration(current, tables)
            if parent is None:
                return None
            pending.append(parent)
    return names


def _calls_super(init) -> bool:
    """Does:    tells whether an INIT's body holds a SUPER call anywhere.
    When:    prove_object_shapes, for a class with no EXTENDS.
    Expects: init: an InitDecl.
    Returns: True when any node in the body has `Super` in its class name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    stack = [getattr(init, "body", None)]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(item)
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            if "Super" in type(item).__name__:
                return True
            stack.extend(getattr(item, f.name, None) for f in dataclasses.fields(item))
    return False


def _prove_standalone_class(program, declaration, classes) -> None:
    """Does:    vouches ITERATOR_SHAPE for a class that EXTENDS nothing and IMPLEMENTS nothing, when
             its entry owes it.
    When:    prove_object_shapes, for each class.
    Expects: program: the Program. declaration: a ClassDecl the ledger opened. classes: unused.
    Returns: nothing.
    Mutates: the verdict ledger: one ITERATOR_SHAPE discharge.
    Fails:   does nothing for a class with a parent or an interface, or when no ledger is open.
    Errors:  none of its own; the ledger's CompilerInvariantError propagates on a misuse (a compiler
             bug).

    Such a class's inheritance rules have no edge to judge — except the ones that look at the
    class from the other side (E1102/E1132/E6007: a SINGLETON, VALUE or FINAL class someone EXTENDS)
    or at the class alone (E6075 an ABSTRACT generic; E6073 an ABSTRACT class with no ABSTRACT
    METHOD). It implements no interface, so the completeness rules (E6020/E7010/E6094/E6006/E6097)
    and the iterator shape (E1113/E1112) do not apply; and with no `clone` method and no Cloneable,
    none of the clone rules can fire. INHERITANCE_LEGAL, INTERFACES_COMPLETE and CLONE_CONSISTENT
    are split per rule, and each rule vouches its own claim, so
    only the iterator shape is vouched here.
    """
    if parent_name(declaration) is not None or interface_names(declaration):
        return
    # INHERITANCE_LEGAL / INTERFACES_COMPLETE are split per rule; each rule vouches
    # its own claim, standalone classes included.
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is not None and ledger.entry_of(declaration).owes(owed.ITERATOR_SHAPE.name):
        vouch(program, declaration, owed.ITERATOR_SHAPE, _RULE)
    # CLONE_CONSISTENT was split per rule; each rule vouches its own.


def prove_interface_signatures(program, context) -> None:
    """Does:    derives INTERFACE_SIGNATURE_LEGAL per interface method: every type its signature
             writes has proven its own claims (resolved, visible, legal shape and placement).
    When:    the analyzer pipeline's `interface_signature_proofs` pass, after every TypeRef proof.
    Expects: program: the analyzed Program. context: the analysis context, carrying `node_index`.
    Returns: nothing.
    Mutates: the verdict ledger: one discharge per MethodSig whose every TypeRef has an entry with
             nothing outstanding.
    Fails:   does nothing when no ledger is open; skips a signature that does not owe the claim or
             has a type still owing something.
    Errors:  none of its own; the ledger's CompilerInvariantError propagates on a misuse (a compiler
             bug).

    The signature rules (E7031, the multi-return and pipe-return shapes) are fatal and have already
    run. MethodSig is not a declaration kind of the node index, so its types are found by walking
    it, not by their chain.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    import dataclasses

    for entry in context.node_index.nodes_of_kind("MethodSig"):
        signature = entry.node
        if not (
            ledger.has_entry(signature)
            and ledger.entry_of(signature).owes(owed.INTERFACE_SIGNATURE_LEGAL.name)
        ):
            continue
        # Every TypeRef the signature writes (MethodSig is not a declaration kind of
        # the node index, so its types are found by walking it, not by their chain).
        types, stack = [], [getattr(signature, f.name) for f in dataclasses.fields(signature)]
        while stack:
            item = stack.pop()
            if isinstance(item, (list, tuple)):
                stack.extend(item)
            elif dataclasses.is_dataclass(item) and not isinstance(item, type):
                if type(item).__name__ == "TypeRef":
                    types.append(item)
                stack.extend(getattr(item, f.name) for f in dataclasses.fields(item))
        if all(ledger.has_entry(t) and not ledger.entry_of(t).outstanding for t in types):
            vouch(program, signature, owed.INTERFACE_SIGNATURE_LEGAL, _RULE)


def prove_super_calls(program, context) -> None:
    """Does:    derives SUPER_CALLED_WHEN_REQUIRED per INIT of a class that EXTENDS one.
    When:    the analyzer pipeline's `super_call_proofs` pass, after both rules it rests on.
    Expects: program: the analyzed Program, carrying `symbols`. context: the analysis context,
             carrying `node_index`.
    Returns: nothing.
    Mutates: the verdict ledger: one discharge per INIT whose parent resolves, which begins with
             SUPER when every parent INIT takes arguments (E6011), and whose every SUPER picked one
             parent INIT that fits (SUPER_INIT_RESOLVED, E6098).
    Fails:   does nothing with no ledger or no symbol tables; skips an INIT that does not owe the
             claim, whose parent does not resolve, or that fails either condition.
    Errors:  none of its own; the ledger's CompilerInvariantError propagates on a misuse (a compiler
             bug).
    """
    ledger = getattr(program, "verdict_ledger", None)
    tables = getattr(program, "symbols", None)
    if ledger is None or tables is None:
        return
    super_entries = context.node_index.nodes_of_kind("SuperInitStmt")
    for entry in context.node_index.nodes_of_kind("InitDecl"):
        init = entry.node
        if not (
            ledger.has_entry(init)
            and ledger.entry_of(init).owes(owed.SUPER_CALLED_WHEN_REQUIRED.name)
        ):
            continue
        cls = next(
            (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
        )
        parent = parent_declaration(cls, tables) if cls is not None else None
        if parent is None:
            continue
        parent_inits = [i for i in [parent.init, *(parent.extra_inits or [])] if i is not None]
        must_call = bool(parent_inits) and all(i.params for i in parent_inits)
        body = init.body or []
        if must_call and not (body and type(body[0]).__name__ == "SuperInitStmt"):
            continue
        supers = [
            e.node
            for e in super_entries
            if next(
                (d for d in reversed(e.declaration_chain) if type(d).__name__ == "InitDecl"), None
            )
            is init
        ]
        if all(
            ledger.has_entry(sup) and "SUPER_INIT_RESOLVED" not in ledger.entry_of(sup).outstanding
            for sup in supers
        ):
            vouch(program, init, owed.SUPER_CALLED_WHEN_REQUIRED, _RULE)


def _kernel_state_singleton(declaration, context) -> bool:
    """Does:    tells whether a SINGLETON is the kernel's state singleton.
    When:    prove_object_shapes, for a SINGLETON that fails the plain shape.
    Expects: declaration: a ClassDecl. context: the analysis context, carrying `module_name` or not.
    Returns: singleton_diagnostics.kernel_state_singleton's answer.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.analyze.singleton_diagnostics import kernel_state_singleton

    return kernel_state_singleton(declaration, getattr(context, "module_name", "") or "")
