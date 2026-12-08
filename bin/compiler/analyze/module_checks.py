# compiler/analyze/module_checks.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The module-level checks the analyzer runs as one pass (`analyze_module`): the residual
per-module validators — node-id uniqueness, unused PRIVATE nested types, the namespace checks —
and the statement walk. The old target-aware entry check (an executable needs `start()`) is
retired: the manifest names the entry class."""

from __future__ import annotations

import re
from dataclasses import fields as dc_fields
from dataclasses import is_dataclass

from compiler.common import ces
from compiler.analyze.analyzer import _analyze_stmts
from compiler.analyze.control_flow_scope import body_label, executable_bodies, index_for
from compiler.analyze.cross_module_diagnostics import _validate_namespaces
from compiler.analyze.support import _iter_field_accesses
from compiler.analyze.support import _iter_type_refs
from compiler.analyze.support import assert_nid_unique
from compiler.common.ast_nodes import FieldDecl
from compiler.common.ast_nodes import MethodDecl
from compiler.common.ast_nodes import Program
from compiler.common.ast_nodes import TypeRef
from compiler.common.ast_nodes import VarRef
from compiler.common.supertype_edges import class_interface_refs
from compiler.common.supertype_edges import parent_name as declared_parent_name


def analyze_module(
    program: Program,
    target: str,
    module_name: str = "",
    dep_programs: "dict[str, Program] | None" = None,
    kernel_surface=None,
    entry_class_name: "str | None" = None,
    index=None,
) -> None:
    """Does:    runs the module-level checks as one pass: nid uniqueness, the I.N
             namespace rules, unused PRIVATE members and nested types, and the statement walk
             (moves, locks, shadowing) over every executable body.
    When:    the analyzer pipeline's `analyze_module` check pass (pipeline_definition);
             tests/test_passes.py and tests/test_module_family_reach.py.
    Expects: program: the merged Program. target: "executable" or "shared_library";
             read only to label the nid check when module_name is "". module_name: the
             module being compiled, or "" in --single file mode. dep_programs: the
             dependencies' Programs by name, or None. kernel_surface: the staged kernel
             surface. entry_class_name: the manifest's entry class, or None; no longer
             read (see below). index: the node index, or None to build one.
    Returns: nothing.
    Mutates: the analyzer's active program and MODIFY method-name set (program + deps);
             program.modify_method_names, the same set, for the borrow prover's rule 3;
             the verdict ledger: ALIAS_TARGETS_EXIST, NO_KERNEL_SHADOW and
             DEPENDENCIES_DECLARED_AND_USED on the program, ALIAS_RESOLVES on each ALIAS
             that owes it.
    Fails:   with module_name "" the namespace checks and their vouches are skipped.
             W10050 is not reported when no CES engine is active.
    Errors:  AssertionError when two distinct nodes share an nid (assert_nid_unique): a
             compiler bug, never a user error. W10050 for each PRIVATE nested ENUM or
             STRUCT (a hoisted ENUM included) its class never references, and for each
             PRIVATE method, CONSTANT or field of a CLASS or NAMESPACE that nothing in it
             references (_unused_private_members). The
             namespace diagnostics of _validate_namespaces (E2107, E9040, E9026 among
             them, fatal, so the build fails) and the statement-walk diagnostics of
             _analyze_stmts.

    It is not target-aware: the check that an executable needs start() and a
    shared_library might not define one (E9015 / E9016 / E9046) is retired. The manifest
    is the only authority, so an executable names its entry class (E9032 / E9033) and
    `_validate_entry_class` judges that class (E9036 / E9037 / E9069). The bodies walked
    are every METHOD, INIT, extra INIT, CONVERSIONS operator and CLEANUP, read off the
    shared node index.
    """
    # The nid-uniqueness invariant, checked post-parse /
    # pre-emit over the local program + every dep program in this process.
    assert_nid_unique(
        [program, *(dep_programs.values() if dep_programs else ())], where=module_name or target
    )
    # The lock walker vouches RECEIVER_NOT_LOCKED through the program it judges.
    from compiler.analyze import analyzer as _lock_walker

    _lock_walker._active_program = program
    # Populate the MODIFY-method-name registry from `.ev`
    # declarations across the program AND its deps. The kernel's
    # collection MODIFY methods (append / popLast / clear / etc.) live
    # in `dep_programs` for downstream module builds, so the analyzer's
    # mutation-lock check needs to see them too.
    from compiler.analyze.analyzer import (
        _collect_modify_method_names,
        set_active_program,
        set_modify_method_names,
    )

    _modify_names = _collect_modify_method_names(program, dep_programs)
    set_modify_method_names(_modify_names)
    set_active_program(program)
    # The borrow prover's rule-3 mutation check consumes the
    # same metadata-derived MODIFY name-set (program + deps + kernel baseline)
    # instead of its own hand-maintained list.
    program.modify_method_names = _modify_names  # type: ignore[attr-defined]  # dynamic attach

    impl_names = {c.name for c in program.classes if class_interface_refs(c)}

    from compiler.analyze.acceptance.proof import vouch_module_rule

    # Namespace resolution, reserved names, leading-underscore checks.
    # Skipped when module_name is empty (e.g. in --single file mode).
    if module_name:
        _validate_namespaces(program, module_name, dep_programs, kernel_surface, index=index)
        # E2107 / E9040 / E9026 held (a failure fails the build).
        for claim_name in (
            "ALIAS_TARGETS_EXIST",
            "NO_KERNEL_SHADOW",
            "DEPENDENCIES_DECLARED_AND_USED",
        ):
            vouch_module_rule(program, claim_name, "namespaces")
        # Each ALIAS, as the declaration owes it: E2108 (ambiguous, fatal per file
        # before the merge) and E2107 (no such target, just above) both passed.
        _ledger = getattr(program, "verdict_ledger", None)
        if _ledger is not None:
            from compiler.analyze.acceptance.obligations import ALIAS_RESOLVES
            from compiler.analyze.acceptance.proof import vouch

            for alias in getattr(program, "aliases", None) or []:
                if _ledger.has_entry(alias) and _ledger.entry_of(alias).owes(ALIAS_RESOLVES.name):
                    vouch(program, alias, ALIAS_RESOLVES, "namespaces")

    # W10050 — PRIVATE nested ENUM / STRUCT declared inside a CLASS body
    # but never referenced anywhere in that class. Walks each class once,
    # gathering type-name references from method bodies, field types,
    # INIT / CLEANUP, and nested decls (so a nested STRUCT may reference
    # a nested ENUM and both are considered used).
    #
    # The same code covers a PRIVATE method, CONSTANT or field of a CLASS or
    # NAMESPACE that nothing in its declaration references.
    all_programs = [program, *(dep_programs.values() if dep_programs else ())]
    for c in program.classes:
        if ces._ces and not getattr(c, "is_archetype", False):
            for member in _unused_private_members(c, _inherited_method_names(c, all_programs)):
                ces._ces.report_warning(
                    10050,
                    getattr(member, "source_file", "")
                    or getattr(c, "source_file", "")
                    or getattr(program, "source_file", "")
                    or "",
                    getattr(member, "line", 0) or getattr(c, "line", 0) or 0,
                    0,
                    detail=f"`{member.name}` is never used",
                )
        # A nested ENUM the switch gate hoisted is still the class's (hoisted_enums);
        # its references were renamed with it, so the same test applies.
        nested = list(getattr(c, "nested_decls", []) or []) + list(
            getattr(c, "hoisted_enums", []) or []
        )
        if not nested:
            continue
        ref_names: set[str] = set()
        for tr in _iter_type_refs(c):
            if isinstance(tr.name, str):
                ref_names.add(tr.name)
        # Enum-member access (`Stage.BEGIN`) appears as FieldAccess(VarRef("Stage"), "BEGIN")
        # — the `Stage` doesn't ride along as a TypeRef. Walk FieldAccess
        # nodes and record the leading VarRef name.
        for fa in _iter_field_accesses(c):
            obj = getattr(fa, "obj", None)
            if isinstance(obj, VarRef) and isinstance(obj.name, str):
                ref_names.add(obj.name)
        for nd in nested:
            if nd.name not in ref_names and ces._ces:
                ln = getattr(nd, "line", 0) or getattr(c, "line", 0) or 0
                ces._ces.report_warning(
                    10050,
                    getattr(c, "source_file", "") or getattr(program, "source_file", "") or "",
                    ln,
                    0,
                )

    # Every executable body, read off the shared node index:
    # METHOD, INIT, extra INIT, CONVERSIONS operator and CLEANUP. The loop this
    # replaces walked `[c.init] + extra_inits + c.methods` — it had already
    # been corrected once for constructors (an INIT body is where a class most
    # naturally stores into its own fields) and still stopped at the operator
    # and CLEANUP doors. `executable_bodies` is the one list every migrated
    # pass shares, so the next body kind is added once, not per pass.
    #
    # A constructor and CLEANUP carry no return slots and a ConversionOp keeps
    # its single source parameter on `from_param`, hence the defensive reads.
    for method, cls, body in executable_bodies(
        index_for(program, index, getattr(program, "source_file", "") or "")
    ):
        field_names = {f.name for f in getattr(cls, "fields", None) or []}
        params = list(getattr(method, "params", None) or [])
        from_param = getattr(method, "from_param", None)
        if from_param is not None:
            params.append(from_param)
        if method is cls:
            params = []
        param_names = {p.name for p in params}
        rn = getattr(method, "return_name", None) if method is not cls else None
        if rn:
            param_names.add(rn)
        extra_returns = (getattr(method, "extra_returns", None) or []) if method is not cls else []
        for er in extra_returns:
            param_names.add(er.name)
        declared: dict[str, TypeRef] = {p.name: p.type for p in params}
        return_type = getattr(method, "return_type", None)
        if rn and return_type is not None:
            declared[rn] = return_type
        for er in extra_returns:
            declared[er.name] = er.type
        _analyze_stmts(
            body,
            field_names,
            declared,
            set(param_names),
            set(),
            impl_names,
            body_label(cls, method),
            source_file=getattr(cls, "source_file", ""),
        )


# An identifier inside any text the AST carries: a FOREIGN block's C++, a string literal.
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Attributes that never name a reference: where a node came from, and its prose.
_NON_REFERENCE_ATTRS = frozenset({"source_file", "doc_comment", "descriptors", "modifiers"})


def _inherited_method_names(decl, programs: list) -> frozenset:
    """Does:    names every method a declaration could be implementing or overriding: each method
             of every INTERFACE, and each method of a CLASS its EXTENDS names.
    When:    analyze_module, for _unused_private_members' override exemption.
    Expects: decl: a ClassDecl. programs: the program and its dependencies' Programs.
    Returns: the method names; empty when the declaration implements and extends nothing.
    Mutates: nothing.
    Fails:   never. A parent it cannot find adds nothing.
    Errors:  never.

    Deliberately wide: any interface's method counts, not only the ones the declaration
    names, so a name that might be inherited is never called unused.
    """
    parent = declared_parent_name(decl)
    if not parent and not class_interface_refs(decl):
        return frozenset()
    parent_name = parent.split("::")[-1].split("<")[0].split("[")[0] if parent else None
    names: set[str] = set()
    for prog in programs:
        for iface in getattr(prog, "interfaces", None) or []:
            names.update(m.name for m in getattr(iface, "methods", None) or [])
        if parent_name:
            for cls in getattr(prog, "classes", None) or []:
                if cls.name == parent_name:
                    names.update(m.name for m in getattr(cls, "methods", None) or [])
    return frozenset(names)


def _unused_private_members(decl, inherited_names: frozenset = frozenset()) -> list:
    """Does:    finds the PRIVATE methods, CONSTANTs and fields of a CLASS or NAMESPACE that
             nothing in the declaration references.
    When:    analyze_module, the W10050 loop, once per declaration.
    Expects: decl: a ClassDecl of any kind (a NAMESPACE is one). inherited_names: the method
             names the declaration may implement or override (_inherited_method_names).
    Returns: the unused MethodDecls and FieldDecls, in declaration order.
    Mutates: nothing.
    Fails:   never. Conservative by construction: every identifier anywhere in the declaration
             counts as a reference (a call on any receiver, a FieldAccess, a bare VarRef, an
             assignment target, a fixed-array dimension, a name inside FOREIGN text or a
             string), so a member is reported only when its name appears nowhere but in its
             own declaration.
    Errors:  never.

    Exempt: a method marked OVERRIDE or whose name is in inherited_names, and an operator
    method (its name is compiler-mangled, `__op_plus__`). INIT, CLEANUP and CONVERSIONS
    operators are not in `methods`, so they are never candidates.
    """
    candidates: list = [
        m
        for m in getattr(decl, "methods", None) or []
        if getattr(m, "is_private", False)
        and not getattr(m, "is_override", False)
        and m.name not in inherited_names
        and not m.name.startswith("__")
    ]
    candidates += [
        f
        for f in getattr(decl, "fields", None) or []
        if "PRIVATE" in (getattr(f, "modifiers", None) or [])
    ]
    if not candidates:
        return []
    used: set[str] = set()
    _collect_identifiers(decl, used, set())
    return [m for m in candidates if m.name not in used]


def _collect_identifiers(obj, out: set, seen: set) -> None:
    """Does:    gathers every identifier an AST value carries, at any depth, leaving out the
             declared name of each METHOD and field.
    When:    _unused_private_members.
    Expects: obj: any AST value. out: the set filled. seen: the ids of the nodes already walked.
    Returns: nothing.
    Mutates: out, with each identifier found; seen, with each dataclass node walked.
    Fails:   never. A node reached twice is walked once.
    Errors:  never.
    """
    if obj is None or isinstance(obj, (bool, int, float)):
        return
    if isinstance(obj, str):
        out.update(_IDENTIFIER.findall(obj))
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            _collect_identifiers(item, out, seen)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _collect_identifiers(k, out, seen)
            _collect_identifiers(v, out, seen)
        return
    if not is_dataclass(obj) or id(obj) in seen:
        return
    seen.add(id(obj))
    is_member_decl = isinstance(obj, (MethodDecl, FieldDecl))
    for f in dc_fields(obj):
        if f.name in _NON_REFERENCE_ATTRS or (is_member_decl and f.name == "name"):
            continue
        _collect_identifiers(getattr(obj, f.name), out, seen)
