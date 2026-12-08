# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/temporary_borrow_diagnostics.py — E3021
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.temporary_borrow_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Reject passing a TEMPORARY to a `REFERENCE` parameter whose borrow is
#   RETAINED past the call — the one shape in which the borrow ABI can dangle.
#
#   A borrow argument is normally safe even when it is a temporary: the callee
#   reads it during the call, and the temporary outlives the full expression.
#   That is what lets `insertCopy("d", CREATE DynamicString("v4"))` bridge
#   through `_ev_borrow_of`, whose `const T&` parameter extends the temporary's
#   lifetime across the call.
#
#   It is NOT safe when the callee STORES the borrow:
#
#       CLASS Ref {
#           PRIVATE REFERENCE Node target
#           INIT(REFERENCE Node t) { .target =@ t }     // RETAINS the borrow
#       }
#       Ref danger := CREATE Ref(CREATE Node(42))       // <- E3021
#
#   The temporary `Node` is destroyed at the end of that statement while
#   `danger.target` still points at it. Measured before this pass existed:
#   `danger->targetVal()` returned 0 instead of 42 — a silent wrong answer from
#   a dangling read, with no diagnostic and no crash. Memory-safety is the one
#   trait the constitution never trades (I.A), so this is an ERROR, not a
#   warning.
#
# ── How it decides ───────────────────────────────────────────────────────────
#   Two passes over the program:
#     1. RETAINING PARAMS — for every INIT / METHOD, a param is "retaining" when
#        its name is the SOURCE of a `=@` field-store (`.field =@ p`), whatever
#        its own mode. Recorded per (class, method, index).
#     2. CALL SITES — for every `CREATE C(args)` and `recv->m(args)`, an arg in a
#        retaining position that is a TEMPORARY (a `CREATE` expression or a call
#        result — anything with no name to outlive the statement) fires E3021.
#
#   A NAMED argument is always accepted here: proving that a named place
#   outlives the holder is the reference checker's job, not this pass's.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common.ces import file_of
from compiler.common import retention as _retention
from compiler.analyze.control_flow_scope import index_for, iter_statements, owned
from compiler.common.ast_nodes import (
    ArrayLit,
    BinaryExpr,
    ConvertExpr,
    CreateExpr,
    DuplicateExpr,
    MethodCallExpr,
    SelfAssignStmt,
    StringLit,
    VarRef,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _refbind_source_names(method):
    """Does:    yields every name that is the SOURCE of a self-field `=@` (`.field =@ p`) in a
             member's body: the AST half of the retention rule.
    When:    _retaining_indices and _retaining_param_names.
    Expects: method: an INIT or METHOD declaration, or anything with an optional `body`.
    Returns: a generator of names, one per such store, in statement order; nothing for no body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Node access only; the decision is `compiler.common.retention`'s (see that module on why the two
    are split).
    """
    for st in iter_statements(getattr(method, "body", None)):
        if isinstance(st, SelfAssignStmt) and getattr(st, "op", "=") == "=@":
            src = getattr(st, "expr", None)
            if isinstance(src, VarRef):
                yield src.name


def _retaining_param_names(method) -> set:
    """Does:    names the parameters whose borrow a member STORES into a field via `=@`.
    When:    no caller in the compiler or its tests; _retaining_indices is the form the pass uses.
    Expects: method: an INIT or METHOD declaration.
    Returns: the set of retained parameter names; empty when none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    NO LONGER gated on the param carrying the `REFERENCE` keyword. That gate was a NAME standing in
    for a SHAPE and it missed 13 of the 16 retaining positions in the tree — `ArrayIterator.INIT(T[]
    source)` stores `.source =@ source` from a plain param, so E3021 could not see `CREATE
    ArrayIterator(<temporary>)` at all. The `REFERENCE` keyword sits on the FIELD; `=@` is what
    retains.
    """
    return set(
        _retention.retaining_names(
            [p.name for p in (getattr(method, "params", None) or [])], _refbind_source_names(method)
        )
    )


def _retaining_indices(method) -> set:
    """Does:    lists the positions of the parameters a member retains, by the same rule as
             _retaining_param_names.
    When:    diagnose_temporary_borrows, pass 1, for every INIT, extra INIT and METHOD.
    Expects: method: an INIT or METHOD declaration.
    Returns: the set of retained parameter indices (0-based); empty when none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return set(
        _retention.retaining_indices(
            [p.name for p in (getattr(method, "params", None) or [])], _refbind_source_names(method)
        )
    )


def _is_temporary(e, returns_a_reference=None) -> bool:
    """Does:    tests whether an argument has no name to outlive its statement.
    When:    diagnose_temporary_borrows's check_call, for each argument in a retaining position.
    Expects: e: an argument expression. returns_a_reference: a predicate on a MethodCallExpr, True
             when its callee is declared `RETURNS REFERENCE` or `RETURNS MUTABLE REFERENCE`, or
             None.
    Returns: True for a CREATE, a method-call result that is not a REFERENCE, a string or array
             literal, an operator result, a conversion or a DUPLICATE; False for a named place (a
             VarRef, a field read, SELF), a call returning a REFERENCE from a receiver that is not
             itself a temporary (a REFERENCE into storage another object owns, which outlives the
             statement and whose lifetime the reference walk judges), and anything else.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The literal and built-value cases were missing: `CREATE View("lit")` into a retaining `REFERENCE
    String` stored the address of a String destroyed at the end of the statement — a
    heap-use-after-free under ASan, with no diagnostic.
    """
    # A returned REFERENCE outlives its statement only when what it refers to does: the
    # receiver must itself be a named place, not a temporary (`make()->cell()` refers into
    # a temporary).
    if (
        isinstance(e, MethodCallExpr)
        and returns_a_reference is not None
        and returns_a_reference(e)
        and not _is_temporary(getattr(e, "obj", None), returns_a_reference)
    ):
        return False
    return isinstance(
        e, (CreateExpr, MethodCallExpr, StringLit, ArrayLit, BinaryExpr, ConvertExpr, DuplicateExpr)
    )


def _reference_returner(program, tables, index):
    """Does:    builds the predicate that tells whether a call returns a REFERENCE.
    When:    diagnose_temporary_borrows (the E3021 pass), once, before pass 2.
    Expects: program: the analyzed Program. tables: its SymbolTables. index: the node index.
    Returns: a function of a MethodCallExpr: True when its receiver's resolved type is a class
             (seen through one REFERENCE) whose method of that name, on the class or an
             ancestor, is declared `RETURNS REFERENCE` or `RETURNS MUTABLE REFERENCE`.
    Mutates: may resolve and cache the program's expression types.
    Fails:   the function answers False for a call with no receiver, a receiver whose type is
             unknown or not a class, or a method it cannot find: the call then stays a
             temporary, the stricter reading.
    Errors:  never.
    """
    from compiler.analyze.resolve_names import ensure_expression_types_resolved, resolved_of
    from compiler.common.resolved_type import TypeKind
    from compiler.common.supertype_edges import parent_declaration

    types = ensure_expression_types_resolved(program, index)

    def returns_a_reference(call) -> bool:
        """Does:    tells whether one call's callee returns a REFERENCE or MUTABLE REFERENCE.
        When:    _is_temporary, for a MethodCallExpr argument.
        Expects: call: a MethodCallExpr.
        Returns: True when the callee resolved through its receiver's class is so declared.
        Mutates: nothing.
        Fails:   returns False when the callee cannot be resolved.
        Errors:  never.
        """
        obj = getattr(call, "obj", None)
        t = resolved_of(types, obj) if obj is not None else None
        if t is not None and t.kind is TypeKind.REFERENCE and t.args:
            t = t.args[0]
        if t is None or t.kind not in (TypeKind.CLASS, TypeKind.VALUE_CLASS) or t.decl is None:
            return False
        decl = tables.lookup_class(t.decl.name)
        seen = 0
        while decl is not None and seen < 32:
            seen += 1
            for m in getattr(decl, "methods", None) or []:
                if m.name == call.method:
                    return bool(
                        getattr(m, "returns_is_reference", False)
                        or getattr(m, "returns_is_mutable_reference", False)
                    )
            decl = parent_declaration(decl, tables)
        return False

    return returns_a_reference


def _chosen_init_indices(entries, resolved):
    """Does:    picks the retaining indices of the INIT a CREATE binds to.
    When:    diagnose_temporary_borrows's check_call, for a CREATE of a class with a retaining INIT.
    Expects: entries: the class's [(param types, indices)], one per INIT. resolved: the analyzer's
             overload decision (`CreateExpr.resolved_init_params`: the decl's own TypeRef objects,
             or equal copies), or None.
    Returns: the chosen INIT's indices, the INIT whose param types equal `resolved` (a TypeRef
             carries its source position, so two INITs never compare equal); when undecided (None,
             or no INIT matches — an instantiation's copied decl), the union over every INIT, the
             conservative answer.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Keyed by the chosen INIT because a position can retain in one constructor and copy in another:
    `FormatArgument(REFERENCE String)` stores its argument while `FormatArgument(int32)` copies it,
    and the union refused `CREATE FormatArgument(tmpInt())`.
    """
    if resolved is not None:
        for types, idxs in entries:
            if len(types) == len(resolved) and all(a == b for a, b in zip(types, resolved)):
                return idxs
    out: set = set()
    for _types, idxs in entries:
        out |= idxs
    return out


def diagnose_temporary_borrows(program: "Program", ctx=None, index=None) -> None:
    """Does:    rejects a temporary passed where the callee RETAINS the borrow, the one shape in
             which the borrow ABI can dangle.
    When:    the analyzer pipeline, through the pass pipeline_definition registers with
             ctx.node_index.
    Expects: program: the analyzed Program, with `symbols`. ctx: the pass context, unused here.
             index: the node index, or None to build one through index_for.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing without symbol tables or when no INIT or METHOD retains a parameter. A
             named argument is always accepted: proving a named place outlives its holder is the
             reference checker's job.
    Errors:  E3021 for the first temporary in a retaining position of a CREATE or a method call; it
             is fatal, so the build fails. With no CES engine, a ValueError.

    Pass 1 records the retaining positions of every class this program declares or its symbol tables
    hold. Pass 2 reads every CREATE and call in every executable body off the node index; a method
    call is matched by method NAME alone, against every class's retaining method.
    """
    tables = getattr(program, "symbols", None)
    if tables is None:
        return

    # ── pass 1: which (class, method, index) positions retain a borrow ───────
    init_ret: dict = {}  # class name -> [(param types, {param index})], one per INIT
    meth_ret: dict = {}  # (class name, method name) -> {param index}
    classes = list(getattr(program, "classes", None) or [])
    for _cname, cdecl in (getattr(tables, "classes", None) or {}).items():
        if cdecl not in classes:
            classes.append(cdecl)
    for c in classes:
        inits = [c.init] if getattr(c, "init", None) is not None else []
        inits += list(getattr(c, "extra_inits", None) or [])
        entries = [
            (
                tuple(getattr(p, "type", None) for p in (getattr(ii, "params", None) or [])),
                _retaining_indices(ii),
            )
            for ii in inits
        ]
        if any(idxs for _t, idxs in entries):
            init_ret[c.name] = entries
        for m in getattr(c, "methods", None) or []:
            idxs = _retaining_indices(m)
            if idxs:
                meth_ret[(c.name, m.name)] = idxs

    if not init_ret and not meth_ret:
        return  # nothing can dangle

    # ── pass 2: call sites ───────────────────────────────────────────────────
    def fire(line, source_file, detail, node=None):
        """Does:    reports one temporary in a retaining position.
        When:    check_call, at each offending argument.
        Expects: line: the call's line. source_file: a fallback file, or "". detail: the per-site
                 message. node: the CREATE or call to span, or None.
        Returns: never, when it reports.
        Mutates: nothing.
        Fails:   never returns.
        Errors:  E3021 through CES, located in the node's own file; it is fatal, so the build fails.
                 With no CES engine, a ValueError carrying detail.
        """
        if ces._ces:
            # Both callers hold the offending expression; it is the temporary
            # being retained, and therefore the subject.
            ces._ces.report_fatal(
                3021,
                (file_of(node) if node is not None else "") or source_file or "",
                line,
                (getattr(node, "col", 0) or 0) if node is not None else 0,
                detail=detail,
                at=node,
            )
        else:
            raise ValueError(f"E3021: {detail}")

    def check_call(e):
        """Does:    checks one CREATE or method call for a temporary in a retaining position.
        When:    diagnose_temporary_borrows, for each CREATE and MethodCallExpr the node index holds
                 in an executable body.
        Expects: e: a CreateExpr or MethodCallExpr.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing for a CREATE built inside its format call's expression (`format_arg`):
                 the borrow outlives the call.
        Errors:  E3021 through fire, fatal, at the first offending argument.
        """
        if isinstance(e, CreateExpr) and e.format_arg:
            return  # built inside its format call's expression: the borrow outlives the call
        if isinstance(e, CreateExpr):
            entries = init_ret.get(e.qualified_class_name)
            idxs = (
                _chosen_init_indices(entries, getattr(e, "resolved_init_params", None))
                if entries
                else None
            )
            if idxs:
                for i, a in enumerate(getattr(e, "args", None) or []):
                    if i in idxs and _is_temporary(a, returns_ref):
                        fire(
                            getattr(e, "line", 0),
                            "",
                            f"`CREATE {e.qualified_class_name}` stores parameter #{i + 1} "
                            f"as a REFERENCE, but the argument is a temporary "
                            f"that is destroyed at the end of this statement — "
                            f"the stored reference would dangle",
                            node=e,
                        )
        if isinstance(e, MethodCallExpr):
            for key, idxs in meth_ret.items():
                if key[1] != getattr(e, "method", None):
                    continue
                for i, a in enumerate(getattr(e, "args", None) or []):
                    if i in idxs and _is_temporary(a, returns_ref):
                        fire(
                            getattr(e, "line", 0),
                            "",
                            f"`{key[0]}->{key[1]}` stores parameter #{i + 1} as a "
                            f"REFERENCE, but the argument is a temporary that is "
                            f"destroyed at the end of this statement — the stored "
                            f"reference would dangle",
                            node=e,
                        )

    # Every CREATE and call in every executable body — METHOD, INIT, extra INIT,
    # CONVERSIONS operator, CLEANUP, and the lambdas inside them — read off the
    # node index. The walk this replaces started from INITs and METHODs, read five
    # statement fields and followed a hand-listed set of expression fields, so a
    # call in an operator, in CLEANUP, under an index or in a lambda was never
    # seen.
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    returns_ref = _reference_returner(program, tables, index)
    for entry, _owner, _cls in owned(index, ("CreateExpr", "MethodCallExpr")):
        check_call(entry.node)
