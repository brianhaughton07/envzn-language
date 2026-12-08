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
#        it is an explicit `REFERENCE` param AND its name is the SOURCE of a
#        `=@` field-store (`.field =@ p`). Recorded per (class, method, index).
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


# DEAD-CANDIDATE 2026-10-08 — replaced by control_flow_scope.iter_statements
# (Phase 7 of 11, step 11): it read `then_body`, `clauses`, `arms`, `handlers` and
# `recovers`, which no node has, so a `.field =@ param` inside an IF, MATCH or
# RECOVER arm was not seen as retaining. Remove after a clean full-suite run.
# def _iter_stmts(body):
#     """Every statement in `body`, recursing into whatever nested bodies a
#     statement carries (IF arms, loops, MATCH arms, TRY/RECOVER)."""
#     for s in body or []:
#         yield s
#         for attr in ("body", "then_body", "else_body", "finally_body"):
#             yield from _iter_stmts(getattr(s, attr, None))
#         for coll in ("clauses", "arms", "handlers", "recovers"):
#             for sub in (getattr(s, coll, None) or []):
#                 yield from _iter_stmts(getattr(sub, "body", None))


def _refbind_source_names(method):
    """Every name appearing as the SOURCE of a self-field `=@` in this body — the
    AST half of the retention rule. Node access only; the decision is
    `compiler.common.retention`'s (see that module on why the two are split)."""
    for st in iter_statements(getattr(method, "body", None)):
        if isinstance(st, SelfAssignStmt) and getattr(st, "op", "=") == "=@":
            src = getattr(st, "expr", None)
            if isinstance(src, VarRef):
                yield src.name


def _retaining_param_names(method) -> set:
    """Names of this method's params whose borrow is STORED into a field via `=@`.

    NO LONGER gated on the param carrying the `REFERENCE` keyword. That gate was
    a NAME standing in for a SHAPE and it missed 13 of the 16 retaining positions
    in the tree — `ArrayIterator.INIT(T[] source)` stores `.source =@ source` from
    a plain param, so E3021 could not see `CREATE ArrayIterator(<temporary>)` at
    all. The `REFERENCE` keyword sits on the FIELD; `=@` is what retains. (gh #191)
    """
    return set(
        _retention.retaining_names(
            [p.name for p in (getattr(method, "params", None) or [])], _refbind_source_names(method)
        )
    )


def _retaining_indices(method) -> set:
    return set(
        _retention.retaining_indices(
            [p.name for p in (getattr(method, "params", None) or [])], _refbind_source_names(method)
        )
    )


def _is_temporary(e) -> bool:
    """An argument with no name to outlive the statement: a freshly constructed
    object, a call result, or a value the statement itself builds — a string or
    array literal, an operator result, a conversion, a DUPLICATE. A `VarRef` /
    field read / SELF is a named place and is deliberately NOT treated as a
    temporary here.

    The literal and built-value cases were missing: `CREATE View("lit")` into a
    retaining `REFERENCE String` stored the address of a String destroyed at the
    end of the statement — a heap-use-after-free under ASan, with no diagnostic."""
    return isinstance(
        e, (CreateExpr, MethodCallExpr, StringLit, ArrayLit, BinaryExpr, ConvertExpr, DuplicateExpr)
    )


def _chosen_init_indices(entries, resolved):
    """The retaining indices of the INIT this CREATE binds to. `entries` is the
    class's `[(param types, indices)]`, one per INIT; `resolved` is the analyzer's
    overload decision (`CreateExpr.resolved_init_params`, the decl's own TypeRef
    objects, or equal copies). An INIT is the chosen one when its param types equal
    those — a TypeRef carries its source position, so two INITs never compare equal.
    Undecided (None, or no INIT matches — an instantiation's copied decl) falls
    back to the union over every INIT, the conservative answer.

    Keyed by the chosen INIT because a position can retain in one constructor and
    copy in another: `FormatArgument(REFERENCE String)` stores its argument while
    `FormatArgument(int32)` copies it, and the union refused `CREATE
    FormatArgument(tmpInt())`."""
    if resolved is not None:
        for types, idxs in entries:
            if len(types) == len(resolved) and all(a == b for a, b in zip(types, resolved)):
                return idxs
    out: set = set()
    for _types, idxs in entries:
        out |= idxs
    return out


def diagnose_temporary_borrows(program: "Program", ctx=None, index=None) -> None:
    """E3021 — a temporary passed where the callee RETAINS the borrow."""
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
                    if i in idxs and _is_temporary(a):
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
                    if i in idxs and _is_temporary(a):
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
    # seen (Phase 7 of 11, step 11).
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    for entry, _owner, _cls in owned(index, ("CreateExpr", "MethodCallExpr")):
        check_call(entry.node)


# DEAD-CANDIDATE 2026-10-08 — replaced by the node-index walk above (Phase 7 of 11,
# step 11). Remove after a clean full-suite run.
#     def check_expr(e, source_file):
#         if e is None or isinstance(e, (str, int, float, bool)):
#             return
#         if isinstance(e, CreateExpr):
#             idxs = init_ret.get(getattr(e, "class_name", None))
#             if idxs:
#                 for i, a in enumerate(getattr(e, "args", None) or []):
#                     if i in idxs and _is_temporary(a):
#                         fire(getattr(e, "line", 0), source_file,
#                              f"`CREATE {e.class_name}` stores parameter #{i + 1} "
#                              f"as a REFERENCE, but the argument is a temporary "
#                              f"that is destroyed at the end of this statement — "
#                              f"the stored reference would dangle", node=e)
#         if isinstance(e, MethodCallExpr):
#             for key, idxs in meth_ret.items():
#                 if key[1] != getattr(e, "method", None):
#                     continue
#                 for i, a in enumerate(getattr(e, "args", None) or []):
#                     if i in idxs and _is_temporary(a):
#                         fire(getattr(e, "line", 0), source_file,
#                              f"`{key[0]}->{key[1]}` stores parameter #{i + 1} as a "
#                              f"REFERENCE, but the argument is a temporary that is "
#                              f"destroyed at the end of this statement — the stored "
#                              f"reference would dangle", node=e)
#         for attr in ("args", "elements", "params"):
#             for sub in (getattr(e, attr, None) or []):
#                 check_expr(sub, source_file)
#         for attr in ("obj", "expr", "left", "right", "operand", "value", "receiver"):
#             check_expr(getattr(e, attr, None), source_file)
#
#     for c in classes:
#         source_file = getattr(c, "source_file", "") or getattr(program, "source_file", "")
#         bodies = []
#         if getattr(c, "init", None) is not None:
#             bodies.append(c.init.body)
#         bodies += [ii.body for ii in (getattr(c, "extra_inits", None) or [])]
#         bodies += [m.body for m in (getattr(c, "methods", None) or [])]
#         for b in bodies:
#             for st in _iter_stmts(b):
#                 # `init` is VarDecl's initializer — `Ref danger := CREATE Ref(...)`
#                 # is the canonical shape this pass exists for, and omitting it made
#                 # the detector silently see nothing.
#                 for attr in ("init", "expr", "value", "cond", "rhs"):
#                     check_expr(getattr(st, attr, None), source_file)
