# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/foreign_marshal.py — a FOREIGN Dictionary return, written out
# as the ordinary statements that build it.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.foreign_marshal
#
# `FOREIGN BIND f(…) RETURNS Dictionary[String, String, H]` hands back a NULL-
# terminated `const char**` of alternating keys and values. The C side of that is
# a String array, a crossing the boundary already has (CSTRING_ARRAY); the
# dictionary is Envzn's side, so it is written in Envzn (I.N(h.xi)). Each call,
# which must stand alone as a declaration's or an assignment's initializer, is
# expanded in place:
#
#     Dictionary[String, String, H] d := FOREIGN::f(args)
#
# becomes
#
#     Dictionary[String, String, H] d := CREATE ChainedHashDictionary[String, String, H]()
#     {
#         String[] _fd_r := FOREIGN::f(args)          // the bind now returns String[]
#         int64 _fd_i := 0
#         WHILE (_fd_i + 1 < _fd_r.length) {          // an unpaired trailing key is ignored
#             $? := d->insertCopy(_fd_r[_fd_i], _fd_r[_fd_i + 1])
#             _fd_i := _fd_i + 2
#         }
#     }                                               // _fd_r and its strings freed here
#
# No method is synthesized, so there is no host and no symbol to invent: the
# anonymous block (I.C(e)) bounds the array's life, and every later pass checks,
# types and drops the expansion as it would the same lines written by hand. Both
# backends read one lowering, and no CSTRING_DICT op reaches the EvIR.
#
# A call anywhere else (inside an expression, returned, discarded) is E2202:
# hoisting it out of an expression would change when it runs.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import copy

from compiler.analyze.control_flow_scope import child_values, is_statement_node
from compiler.common import ces
from compiler.common.ast_nodes import (
    AssignStmt,
    BinaryExpr,
    BlockStmt,
    CreateExpr,
    ExprStmt,
    FieldAccess,
    IndexExpr,
    IntLit,
    MethodCallExpr,
    SelfAssignStmt,
    SelfRef,
    TypeRef,
    VarDecl,
    VarRef,
    WhileStmt,
    restamp_nids,
)
from compiler.common.dataclass_fields import is_dataclass as _is_dataclass

_MARSHAL_CLASS = "ChainedHashDictionary"
# The expansion's own locals. A leading `_` is reserved for compiler names
# (E1020), so no source name can collide with them, and each expansion's pair
# lives only inside its own anonymous block.
_ARRAY = "_fd_r"
_INDEX = "_fd_i"


def _is_string(t) -> bool:
    """Does:    tests whether a type is the plain kernel `String`.
    When:    _dictionary_binds, on a Dictionary return's key and value types.
    Expects: t: a TypeRef, or None.
    Returns: True for a type named `String` with no type parameters and no namespace
             or the `ENVZN` one; False otherwise, None included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        t is not None
        and getattr(t, "name", None) == "String"
        and not getattr(t, "params", None)
        and getattr(t, "namespace", None) in (None, "ENVZN")
    )


def _dictionary_binds(program) -> dict:
    """Does:    finds the FOREIGN declarations that return a `Dictionary[String, String, H]`,
             and turns each one's C crossing into a String array.
    When:    expand_foreign_dictionary_returns, first.
    Expects: program: the Program; its `foreigns` may be missing or empty.
    Returns: bind name → the declared Dictionary TypeRef, for every such declaration,
             including one already turned on an earlier run of the pipeline.
    Mutates: each matching declaration: `dictionary_return` keeps the declared type and
             `return_type` becomes `String[]`, on the first run only.
    Fails:   a return not named `Dictionary`, or one without exactly three parameters whose
             first two are String, is not a dictionary bind and is left unchanged.
    Errors:  never.
    """
    binds: dict = {}
    for fd in getattr(program, "foreigns", None) or ():
        declared = getattr(fd, "dictionary_return", None)
        if declared is None:
            rt = getattr(fd, "return_type", None)
            if rt is None or getattr(rt, "name", None) != "Dictionary":
                continue
            params = list(getattr(rt, "params", None) or ())
            if len(params) != 3 or not (_is_string(params[0]) and _is_string(params[1])):
                continue
            declared = rt
            fd.dictionary_return = rt
            fd.return_type = _at(TypeRef(name="String", is_array=True), rt)
        binds[fd.name] = declared
    return binds


def _at(node, proto):
    """Does:    gives a synthesized node the source position of the node it stands for.
    When:    every node the expansion builds.
    Expects: node: a fresh AST node. proto: the node whose place it takes.
    Returns: `node`.
    Mutates: node's source_file, line, col, end_line and end_col.
    Fails:   never; a field `proto` lacks is left at its default.
    Errors:  never.
    """
    for f in ("source_file", "line", "col", "end_line", "end_col"):
        v = getattr(proto, f, None)
        if v is not None and hasattr(node, f):
            setattr(node, f, v)
    return node


def _dictionary_call(e, binds: dict):
    """Does:    tests whether an expression is a call of a Dictionary-returning bind.
    When:    _initializer and _walk.
    Expects: e: anything. binds: as _dictionary_binds returns.
    Returns: the bind's declared Dictionary type, or None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not isinstance(e, MethodCallExpr):
        return None
    obj = e.obj
    if not (isinstance(obj, VarRef) and obj.name == "FOREIGN"):
        return None
    return binds.get(e.method)


def _chained(root, chain: list, proto):
    """Does:    builds the read of an assignment's target: the root, then one field per link.
    When:    _initializer, for an AssignStmt or SelfAssignStmt target.
    Expects: root: the target's first link as an expression. chain: the field names after
             it. proto: the statement, for positions.
    Returns: the expression.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = root
    for name in chain or ():
        out = _at(FieldAccess(obj=out, field=name), proto)
    return out


def _initializer(stmt, binds: dict):
    """Does:    finds a statement whose whole initializer is a Dictionary-returning call.
    When:    _expand_list, on each statement of a block.
    Expects: stmt: a statement. binds: as _dictionary_binds returns.
    Returns: (call, declared Dictionary type, setter, target read) or None. `setter`
             replaces the statement's initializer; `target read` is the expression naming
             what the statement sets.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(stmt, VarDecl):
        call, attr = stmt.init, "init"
        target = _at(VarRef(name=stmt.name), stmt)
    elif isinstance(stmt, AssignStmt):
        call, attr = stmt.expr, "expr"
        target = _chained(_at(VarRef(name=stmt.name), stmt), stmt.chain, stmt)
    elif isinstance(stmt, SelfAssignStmt):
        call, attr = stmt.expr, "expr"
        head = _at(FieldAccess(obj=_at(SelfRef(), stmt), field=stmt.field), stmt)
        target = _chained(head, stmt.chain, stmt)
    else:
        return None
    declared = _dictionary_call(call, binds)
    if declared is None:
        return None
    return call, declared, (lambda value: setattr(stmt, attr, value)), target


def _expansion(call, declared, target) -> BlockStmt:
    """Does:    builds the anonymous block that fills a dictionary from a bind's String array.
    When:    _expand_list, after the statement's initializer is replaced by the CREATE.
    Expects: call: the FOREIGN call (moved into the block, not copied). declared: the
             bind's Dictionary type. target: the read of what the statement sets.
    Returns: the BlockStmt.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """

    def var(name):
        return _at(VarRef(name=name), call)

    def num(n):
        return _at(IntLit(value=n, text=str(n)), call)

    def plus(a, b):
        return _at(BinaryExpr(op="+", left=a, right=b), call)

    def cell(index):
        return _at(IndexExpr(obj=var(_ARRAY), index=index), call)

    array = _at(
        VarDecl(
            type=_at(TypeRef(name="String", is_array=True, is_storage=True), call),
            name=_ARRAY,
            init=call,
            op=":=",
            compiler_named=True,
        ),
        call,
    )
    index = _at(
        VarDecl(
            type=_at(TypeRef(name="int64"), call),
            name=_INDEX,
            init=num(0),
            op=":=",
            compiler_named=True,
        ),
        call,
    )
    cond = _at(
        BinaryExpr(
            op="<",
            left=plus(var(_INDEX), num(1)),
            right=_at(FieldAccess(obj=var(_ARRAY), field="length"), call),
        ),
        call,
    )
    # insertCopy, not insert: a cell of `_fd_r` is a reference (E6040 refuses a move out
    # of it), and the array's own strings are freed with it at the closing brace. Insert
    # order is kept, so a repeated key's last value wins, as `insert` always has.
    put = _at(
        ExprStmt(
            expr=_at(
                MethodCallExpr(
                    obj=target,
                    method="insertCopy",
                    args=[cell(var(_INDEX)), cell(plus(var(_INDEX), num(1)))],
                    used_arrow=True,
                ),
                call,
            )
        ),
        call,
    )
    step = _at(AssignStmt(name=_INDEX, expr=plus(var(_INDEX), num(2)), op=":="), call)
    loop = _at(WhileStmt(cond=cond, body=[put, step]), call)
    return _at(BlockStmt(body=[array, index, loop]), call)


def _create(declared, call) -> CreateExpr:
    """Does:    builds the `CREATE ChainedHashDictionary[K, V, H]()` a dictionary bind fills.
    When:    _expand_list.
    Expects: declared: the bind's Dictionary type. call: the call, for positions.
    Returns: the CreateExpr, over copies of the three type parameters.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    # Copies of their own, re-stamped: a copied node keeping its original's nid
    # collides with it in every nid-keyed table ("re-stamp, never inherit", gh #438).
    return _at(
        CreateExpr(
            class_name=_MARSHAL_CLASS,
            args=[],
            type_args=restamp_nids([copy.deepcopy(p) for p in declared.params]),
        ),
        call,
    )


def _expand_list(stmts: list, binds: dict, consumed: set) -> None:
    """Does:    expands, in place, every statement of one block whose initializer is a
             Dictionary-returning call.
    When:    _walk, on each statement list it reaches.
    Expects: stmts: a block. binds: as _dictionary_binds returns. consumed: nids of the
             calls already expanded or reported.
    Returns: nothing.
    Mutates: stmts (each such statement is followed by its expansion block); the
             statement's initializer (now the CREATE); consumed.
    Fails:   never.
    Errors:  never.
    """
    out: list = []
    changed = False
    for stmt in stmts:
        out.append(stmt)
        if isinstance(stmt, VarDecl) and stmt.compiler_named and stmt.name == _ARRAY:
            # An earlier run's expansion: its call is placed already, not unbound.
            consumed.add(stmt.init.nid)
            continue
        found = _initializer(stmt, binds)
        if found is None:
            continue
        call, declared, setter, target = found
        setter(_create(declared, call))
        consumed.add(call.nid)
        out.append(_expansion(call, declared, target))
        changed = True
    if changed:
        stmts[:] = out


def _report_unbound(call, src: str) -> None:
    """Does:    reports a Dictionary-returning FOREIGN call that is not a declaration's or
             an assignment's whole initializer.
    When:    _walk.
    Expects: call: the MethodCallExpr. src: the fallback source file.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  E2202, with stop_compilation off. With no CES engine, a ValueError naming it.
    """
    detail = (
        f"`FOREIGN::{call.method}` returns a Dictionary, which is built in statements "
        f"of its own; the call must stand alone as a declaration's or an assignment's "
        f"initializer, so bind it to a local first"
    )
    if ces._ces:
        ces._ces.report_error(
            2202,
            getattr(call, "source_file", "") or src,
            getattr(call, "line", 0) or 0,
            getattr(call, "col", 0) or 0,
            at=call,
            stop_compilation=False,
            detail=detail,
        )
    else:
        raise ValueError(f"E2202: {detail}")


def _walk(node, binds: dict, consumed: set, src: str) -> None:
    """Does:    walks a subtree, expanding every block on the way down and reporting each
             dictionary call left that no expansion took.
    When:    expand_foreign_dictionary_returns, once per class, interface and union.
    Expects: node: an AST node or a list of them. binds, consumed: as _expand_list.
             src: the fallback source file.
    Returns: nothing.
    Mutates: the blocks (see _expand_list); consumed, with each call reported.
    Fails:   never.
    Errors:  E2202, per _report_unbound.
    """
    if isinstance(node, list):
        if node and all(is_statement_node(s) for s in node):
            _expand_list(node, binds, consumed)
        for item in node:
            _walk(item, binds, consumed, src)
        return
    if not _is_dataclass(node) or isinstance(node, type):
        return
    if type(node).__name__ in ("TypeRef", "Token"):
        return
    if _dictionary_call(node, binds) is not None and node.nid not in consumed:
        # Recorded as reported too, so a node the walk reaches twice is reported once.
        consumed.add(node.nid)
        _report_unbound(node, src)
    for v in child_values(node):
        if isinstance(v, list) or _is_dataclass(v):
            _walk(v, binds, consumed, src)


def expand_foreign_dictionary_returns(program) -> None:
    """Does:    turns every `Dictionary[String, String, H]` FOREIGN return into a String
             array crossing, and expands each call of one into the statements that build
             the dictionary (see the module header).
    When:    analyze/driver.py, once per module or single file, before run 1, beside the
             other source synthesis (auto_codec, entry_options), so COLLECT sees the
             CREATE and each E2202 is reported once. A second call changes nothing.
    Expects: program: the Program, before typing.
    Returns: nothing.
    Mutates: the dictionary binds (see _dictionary_binds) and every method body holding a
             call of one.
    Fails:   does nothing when no bind returns a Dictionary.
    Errors:  E2202 for each call that is not a declaration's or an assignment's whole
             initializer.
    """
    binds = _dictionary_binds(program)
    if not binds:
        return
    consumed: set = set()
    src = getattr(program, "source_file", "") or ""
    for decls in ("classes", "interfaces", "unions"):
        for decl in getattr(program, decls, None) or ():
            _walk(decl, binds, consumed, src)
