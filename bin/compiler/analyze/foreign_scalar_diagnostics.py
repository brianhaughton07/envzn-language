# compiler/analyze/foreign_scalar_diagnostics.py — the rules a FOREIGN_TYPE scalar obeys
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.foreign_scalar_diagnostics
#
# A FOREIGN_TYPE scalar (`FOREIGN_TYPE BIND (nfds_t) Nfds`) is a C integer whose width is
# the platform's. The program never knows that width, so one principle decides every rule
# here: a use is legal or illegal the same way on every platform; only its runtime outcome
# may depend on the platform.
#
#   - An Envzn integer never lands in one implicitly (E10096). It crosses at a FOREIGN BIND
#     argument, where the emitter checks it, or by `AS`. An integer literal from 0 to 32767
#     binds directly (D3): every C integer type is at least 16 bits wide.
#   - A foreign scalar never lands in an Envzn integer implicitly (E10096): read it with
#     `INTO int128` or `AS`.
#   - It has no arithmetic and no ordering (E2181); `==`/`!=` between two values of the
#     same foreign scalar are its one operation (D4).
#
# Conversions (`AS`/`INTO`) are ruled in expr_diagnostics._check_foreign_scalar_convert,
# beside every other conversion.

from __future__ import annotations

from compiler.analyze.control_flow_scope import (
    body_owner,
    enclosing_statement,
    index_for,
    owner_params,
)
from compiler.analyze.expr_diagnostics import _INTEGER_NAMES, foreign_scalar_names
from compiler.analyze.resolve_names import ensure_expression_types_resolved, resolved_of
from compiler.common import ces
from compiler.common.ast_nodes import BinaryExpr, IntLit, PipeResultExpr, UnaryExpr
from compiler.common.type_reading import head_name

# Every C integer type is at least 16 bits wide, so a literal in this range fits a
# foreign scalar on every platform (D3).
_PORTABLE_LITERAL = range(0, 32768)
_EQUALITY = frozenset({"==", "!="})
_JUDGED = ("VarDecl", "AssignStmt", "ReturnStmt", "BinaryExpr", "UnaryExpr", "MethodCallExpr")
_UNARY_ARITHMETIC = frozenset({"-", "BNOT", "++pre", "--pre", "!post"})
_INTO_DETAIL = (
    "`{f}` is as wide as the platform says: convert with `AS {f}`, or pass it to a FOREIGN BIND"
)
_OUT_DETAIL = (
    "`{f}` is as wide as the platform says: read it with `INTO int128`, or `AS` a narrower integer"
)


def _literal_value(node) -> "int | None":
    """Does:    reads an integer literal's value, through one unary minus.
    When:    diagnose_foreign_scalars, deciding whether a literal may bind directly (D3).
    Expects: node: any expression node.
    Returns: the literal's value (`-1` for `-1`); None for anything that is not a literal.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(node, IntLit):
        return node.value
    if isinstance(node, UnaryExpr) and node.op == "-" and isinstance(node.expr, IntLit):
        return -node.expr.value
    return None


def diagnose_foreign_scalars(program, src: str = "", index=None) -> None:
    """Does:    fires E10096 and E2181 for every misuse of a FOREIGN_TYPE scalar.
    When:    the analyzer pipeline's `foreign_scalar_diagnostics` pass
             (pipeline_definition), beside the octet pass: it needs operand types.
    Expects: program: the analyzed program, its FOREIGN_TYPE BINDs stamped with a category
             by check_against_c_catalog. src: the source file, or "" for the program's.
             index: the shared node index, or None to build one.
    Returns: nothing.
    Mutates: the program's resolved types, only when the pipeline has not resolved them
             (a pass-unit test driving it directly); otherwise nothing but the diagnostic
             stream.
    Fails:   does nothing when the program declares no foreign scalar, or has no C catalog
             (`--single`).
    Errors:  E10096 for an implicit landing into or out of a foreign scalar; E2181 for an
             arithmetic, bitwise or ordering operator on one. Every finding is reported,
             each recovering so the next is still reported. With no CES session, a
             ValueError naming the codes. AssertionError for a finding with no report arm:
             a compiler bug, never a user error.
    """
    scalars = foreign_scalar_names(program)
    if not scalars:
        return  # no catalog (`--single`), or no foreign scalar declared
    source = src or getattr(program, "source_file", "") or ""
    index = index_for(program, index, source)
    types = ensure_expression_types_resolved(program, index)
    foreigns = {fd.name: fd for fd in (getattr(program, "foreigns", None) or [])}
    resolutions = getattr(program, "call_resolutions", None) or {}
    findings: list = []
    locals_of: list = []  # (owner, {name: declared type name}), compared by identity

    def name_of(node) -> "str | None":
        """Does:    names an expression's resolved type.
        When:    every rule below, asking whether a value is a foreign scalar.
        Expects: node: an expression node.
        Returns: the head type name (`Nfds`, `int64`); None when the typer left it unresolved.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return head_name(resolved_of(types, node))

    def declared(owner, name: str) -> "str | None":
        """Does:    finds the declared type of a local or parameter, for an assignment target.
        When:    the AssignStmt arm, whose target is a bare name rather than an expression.
        Expects: owner: the body (METHOD, INIT, ...) the statement sits in. name: the target.
        Returns: the declared type name; None for a name the body does not declare (a field).
        Mutates: locals_of: caches each body's table, built once.
        Fails:   never.
        Errors:  never.
        """
        table = next((t for o, t in locals_of if o is owner), None)
        if table is None:
            table = {p.name: getattr(p.type, "name", None) for p in owner_params(owner)}
            for entry in index.nodes_of_kind("VarDecl"):
                if body_owner(index, entry) is owner:
                    table[entry.node.name] = getattr(entry.node.type, "name", None)
            locals_of.append((owner, table))
        return table.get(name)

    def operates_on_scalar(value) -> bool:
        """Does:    says whether a value is an operator applied to a foreign scalar.
        When:    land, so a value E2181 already reports is not reported again as E10096.
        Expects: value: an expression node.
        Returns: True for an arithmetic, bitwise or ordering operator on a foreign scalar; False
                 for anything else, `==`/`!=` between two of the same type included.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if isinstance(value, BinaryExpr):
            lt, rt = name_of(value.left), name_of(value.right)
            legal_equality = value.op in _EQUALITY and lt == rt
            return (lt in scalars or rt in scalars) and not legal_equality
        if isinstance(value, UnaryExpr) and value.op in _UNARY_ARITHMETIC:
            return name_of(value.expr) in scalars
        return False

    def land(value, want: "str | None", file: str, line: int) -> None:
        """Does:    rules on `value` landing in a slot declared `want` with no conversion
                 written: a local's initialiser, an assignment, a return, an argument.
        When:    the VarDecl, AssignStmt and ReturnStmt arms, and a non-FOREIGN call's arguments.
        Expects: value: the expression. want: the slot's declared type name. file, line: where.
        Returns: None.
        Mutates: findings: appends an E10096 for an Envzn value landing in a foreign scalar
                 (a literal 0..32767 excepted, D3), or a foreign scalar landing elsewhere.
        Fails:   never.
        Errors:  none of its own; the findings are reported at the end of the pass.
        """
        if value is None or want is None or isinstance(value, PipeResultExpr):
            return  # `$=` is typeless until bound; E6109 owns what it may bind to
        if operates_on_scalar(value):
            return  # E2181 names the root cause; a second code on the same value is noise
        got = name_of(value)
        if want in scalars:
            if got == want:
                return
            literal = _literal_value(value)
            if literal is not None:
                if literal not in _PORTABLE_LITERAL:
                    findings.append((10096, file, line, value, _INTO_DETAIL.format(f=want)))
                return
            if got is not None:
                findings.append((10096, file, line, value, _INTO_DETAIL.format(f=want)))
        elif got in scalars and want != got:
            findings.append((10096, file, line, value, _OUT_DETAIL.format(f=got)))

    def cross_into_c(value, want: "str | None", file: str, line: int) -> None:
        """Does:    rules on an argument to a FOREIGN BIND parameter typed `want`.
        When:    the MethodCallExpr arm, for a `FOREIGN::` call.
        Expects: value: the argument. want: the parameter's type name. file, line: where.
        Returns: None.
        Mutates: findings: appends an E10096 when a non-integer reaches a foreign scalar
                 parameter. Any integer crosses: the emitter range-checks it at run time,
                 the I.D.x rule for `C.*`.
        Fails:   never.
        Errors:  none of its own; the findings are reported at the end of the pass.
        """
        if value is None or want not in scalars:
            return
        got = name_of(value)
        if got == want or got in _INTEGER_NAMES or _literal_value(value) is not None:
            return
        if got is not None:
            findings.append((10096, file, line, value, _INTO_DETAIL.format(f=want)))

    for entry in index.nodes_of_kind(_JUDGED):
        node = entry.node
        owner = body_owner(index, entry)
        if owner is None:
            continue
        stmt = enclosing_statement(index, entry)
        line = getattr(node, "line", 0) or (getattr(stmt.node, "line", 0) if stmt else 0) or 0
        file = entry.source_file or source
        kind = entry.kind
        if kind == "VarDecl":
            if not getattr(node.type, "is_array", False):
                land(node.init, getattr(node.type, "name", None), file, line)
        elif kind == "AssignStmt":
            if not getattr(node, "chain", None):
                land(node.expr, declared(owner, node.name), file, line)
        elif kind == "ReturnStmt":
            rt = getattr(owner, "return_type", None)
            if rt is not None and not getattr(rt, "is_array", False):
                land(node.expr, getattr(rt, "name", None), file, line)
        elif kind == "BinaryExpr":
            lt, rt = name_of(node.left), name_of(node.right)
            if lt in scalars or rt in scalars:
                if not (node.op in _EQUALITY and lt == rt):
                    findings.append((2181, file, line, node, None))
        elif kind == "UnaryExpr":
            if node.op in _UNARY_ARITHMETIC and name_of(node.expr) in scalars:
                findings.append((2181, file, line, node, None))
        elif kind == "MethodCallExpr":
            obj = getattr(node, "obj", None)
            is_foreign = type(obj).__name__ == "VarRef" and getattr(obj, "name", None) == "FOREIGN"
            decl = foreigns.get(node.method) if is_foreign else None
            if decl is None:
                record = resolutions.get(getattr(node, "nid", None))
                decl = getattr(record, "decl", None) if record is not None else None
                is_foreign = type(decl).__name__ == "ForeignDecl"
            if decl is None:
                continue
            params = list(getattr(decl, "params", None) or [])
            for param, arg in zip(params, getattr(node, "args", None) or []):
                want = getattr(getattr(param, "type", None), "name", None)
                if is_foreign:
                    cross_into_c(arg, want, file, line)
                    if want not in scalars and name_of(arg) in scalars and want in _INTEGER_NAMES:
                        findings.append(
                            (10096, file, line, arg, _OUT_DETAIL.format(f=name_of(arg)))
                        )
                else:
                    land(arg, want, file, line)

    if ces._ces is None:
        if findings:
            raise ValueError(",".join(f"E{c}" for c, *_ in findings))
        return
    from compiler.common.ces import RecoverableError

    for code, file, line, at, detail in findings:
        try:
            if code == 10096:
                ces._ces.report_error(10096, file, line, 0, at=at, detail=detail)
            elif code == 2181:
                ces._ces.report_error(2181, file, line, 0, at=at)
            else:
                raise AssertionError(f"foreign_scalar_diagnostics: E{code} has no report arm")
        except RecoverableError:
            pass
