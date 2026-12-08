# compiler/analyze/call_type_arg_diagnostics.py — static guard for explicit call-site method
# type arguments (`recv->method[T](args)`, MethodCallExpr.type_args).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
#   E2129 — type arguments supplied to a method that declares none.
#   E2133 — a generic method called with no type arguments, or the wrong count.
#   E2114 — a type argument that fails the method's qualifier.
#   E2146 — a forwarded type parameter looser than the method's qualifier.
#
# The type-arg carrier's emit-side consumer is the serde codec synthesis; this
# pass keeps the surface sound. Runs after expr_typing — it needs the
# receiver's resolved type to find the callee's declaration.
from compiler.common import ces
from compiler.analyze.control_flow_scope import index_for
from compiler.analyze.template_qualifier_diagnostics import (
    _constraint_for,
    _report as _report_forwarded,
    _satisfies,
    _type_satisfies_constraint,
    _written,
    group_member_map,
    name_resolves,
)

from compiler.analyze.expr_typing import method_decl_named
from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.type_reading import head_name


def _loc(call, program):
    """Does:    finds where a method call is, for its diagnostics.
    When:    diagnose_call_type_args, before reporting on a call.
    Expects: call: a MethodCallExpr. program: the analyzed Program.
    Returns: (source_file, line): the call's own file, else the program's, else ""; the call's line,
             else its receiver's (the call node itself may carry none), else 0.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    src = getattr(call, "source_file", "") or getattr(program, "source_file", "") or ""
    line = getattr(call, "line", 0) or getattr(getattr(call, "obj", None), "line", 0) or 0
    return src, line


def diagnose_call_type_args(program, dep_programs=None, index=None) -> None:
    """Does:    checks the explicit type arguments of every method call and generic FOREIGN BIND
             call (`recv->m[T](args)`, `FOREIGN::name[T](args)`) against the callee's type
             parameters and qualifier, and vouches CALL_TYPE_ARGS for each call that passes.
    When:    the analyzer pipeline, after expr_typing (it needs the receiver's resolved type),
             through the pass pipeline_definition registers with ctx.node_index;
             tests/test_call_type_args.py.
    Expects: program: the analyzed Program, with `symbols` and resolved expression types.
             dep_programs: unused here. index: the node index, or None to build one.
    Returns: nothing.
    Mutates: the program's verdict ledger, through _vouch_call_type_args.
    Fails:   does nothing without symbol tables or resolved types. Skips a call whose callee does
             not resolve (owned elsewhere), an ordinary call with neither type arguments nor type
             parameters, and a generic method with no qualifier (E2110 already reported at its
             declaration). A forwarded parameter it cannot prove is left unvouched.
    Errors:  E2133 when a generic callee gets no type arguments (they are never inferred,
             I.K.ix(f)) or the wrong number (3C.0); E2129 when a callee with no type parameters
             gets some; E2146 when an enclosing template forwards its own parameter into a slot its
             constraint does not satisfy; E2114 when a type argument fails the qualifier (bounded
             genericity, I.K.ix.b). Each is fatal, so the build fails; with no CES engine each is a
             ValueError.

    E2133, not E2130: that code is shift-count-out-of-range (I.F.ii.c.iv). The FOREIGN
    BIND half matters too: `FOREIGN::name[...]` resolves no receiver, so without it its type
    arguments go unchecked (`[int32, int64]` against a one-parameter bind would compile).
    """
    tables = getattr(program, "symbols", None)
    expr_types = resolved_table(program, index)
    if tables is None or expr_types is None:
        return
    # Every call off the shared node index; the program-wide
    # reflective walk it replaces reached the same set.
    # A generic FOREIGN BIND (`ev_arr_take[T]`) takes explicit type arguments too,
    # under the same rules; `FOREIGN::name[...]` resolves no receiver, so they are
    # checked here (`[int32, int64]` against a one-parameter bind must not compile).
    binds = {
        fd.name: fd
        for fd in (getattr(program, "foreigns", None) or [])
        if getattr(fd, "is_bind", False)
    }
    group_members = group_member_map(tables)
    for entry in index_for(program, index, getattr(program, "source_file", "") or "").nodes_of_kind(
        "MethodCallExpr"
    ):
        call = entry.node
        tyargs = getattr(call, "type_args", None) or []
        receiver = call.obj
        if type(receiver).__name__ == "VarRef" and receiver.name == "FOREIGN":
            decl = binds.get(call.method)
            if decl is None:
                # A dependency's bind, called from its template code instantiated
                # here: the call's resolution names it.
                record = (program.call_resolutions or {}).get(call.nid)
                if record is not None and type(record.decl).__name__ == "ForeignDecl":
                    decl = record.decl
        else:
            recv_name = head_name(resolved_of(expr_types, call.obj))
            decl = (
                method_decl_named(recv_name, call.method, tables)
                if recv_name and recv_name != "?"
                else None
            )
        if decl is None:
            continue  # unresolved callee — owned elsewhere
        tparams = list(getattr(decl, "type_params", None) or [])
        if not tyargs and not tparams:
            continue  # ordinary call — nothing to check
        src, line = _loc(call, program)
        # a generic method's type arguments are EXPLICIT (I.K.ix(f)); the
        # language defines no inference. Omitting them is the zero case of the
        # arity check below, and it was skipped by the `not tyargs` early-out —
        # so `e->echo(8)` passed with `IrCall.type_args=()` and reached clang,
        # which cannot deduce T through `_ev_borrow_t<T>`.
        if not tyargs:
            _names = ", ".join(str(t) for t in tparams)
            if ces._ces:
                ces._ces.report_fatal(
                    2133,
                    src,
                    line,
                    0,
                    at=call,
                    detail=f"'{call.method}' declares {len(tparams)} type "
                    f"parameter(s) [{_names}] and none were supplied — "
                    f"write {call.method}[...](...); type arguments are "
                    f"never inferred",
                )
            raise ValueError(
                f"E2133: method '{call.method}' declares {len(tparams)} type "
                f"parameter(s), but none were supplied"
            )
        if not tparams:
            if ces._ces:
                ces._ces.report_fatal(2129, src, line, 0)
            raise ValueError(f"E2129: method '{call.method}' takes no type arguments")
        # 3C.0: method-generic declarations have landed, so the arity
        # check is now reachable. `Codec.parse[Person, Order](t)` against a
        # one-param `parse[T]` is E2133. (NOT E2130 — that code is
        # shift-count-out-of-range, I.F.ii.c.iv; the old reservation note was
        # simply wrong.)
        if len(tyargs) != len(tparams):
            if ces._ces:
                ces._ces.report_fatal(
                    2133,
                    src,
                    line,
                    0,
                    at=call,
                    detail=f"'{call.method}' declares {len(tparams)} type parameter(s); "
                    f"{len(tyargs)} were supplied",
                )
            raise ValueError(
                f"E2133: method '{call.method}' declares {len(tparams)} type "
                f"parameter(s), but {len(tyargs)} were supplied"
            )

        # 3C.0: E2114 — each type ARGUMENT must satisfy the generic
        # method's qualifier. Without this the `TEMPLATE: GIVEN TYPE T IS ...:`
        # line is decorative and the method is an unconstrained generic in all
        # but spelling (bounded genericity, I.K.ix.b). This is also the check
        # serde's `T IS Serializable` rides.
        qual = getattr(decl, "qualifier", None)
        if qual is None:
            if type(decl).__name__ == "ForeignDecl":
                # A generic bind constrains nothing: the right count is the rule.
                _vouch_call_type_args(program, call)
            continue  # a method: E2110 already reported at the decl
        judged = True
        for i, (arg, constraint) in enumerate(zip(tyargs, getattr(qual, "constraints", []) or [])):
            arg_name = getattr(arg, "name", "")
            if not name_resolves(arg_name, getattr(arg, "namespace", None), tables):
                # An enclosing template's own type parameter, forwarded: the
                # caller's constraint must imply the callee's slot (E2146, as for a
                # forwarded field or IMPLEMENTS slot). Anything else is a genuinely
                # unknown type, which undefined_type_diagnostics owns (E2103), and
                # stays unproven here.
                owner = _declaring(entry, arg_name)
                if owner is None or i >= len(tparams):
                    judged = False
                    continue
                caller = _constraint_for(owner.qualifier, arg_name)
                callee = _constraint_for(qual, str(tparams[i]))
                missing = _satisfies(caller, callee, group_members)
                # `_satisfies` declines to judge a kind category (CLASS, PRIMITIVE,
                # BLITTABLE) and reports nothing missing; that is no proof. Proven
                # only when each caller alternative literally contains a callee one.
                if not missing and not _literally_implies(caller, callee):
                    judged = False
                if missing:
                    _report_forwarded(
                        2146,
                        src,
                        getattr(arg, "line", 0) or line,
                        f"{owner.name!r} forwards its type parameter {arg_name!r} into "
                        f"{call.method!r}'s {str(tparams[i])!r} slot, which requires "
                        f"{', '.join(sorted(missing))}",
                        at=arg,
                        detail=(
                            f"`{owner.name}` constrains `{arg_name}` less tightly than "
                            f"`{call.method}` requires of `{tparams[i]}` — add "
                            f"{', '.join(sorted(missing))} to `{arg_name}`'s constraint"
                        ),
                    )
                continue
            if not _type_satisfies_constraint(arg, constraint, tables):
                if ces._ces:
                    # The type ARGUMENT carries the range, so the
                    # caret lands on `T` in `recv->m[T](...)` rather than at
                    # column 0 of the receiver's line. `_loc` reads the line
                    # off the receiver because the call node carries none; the
                    # arg carries both, so take the pair from it and let the
                    # reporter read the end from `at`.
                    ces._ces.report_fatal(
                        2114,
                        src,
                        getattr(arg, "line", 0) or line,
                        0,
                        at=arg,
                        detail=f"{call.method}[{_written(arg, tables)}] — type argument "
                        f"{_written(arg, tables)!r} does not satisfy the qualifier for "
                        f"generic method {call.method!r}",
                    )
                raise ValueError(
                    f"E2114: type argument '{_written(arg, tables)}' does not satisfy "
                    f"method '{call.method}' qualifier"
                )
        if judged:
            _vouch_call_type_args(program, call)


def _literal_atoms(alt) -> dict:
    """Does:    reads one AND-conjunction of a constraint as atom names and their EXCEPT lists.
    When:    _literally_implies, for each alternative on either side.
    Expects: alt: one alternative of a type constraint.
    Returns: {atom name: frozenset of the members it EXCEPTs}; atoms with no name are left out;
             empty when the alternative has no atoms.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return {
        str(a.name): frozenset(str(m) for m in (a.except_members or []))
        for a in (getattr(alt, "atoms", None) or [])
        if a.name
    }


def _literally_implies(caller_tc, callee_tc) -> bool:
    """Does:    tests whether a caller's constraint literally implies a callee's: every alternative
             the caller admits contains, atom for atom, one the callee accepts, excluding at
             least what the callee excludes.
    When:    diagnose_call_type_args, for a forwarded type parameter `_satisfies` found nothing
             missing in, since `_satisfies` declines to judge a kind category.
    Expects: caller_tc, callee_tc: type constraints, or None.
    Returns: True when the callee demands nothing, or when the implication holds with nothing left
             to judge (`PRIMITIVE (EXCEPT boolean)` is not implied by a bare `PRIMITIVE`); False
             otherwise, including a caller with no alternatives.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    callee = [_literal_atoms(b) for b in (getattr(callee_tc, "alternatives", None) or [])]
    caller = [_literal_atoms(a) for a in (getattr(caller_tc, "alternatives", None) or [])]
    if not callee:
        return True  # the slot demands nothing
    return bool(caller) and all(
        any(all(name in a and excepted <= a[name] for name, excepted in b.items()) for b in callee)
        for a in caller
    )


def _declaring(entry, name: str):
    """Does:    finds the nearest enclosing declaration whose own qualified type parameter is
             `name`: a generic METHOD first, then its class.
    When:    diagnose_call_type_args, for a type argument that names no known type.
    Expects: entry: the call's node-index entry. name: the type argument's name.
    Returns: that declaration; None when no enclosing declaration both declares `name` and carries a
             qualifier.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    for declaration in reversed(entry.declaration_chain):
        params = [str(p) for p in (getattr(declaration, "type_params", None) or [])]
        if name in params and getattr(declaration, "qualifier", None) is not None:
            return declaration
    return None


def _vouch_call_type_args(program, call) -> None:
    """Does:    records the positive verdict for a call: the right number of explicit type
             arguments, given to a generic callee, each satisfying its qualifier.
    When:    diagnose_call_type_args, once a call passes every check.
    Expects: program: the analyzed Program. call: the MethodCallExpr.
    Returns: nothing.
    Mutates: the program's verdict ledger: CALL_TYPE_ARGS is discharged for the call.
    Fails:   does nothing when no ledger is open, the call has no entry, or the entry does not owe
             CALL_TYPE_ARGS.
    Errors:  never.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(call):
        return
    from compiler.analyze.acceptance.obligations import CALL_TYPE_ARGS
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(call).owes(CALL_TYPE_ARGS.name):
        vouch(program, call, CALL_TYPE_ARGS, "call_type_args")
