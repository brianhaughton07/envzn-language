# compiler/analyze/call_type_arg_diagnostics.py — static guard for explicit call-site method
# type arguments (`recv->method[T](args)`, MethodCallExpr.type_args).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
#   E2129 — type arguments supplied to a method that declares none.
#
# The type-arg carrier is inert plumbing (its emit-side consumer is the serde
# codec synthesis); this pass keeps the surface sound. Runs after expr_typing —
# it needs the receiver's resolved type to find the callee's declaration.
#
# TODO (method-generic-declaration fast-follower): once ordinary class methods
# can declare `type_params`, add the E2133 arity check (len(type_args) !=
# len(type_params)) here — it is unreachable until then, so it ships with that
# work (where it can be exercised), not now.
from compiler.common import ces
from compiler.analyze.control_flow_scope import index_for
from compiler.analyze.template_qualifier_diagnostics import (
    _constraint_for,
    _report as _report_forwarded,
    _satisfies,
    _type_satisfies_constraint,
    group_member_map,
    name_resolves,
)

# DEAD-CANDIDATE 2026-10-07 — used only by the retired walk(s) below: _iter_method_calls
from compiler.analyze.expr_typing import method_decl_named
from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.type_reading import head_name


def _loc(call, program):
    """(source_file, line) for a MethodCallExpr — line rides the receiver
    (the call node itself carries no line), source_file falls back to the
    program."""
    src = getattr(call, "source_file", "") or getattr(program, "source_file", "") or ""
    line = getattr(call, "line", 0) or getattr(getattr(call, "obj", None), "line", 0) or 0
    return src, line


def diagnose_call_type_args(program, dep_programs=None, index=None) -> None:
    tables = getattr(program, "symbols", None)
    expr_types = resolved_table(program, index)
    if tables is None or expr_types is None:
        return
    # Every call off the shared node index (Phase 7 step 9); the program-wide
    # reflective walk it replaces reached the same set.
    # A generic FOREIGN BIND (`ev_arr_take[T]`) takes explicit type arguments too,
    # under the same rules; `FOREIGN::name[...]` resolved no receiver, so its type
    # arguments were never checked (Phase 9 of 11, step 4: `[int32, int64]` against
    # a one-parameter bind compiled).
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
        # #341: a generic method's type arguments are EXPLICIT (I.K.ix(f)); the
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
        # 3C.0 (#84): method-generic declarations have landed, so the arity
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

        # 3C.0 (#84): E2114 — each type ARGUMENT must satisfy the generic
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
                    # #15 spans — the type ARGUMENT carries the range, so the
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
                        detail=f"{call.method}[{arg_name}] — type argument "
                        f"{arg_name!r} does not satisfy the qualifier for "
                        f"generic method {call.method!r}",
                    )
                raise ValueError(
                    f"E2114: type argument '{arg_name}' does not satisfy "
                    f"method '{call.method}' qualifier"
                )
        if judged:
            _vouch_call_type_args(program, call)


def _literal_atoms(alt) -> dict:
    """One conjunction as {atom name: the members it EXCEPTs}."""
    return {
        str(a.name): frozenset(str(m) for m in (a.except_members or []))
        for a in (getattr(alt, "atoms", None) or [])
        if a.name
    }


def _literally_implies(caller_tc, callee_tc) -> bool:
    """Every alternative the caller admits contains, atom for atom, one the callee
    accepts, excluding at least what the callee excludes (`PRIMITIVE (EXCEPT
    boolean)` is not implied by a bare `PRIMITIVE`) — the implication with nothing
    left to judge."""
    callee = [_literal_atoms(b) for b in (getattr(callee_tc, "alternatives", None) or [])]
    caller = [_literal_atoms(a) for a in (getattr(caller_tc, "alternatives", None) or [])]
    if not callee:
        return True  # the slot demands nothing
    return bool(caller) and all(
        any(all(name in a and excepted <= a[name] for name, excepted in b.items()) for b in callee)
        for a in caller
    )


def _declaring(entry, name: str):
    """The nearest enclosing declaration (a generic METHOD, then its class) whose own
    type parameter `name` is, with the qualifier that constrains it; else None."""
    for declaration in reversed(entry.declaration_chain):
        params = [str(p) for p in (getattr(declaration, "type_params", None) or [])]
        if name in params and getattr(declaration, "qualifier", None) is not None:
            return declaration
    return None


def _vouch_call_type_args(program, call) -> None:
    """The positive branch (Phase 9 of 11, step 4): the right number of explicit
    type arguments, given to a generic callee, each satisfying its qualifier."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(call):
        return
    from compiler.analyze.acceptance.obligations import CALL_TYPE_ARGS
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(call).owes(CALL_TYPE_ARGS.name):
        vouch(program, call, CALL_TYPE_ARGS, "call_type_args")


# ── DEAD-CANDIDATE 2026-10-07 — the call loop before the node index (Phase 7 step 9):
#     for call in _iter_method_calls(program):
