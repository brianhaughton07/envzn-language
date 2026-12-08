# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/callsite_conformance.py — the universal call-site checker
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.callsite_conformance
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Validate every call against the callee's DECLARATION, wherever that
#   declaration lives, on five axes:
#
#       (a) the name exists on the receiver — or, for CREATE, an INIT does
#       (b) the argument COUNT matches
#       (c) each argument's TYPE matches
#       (d) the number of returned items matches what the call site consumes
#       (e) each returned item's TYPE matches
#
# ── Status: CHECKS (a) AND (b) REPORT ───────────────────────────────────────
#   Reporting waits on a gate: every NOT_FOUND on compiling code triaged away.
#   That gate is met.
#
#   Live, on RESOLVED-adjacent verdicts only:
#     (a) the name does not exist on the receiver   -> E6065  (NOT_FOUND)
#     (a) an array's storage shorthand has no such method -> E2066
#     (b) a substrate method's fixed arity is wrong -> E7018  (WRONG_ARITY)
#
#   RETARGETED, not new codes: E6065 is "method not on the receiver's static
#   type" and E7018 is "wrong number of arguments" — this pass is simply a
#   better-informed source for both, so their battery cases stay valid and the
#   coverage ratchet does not move.
#
#   STILL SILENT on NO_MATCH (right arity, wrong argument TYPES) — that needs
#   the assignability rule and is check (c), not built yet. Reporting it here would
#   reject `append((v RSHIFT 8) BAND 0xFF)`, whose argument is provably masked
#   and whose call is correct.
#
# ── Why a census before a checker ────────────────────────────────────────────
#   Resolution already succeeds for ~82% of call sites, but ~18% carry a
#   signature that `build_ir/type_inference.method_id` FABRICATED from the
#   call's own arguments when it could not find a declaration. A checker built
#   on that compares arguments against themselves, agrees with everything, and
#   ships as a silent no-op that looks like it works.
#
#   So the first deliverable is not a diagnostic — it is a NUMBER: how often can
#   a callee be resolved honestly, and when it cannot, why not. Every
#   `NOT_FOUND` over code that compiles today is either a real latent defect or
#   a resolver defect, and both must be triaged before anything is allowed to
#   reject a program.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   census_call_sites(program, ctx)    — the pass entry; tallies and reports
#   _substrate_arity / _check_substrate_arity — E7018 on substrate methods
#   _array_methods                     — an array receiver's method names
#   _iter_creates / _iter_method_scopes — the walk's sources
# ─────────────────────────────────────────────────────────────────────────────
"""Universal call-site conformance — checks (a) and (b) report.

Walks every call and CREATE, asks `analyze.support`'s strict resolver what it
can say about the callee, tallies the answers, and reports E6065 / E2066 / E7018
on the calls it proves wrong.
"""

from __future__ import annotations

from compiler.common import ces

import os
from collections import Counter

from dataclasses import fields as dc_fields, is_dataclass

from compiler.common.ast_nodes import CreateExpr
from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.type_reading import array_dims, head_name, is_ndarray
from compiler.analyze.support import (
    Resolution,
    build_callee_index,
    resolve_callee,
    resolve_lambda_param,
    home_of,
    receiver_type_key as _receiver_type_name,
    owner_spelling as _owner_spelling,
    call_arg_types as _arg_types,
    ARRAY_RECEIVER as _ARRAY_RECEIVER,
    _all_inits,
    _iter_method_calls,
    _operator_scopes,
)

# Set to a truthy value to print the census at the end of a build. Off by
# default so a normal compile is byte-for-byte unaffected.
_ENV = "EV_CALLSITE_CENSUS"

# Reporting was measured before it was imposed (the repo's standing discipline
# for a new refusal): zero fires across the kernel, twelve modules and every
# built smoke, and three real defects found — `growableCellFieldSmoke` was
# constructing structs with the bare `SPlain(1, 2)` form, which is a CONSTANT
# initializer's spelling and not a declaration's. Now unconditional.

# Module-level so a harness can read the tallies after a build without
# threading a return value back through the pass signature.
LAST_CENSUS: "Counter | None" = None


# A distinct sentinel so an ARRAY receiver is not silently pooled with a
# receiver whose type genuinely could not be read. They are different unknowns:
# one is a modelling gap with a known fix, the other is a typing
# blind spot. Reporting them as one number would hide both.


# ── substrate ARITY ─────────────────────────────────────────────
# The name check above stops an invented method; it said nothing about the
# argument count, and the substrate's C++ is the only thing that did — a
# `static_assert` or an overload miss, i.e. a clang error. `g->dim()` and
# `g->swap(0, 1)` on a rank-2 array both reached clang. Only methods whose arity
# is FIXED by the language are listed; anything else stays unchecked here.
_ARRAY_ARITY = {"remove": 1, "swap": 2, "clear": 0}
_ND_ARITY_FIXED = {
    "rank": 0,
    "count": 0,
    "isContiguous": 0,
    "clone": 0,
    "dim": 1,
    "stride": 1,
    "fill": 1,
}


def _substrate_arity(recv_t, name):
    """Does:    finds the argument count the language fixes for an array substrate method.
    When:    _check_substrate_arity.
    Expects: recv_t: the receiver's ResolvedType. name: the method name.
    Returns: for an N-D array, `swap` takes 2 x rank coordinates (two whole cells), `reshapeTo` one
             extent per axis, the rest from _ND_ARITY_FIXED; for a 1-D array, from _ARRAY_ARITY.
             None when the arity is not fixed.
    Mutates: nothing.
    Fails:   returns None for a method whose arity the language does not fix, or for
             `swap`/`reshapeTo` at rank 0.
    Errors:  never.
    """
    if is_ndarray(recv_t):
        rank = len(array_dims(recv_t))
        if name == "swap":
            return 2 * rank if rank else None
        if name == "reshapeTo":
            return rank or None
        return _ND_ARITY_FIXED.get(name)
    return _ARRAY_ARITY.get(name)


def _check_substrate_arity(call, name, expr_types) -> None:
    """Does:    checks the argument count of a call to an array substrate method whose arity the
             language fixes.
    When:    census_call_sites, once an array receiver's method name is found on the substrate.
    Expects: call: the method-call node. name: the method name. expr_types: the resolved
             expression-type table.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when the receiver is untyped, the arity is not fixed, the count matches,
             or no CES engine is active.
    Errors:  E7018 (too_few / too_many) when the count is wrong; the RecoverableError it raises is
             caught, so the walk continues; SystemExit at the --max-errors cap.

    `g->dim()` and `g->swap(0, 1)` on a rank-2 array used to reach clang as a `static_assert` or an
    overload miss.
    """
    obj = getattr(call, "obj", None)
    recv_t = resolved_of(expr_types, obj) if obj is not None else None
    want = _substrate_arity(recv_t, name) if recv_t is not None else None
    if want is None:
        return
    got = len(getattr(call, "args", None) or [])
    if got == want or not ces._ces:
        return
    from compiler.common.ces import RecoverableError

    detail = f"`{name}` takes {want} argument{'' if want == 1 else 's'} here, found {got}"
    if is_ndarray(recv_t) and name == "swap":
        detail += " — the full coordinates of two cells"
    try:
        ces._ces.report_error(
            7018,
            getattr(call, "source_file", "") or "",
            getattr(call, "line", 0) or 0,
            getattr(call, "col", 0) or 0,
            detail=detail,
            situation=("too_few" if got < want else "too_many"),
            at=call,
        )
    except RecoverableError:
        pass


def _array_methods(program=None, ctx=None, called=()) -> frozenset:
    """Does:    reads the array substrate's method surface: behind the switch gate, the methods
             NativeArray.ev declares.
    When:    census_call_sites, judging an array receiver: with the program for a 1-D array, with no
             program for an N-D one.
    Expects: program: the Program, or None for the scanned kernel surface. ctx: the analysis
             context, carrying `dep_programs`, or None. called: the names being asked about.
    Returns: a frozenset of method names: native_array_methods of the NativeArray declaration found
             in the program or its dependencies; else kernel_inventory.active_array_methods().
             Possibly empty when the substrate is unscanned.
    Mutates: nothing.
    Fails:   returns an empty set when nothing was scanned; the caller then counts the call
             UNDECIDABLE.
    Errors:  never.

    The imports are lazy so `analyze/` keeps its import shape and the seam module stays the single
    owner of the scan.
    """
    if program is not None:
        from compiler.analyze.native_array_surface import native_array_decl, native_array_methods

        classes = list(getattr(program, "classes", ()) or ())
        for dep in getattr(ctx, "dep_programs", None) or ():
            classes += list(getattr(dep, "classes", ()) or ())
        decl = native_array_decl(classes)
        if decl is not None:
            return native_array_methods(decl, called)
    # POSSIBLE DEAD-CANDIDATE — nothing sets the active array substrate any more, so this
    # fallback always answers the empty set.
    from compiler.common.kernel_inventory import active_array_methods

    return active_array_methods()


def _iter_creates(obj):
    """Does:    yields every CreateExpr in a subtree, outer ones first.
    When:    census_call_sites, over the whole program.
    Expects: obj: any AST value: a dataclass node, a list or tuple, a scalar, or None.
    Returns: a generator of CreateExpr nodes.
    Mutates: nothing.
    Fails:   yields nothing for a scalar or None.
    Errors:  never.

    `_iter_class_name_refs` yields only the NAME, and a constructor call needs its ARGUMENTS too —
    the whole point of treating CREATE as a call site is checking what is passed to the INIT.
    """
    if isinstance(obj, CreateExpr):
        yield obj
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for it in obj:
            yield from _iter_creates(it)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_creates(getattr(obj, f.name))


def _iter_method_scopes(program):
    """Does:    yields (class, body, "Class.member") for every callable body: each method, each
             INIT, each CONVERSIONS operator, and the CLEANUP block.
    When:    census_call_sites, to walk calls per enclosing method.
    Expects: program: the Program.
    Returns: a generator of triples; the body is the method or INIT node, or the CLEANUP block's
             statement list.
    Mutates: nothing.
    Fails:   skips a class's CLEANUP when it has no body.
    Errors:  never.

    The label is the owner a LAMBDA parameter reports (by rule, a lambda's owner is the
    fully-qualified method it lives in), which is what makes lambda call sites countable per-owner
    like every other kind.
    """
    for c in getattr(program, "classes", []) or []:
        cname = getattr(c, "name", "?")
        for m in getattr(c, "methods", []) or []:
            yield c, m, f"{cname}.{getattr(m, 'name', '?')}"
        for ini in _all_inits(c):
            yield c, ini, f"{cname}.INIT"
        # A CONVERSIONS host's OPERATOR bodies. The recursive
        # `_iter_method_calls` this census pairs with already reaches an
        # operator body when handed the whole program, so scoping the walk
        # per-callable was the ONLY thing hiding those call sites from the
        # tally; the two are now consistent. This pass diagnoses nothing —
        # it counts what the resolver can say — so the effect is a census that
        # stops under-reporting the kernel's conversion hosts.
        for op_m, _target in _operator_scopes(c):
            yield c, op_m, f"{cname}.{getattr(op_m, 'name', '?')}"
        # The CLEANUP block, an executable body like the others. It has no parameters,
        # so it is handed over as its statement list (the lambda-parameter fallback
        # reads `params` with a default, and a list has none).
        cleanup = getattr(c, "cleanup", None)
        body = cleanup if isinstance(cleanup, list) else getattr(cleanup, "body", None)
        if body:
            yield c, body, f"{cname}.CLEANUP"


def census_call_sites(program, ctx) -> None:
    """Does:    resolves every method call and CREATE against the callee's declaration, tallies what
             the resolver can say, and reports the calls it proves wrong.
    When:    the analyzer pipeline's call-site pass (pipeline_definition), after `callee_index`.
    Expects: program: the analyzed Program, ideally carrying `callee_index`. ctx: the analysis
             context, carrying `dep_programs`.
    Returns: nothing.
    Mutates: the module global LAST_CENSUS: the tally, for a harness to read; stdout, under
             EV_CALLSITE_CENSUS, with the counts and the top 15 unresolved calls.
    Fails:   a receiver whose type cannot be read, an unscanned substrate, a bare LAMBDA, and an
             AMBIGUOUS or NO_MATCH resolution are only counted, never reported; with no CES engine
             nothing is reported.
    Errors:  E6065 when a method is NOT_FOUND on the receiver; E2066 when an array's storage
             shorthand declares no such method; E7018 when a substrate method's fixed arity is
             wrong. Each RecoverableError is caught, so the walk continues; SystemExit at the
             --max-errors cap.

    The tally keys are deliberately coarse: they answer 'how much is knowable', not 'what is wrong'.
    The per-owner detail needed to triage the residue is printed only under the env flag. With no
    `callee_index` on the program (a pass-unit test with a bare program) the index is built here.
    """
    global LAST_CENSUS
    # Produced by the `callee_index` pass (`populate_callee_index`), which the
    # pipeline declares as `produces={"callee_index"}` and this pass `requires`.
    # The fallback keeps the function callable from a pass-unit test that hands
    # in a bare program without running the pipeline.
    index = getattr(program, "callee_index", None)
    if index is None:
        index = build_callee_index(program, getattr(ctx, "dep_programs", None))
    expr_types = resolved_table(program) or {}
    tally: Counter = Counter()
    unresolved: Counter = Counter()
    _src = getattr(program, "source_file", "") or ""

    # Walk per ENCLOSING METHOD, not flat: a lambda parameter is scoped to the
    # method that declares it, and resolving one needs to know which method a
    # call sits inside.
    for _cls, enclosing, label in _iter_method_scopes(program):
        for call in _iter_method_calls(enclosing):
            name = getattr(call, "method", None)
            owner = _receiver_type_name(call, expr_types, home_of(program))
            if owner is _ARRAY_RECEIVER:
                # The array's surface has a DECLARATION:
                # `kernel_inventory.scan_array_substrate` reads the substrate's
                # own C++ headers at the lexer/analyzer seam, so a storage
                # receiver can be resolved like any other.
                #
                # This is the check that stops a developer inventing a method.
                # The emitter has no lowering table for array calls — it emits
                # `recv->name(args)` verbatim — so a name the substrate lacks
                # cannot become anything but a clang error. `.data->popLast()`
                # in Stack.ev is the case in hand: it typed fine, lowered fine,
                # and died as `no member named 'popLast' in '_ObjectArray<...>'`
                # with no Envzn diagnostic anywhere in between.
                #
                # E2066 `type:storage-no-method` has been in the catalog since
                # the storage-shorthand work with ZERO fire sites — a declared
                # diagnostic that had never once been emitted. This is its site.
                # Behind the switch gate only a 1-D array is `NativeArray[T]`; an N-D
                # one keeps today's surface until the second flip moves it.
                _rt = resolved_of(expr_types, getattr(call, "obj", None))
                _surface = (
                    _array_methods(None, None)
                    if is_ndarray(_rt)
                    else _array_methods(program, ctx, (name,))
                )
                if not _surface:
                    # Headers unreadable — cannot answer. Never conclude the
                    # array has no methods (that would reject every array call).
                    tally["UNDECIDABLE: array receiver (substrate unscanned)"] += 1
                    continue
                if name in _surface:
                    tally["resolved (array substrate)"] += 1
                    _check_substrate_arity(call, name, expr_types)
                    continue
                tally["NOT_FOUND (array substrate)"] += 1
                unresolved[f"[not_found] T[]->{name}"] += 1
                if ces._ces:
                    from compiler.common.ces import RecoverableError

                    try:
                        ces._ces.report_error(
                            2066,
                            getattr(call, "source_file", "") or "",
                            getattr(call, "line", 0) or 0,
                            getattr(call, "col", 0) or 0,
                            detail=f"storage shorthand declares no method `{name}`",
                            at=call,
                        )
                    except RecoverableError:
                        pass
                continue
            if owner is None:
                tally["UNDECIDABLE: receiver type unreadable"] += 1
                continue
            sig, why = resolve_callee(
                index,
                owner,
                name,
                _arg_types(call, expr_types),
                list(getattr(call, "args", None) or []),
            )
            # The tail of this loop — the LAMBDA-parameter fallback, the
            # ambiguity/no-match detail, and the tally — is what makes this a
            # census: without it the pass resolves every call and throws the
            # answer away, which reads exactly like a census with nothing to
            # count. The fallback resolves `Array->func`, `Array->pred` and
            # `Array->acc`, the lambda parameters of map/filter/reduce.
            #
            # LAMBDA LAST: only once every declaration-based
            # path has failed do we ask whether the name is a lambda parameter
            # of THIS method. A real method of the same name always wins.
            if why is Resolution.NOT_FOUND:
                sig, why = resolve_lambda_param(enclosing, name, label)
                if why is Resolution.RESOLVED:
                    tally["resolved (LAMBDA param)"] += 1
                    continue
                if why is Resolution.UNDECIDABLE:
                    tally["UNDECIDABLE: bare LAMBDA, no inferred signature"] += 1
                    continue
            if why in (Resolution.AMBIGUOUS, Resolution.NO_MATCH):
                ats = _arg_types(call, expr_types)
                untyped = sum(1 for a in ats if a is None or head_name(a) in (None, "?"))
                tally[
                    f"{why.value} (arg type unreadable)"
                    if untyped
                    else f"{why.value} (all args typed)"
                ] += 1
                shown = ",".join((head_name(a) if a is not None else None) or "?" for a in ats)
                unresolved[f"[{why.value}] {_owner_spelling(owner)}->{name}({shown})"] += 1
                continue
            tally[f"{why.value}"] += 1
            if why is not Resolution.RESOLVED:
                unresolved[f"[{why.value}] {_owner_spelling(owner)}->{name}"] += 1
            # CHECK (a) REPORTS — E6065, the name does not exist on the receiver.
            #
            # Without this arm the pass resolves every call, tallies the answer,
            # and throws away the one verdict it was built to act on. A call to
            # a method that does not exist — including a BARE
            # `noSuchFunction("x")`, which parses as an implicit-SELF call and
            # therefore has a perfectly readable receiver — would fall through
            # the analyzer, through build_ir, and surface as the E9039 emit
            # catch-all: "could not lower this construct to C++", naming no
            # method and offering no remedy.
            #
            # NOT_FOUND ONLY. no_match and ambiguous stay silent: they are
            # check (c) and need the assignability rule, and the
            # kernel census carries 15 no_match + 3 ambiguous on code that
            # compiles and is correct. WRONG_ARITY (check b) likewise stays out
            # until its own residue is triaged. The gate for turning THIS one on
            # is the gate the header names — every NOT_FOUND over compiling code
            # triaged away — and it is met: the kernel censuses 2468 sites with
            # ZERO NOT_FOUND, as does every module.
            if why is Resolution.NOT_FOUND and ces._ces:
                from compiler.common.ces import RecoverableError

                # The detail carries the FACT; the situation carries the
                # teaching. A bare `foo(x)`, `.foo(x)` and `->foo(x)` all parse
                # to `obj=SelfRef` and `used_arrow` does not separate them (it
                # reads True even for the bare form, contradicting its own
                # comment in ast_nodes.py), so the message must hold for every
                # spelling. This ran to 33 words against a corpus median of 6.
                detail = f"`{_owner_spelling(owner)}` declares no method `{name}`"
                try:
                    ces._ces.report_error(
                        6065,
                        getattr(call, "source_file", "") or "",
                        getattr(call, "line", 0) or 0,
                        getattr(call, "col", 0) or 0,
                        detail=detail,
                        situation="no_receiver",
                        at=call,
                    )
                except RecoverableError:
                    pass
    # CREATE sites resolve to an INIT — a call like any other.
    # A shortcut `CREATE(args)` whose class_name the parser never filled has no
    # target to resolve against; that is UNDECIDABLE, not a missing constructor.
    for cx in _iter_creates(program):
        if not cx.class_name:
            tally["CREATE undecidable"] += 1
            continue
        # The target's callee-index key, `(name, module)` when qualified;
        # `cname` is its spelling, for the report.
        target_key = (cx.class_name, cx.class_namespace) if cx.class_namespace else cx.class_name
        cname = cx.qualified_class_name
        _sig, why = resolve_callee(
            index,
            target_key,
            "INIT",
            _arg_types(cx, expr_types),
            list(getattr(cx, "args", None) or []),
        )
        tally[f"CREATE {why.value}"] += 1
        if why is not Resolution.RESOLVED:
            unresolved[f"[{why.value}] CREATE {cname}"] += 1

    LAST_CENSUS = tally
    if os.environ.get(_ENV):
        total = sum(tally.values())
        print(f"callsite-census: {total} sites in {getattr(program, 'module_name', '?')}")
        for k, v in tally.most_common():
            print(f"  {v:6}  {100 * v / total if total else 0:5.1f}%  {k}")
        if unresolved:
            print("  top unresolved:")
            for k, v in unresolved.most_common(15):
                print(f"    {v:5}  {k}")
