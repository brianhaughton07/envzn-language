# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/cxx_wrapper_diagnostics.py — `_cxx*` wrapper-type shape diagnostics
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.cxx_wrapper_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Reject `_cxx*` reserved-namespace types used in shapes the
#   underlying C++ stdlib types can't support — non-copyable wrappers
#   appearing in containers, returned by value, or assigned across.
#   Also enforces the `_cxxcondvar.wait` partner-mutex rule.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Two diagnostics live in this module:
#
#     E2054 — `_cxx*` type-shape rejection (Optional / array / generic-arg
#             container, by-value return on non-copyable `_cxx*`, copy on
#             VarDecl init or AssignStmt LHS for the non-value `_cxx*`).
#     E2058 — `_cxxcondvar.wait` / `.waitFor` first arg must be `_cxxmutex`.
#
#   `_CXX_VALUE_TYPES` (`_cxxstring`) are the copyable
#   `_cxx*` variants and are exempt from the by-value-return and
#   copy-form rules — std::string / std::vector copy cleanly under the
#   hood.
#
#   `run(program, source_file)` is the public pipeline entry; it walks
#   every class's fields, INIT/method signatures, return types and
#   bodies, dispatching to `_walk_block` for statement-level checks.
#   The wait-arg check and the shape checks
#   read from `program.expr_types` when scope-aware (`_check_*_wait_args`)
#   or operate purely on TypeRef structure. Parametric `_cxxatomic[T]` /
#   `Atomic[T]` is retired: the AtomicX classes carry the lock-free rule,
#   so this module has no lock-free check.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Module constants
#       _CXX_VALUE_TYPES                   — copyable `_cxx*` whitelist
#
#   ─ TypeRef-shape helpers
#       _is_cxx_type(t)
#       _has_disallowed_shape(t)           — Optional / array / generic-arg
#       _iter_method_calls(node)           — local MethodCallExpr walker
#
#   ─ Per-rule checks
#       _check_cxxcondvar_wait_args(program, src)        — E2058
#
#   ─ Public entry + statement-level walk (E2054)
#       run(program, source_file="")
#       _walk_block(stmts, c, src, scope)
#       _check_stmt(s, c, src, scope)
# ─────────────────────────────────────────────────────────────────────────────
"""`_cxx*` reserved-namespace wrapper-type diagnostics.

Walks the program for two violation classes that the underlying C++
stdlib types (std::mutex, std::condition_variable, std::atomic<T>,
std::thread) wouldn't accept:

  E2054 — type-shape rejection. `_cxx*` types are non-copyable and
          non-movable; they cannot appear in container shapes
          (`_cxxmutex[]`, Optional `_cxxmutex?`,
          generic-arg `Foo[_cxxmutex]`) or as method return types
          by value. Reachable shapes:
              - field declaration:        is_optional / is_array / params
              - parameter declaration:    is_optional / is_array / params
              - return-type declaration:  any (including bare `_cxxmutex`)
              - local-variable declaration: is_optional / is_array / params
              - VarDecl with init:        any RHS init copies; reject
              - AssignStmt / SelfAssignStmt
                where LHS or RHS is `_cxxmutex`-typed: copies; reject

Bare field/parameter/local declarations of `_cxxmutex` itself are
allowed — those are the legitimate uses (the C++ field auto-default-
constructs; the parameter is lowered to `std::mutex&` by the emitter).

Runs after `expr_typing` so we can resolve LHS/RHS expression types
for assignment-statement diagnostics. The TypeRef-shape walks don't
need typed expressions.
"""

from __future__ import annotations
from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.type_reading import head_name

from typing import TYPE_CHECKING

from compiler.analyze.control_flow_scope import (
    executable_bodies,
    expression_children,
    index_for,
    owner_params,
    statement_blocks,
)
from compiler.common import ces

# DEAD-CANDIDATE 2026-12-03 — imported only by the retired lock-free checks below:
# from compiler.analyze.templates import uses as template_uses
# from compiler.common import primitives
from compiler.common.ces import file_of, span_of
from compiler.common.ast_nodes import (
    LambdaExpr,
    TypeRef,
    VarDecl,
    AssignStmt,
    SelfAssignStmt,
    CStyleForStmt,
    MethodCallExpr,
)

from compiler.common.primitives import CXX_RESERVED_TYPES as _CXX_RESERVED_TYPES

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program, ClassDecl


# `_CXX_VALUE_TYPES` is empty.
# `_cxxbytes` retired with the ByteBuffer storage migration;
# `_cxxstring` retired with the `_EvStatus.message` →
# `_ValueArray<char8_t>` migration. All `_cxx*` types remaining are
# non-copyable (`_cxxmutex` / `_cxxcondvar` / `_cxxatomic[T]` /
# `_cxxrawthread`) and rejected by E2054 at copy / return / store
# positions. The whitelist machinery stays as a hook in case a future
# `_cxx*` value-type needs the exemption.
_CXX_VALUE_TYPES: frozenset[str] = frozenset()


# DEAD-CANDIDATE 2026-12-03 — read only by the retired lock-free checks below.
# Remove after a clean full run:
# # T-parameter constraint for `_cxxatomic[T]`. Mirrors the C++
# # rule that std::atomic<T> is only guaranteed lock-free for the
# # fundamental integer-shape primitives plus boolean / char / byte / binary.
# # Floats are deliberately excluded — std::atomic<float> compiles but
# # isn't lock-free on most platforms (it falls back to a mutex internally),
# # and the user almost certainly wants the lock-free guarantee. String /
# # enum / struct / class are out of scope (none are lock-free).
# _CXX_ATOMIC_LOCK_FREE_TYPES: frozenset[str] = frozenset(
#     p.name
#     for p in primitives.all_active()
#     if p.kind in {"signed_int", "unsigned_int", "boolean", "char", "binary"}
# )


def _is_cxx_type(t: "TypeRef | None") -> bool:
    """Does:    tests whether a type names a reserved `_cxx*` type.
    When:    _has_disallowed_shape, _check_signature and _check_stmt.
    Expects: t: a TypeRef, or None.
    Returns: True when its name is in primitives.CXX_RESERVED_TYPES; False otherwise, and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return t is not None and t.name in _CXX_RESERVED_TYPES


def _has_disallowed_shape(t: "TypeRef") -> str | None:
    """Does:    tests whether a type holds a `_cxx*` type in a disallowed container shape.
    When:    run (fields), _check_signature (params, returns), _check_stmt (locals);
             method_sig_diagnostics._prove_parameters, before vouching PARAM_TYPE_LEGAL.
    Expects: t: a TypeRef, or None.
    Returns: a short tag naming the violation: "Optional" or "array" for a `_cxx*` type so wrapped,
             "generic argument" for a `_cxx*` type argument at any depth (`Foo[_cxxmutex]`,
             `Box[Foo[_cxxmutex]]`).
    Mutates: nothing.
    Fails:   returns None for None and for an allowed shape, including a bare `_cxx*` type.
    Errors:  never.
    """
    if t is None:
        return None
    if _is_cxx_type(t):
        if t.is_optional:
            return "Optional"
        if t.is_array:
            return "array"
    # Generic arg: any TypeRef whose params include a `_cxx*`. Includes
    # `Foo[_cxxmutex]`, `Dictionary[_cxxmutex, V]`, etc. (Optional / array
    # of `_cxx*` are caught directly above; this check fires on the
    # user-class-parametric case and on `params` chains we haven't
    # explicitly enumerated.)
    for p in t.params or []:
        if _is_cxx_type(p):
            return "generic argument"
        # Recurse into nested params (e.g. `Box[Foo[_cxxmutex]]`).
        nested = _has_disallowed_shape(p)
        if nested:
            return nested
    return None


def _iter_method_calls(node):
    """Does:    yields every `MethodCallExpr` reachable from a node, by a generic dataclass/list
             walk that matches the `_iter_type_refs` shape in analyze/support.py.
    When:    _check_cxxcondvar_wait_args, per class.
    Expects: node: an AST node, a list or tuple of them, a scalar, or None.
    Returns: a generator of the calls, outer before inner.
    Mutates: nothing.
    Fails:   yields nothing for None or a scalar.
    Errors:  never.
    """
    from dataclasses import is_dataclass, fields as dc_fields

    if node is None or isinstance(node, (str, int, float, bool)):
        return
    if isinstance(node, MethodCallExpr):
        yield node
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _iter_method_calls(item)
        return
    if is_dataclass(node):
        for f in dc_fields(node):
            yield from _iter_method_calls(getattr(node, f.name))


# DEAD-CANDIDATE 2026-12-03 — the E2059 / E2050 lock-free checks: parametric _cxxatomic[T] /
# Atomic[T] is retired, run never called them, and _iter_type_refs had no other caller.
# Remove after a clean full run:
# def _iter_type_refs(node):
#     """Does:    yields every `TypeRef` reachable from a node (dataclass / list / tuple recursion);
#              mirrors `_iter_type_refs` in analyze/support.py.
#     When:    _check_cxxatomic_lock_free and _check_atomic_lock_free, both retired.
#     Expects: node: an AST node, a list or tuple of them, a scalar, or None.
#     Returns: a generator of the TypeRefs, outer before inner.
#     Mutates: nothing.
#     Fails:   yields nothing for None or a scalar.
#     Errors:  never.
#     """
#     from dataclasses import is_dataclass, fields as dc_fields
#
#     if node is None or isinstance(node, (str, int, float, bool)):
#         return
#     if isinstance(node, TypeRef):
#         yield node
#     if isinstance(node, (list, tuple)):
#         for item in node:
#             yield from _iter_type_refs(item)
#         return
#     if is_dataclass(node):
#         for f in dc_fields(node):
#             yield from _iter_type_refs(getattr(node, f.name))
#
#
# def _check_cxxatomic_lock_free(program: "Program", src: str) -> None:
#     """Does:    requires every `_cxxatomic[T]` TypeRef to have T in the lock-free primitive set,
#              anywhere in a class: field, parameter, return type, generic argument, local
#              variable.
#     When:    no caller: `_cxxatomic[T]` is retired, and run skips this check (E2059 is dead).
#     Expects: program: the analyzed Program. src: the source file reported.
#     Returns: nothing.
#     Mutates: nothing.
#     Fails:   skips an unknown argument (`?`) and a class-level type parameter (inside
#              `CLASS Atomic[T] { _cxxatomic[T] native }`, T is a placeholder; the instantiation site
#              is checked instead).
#     Errors:  E2059, fatal, for a bare `_cxxatomic` or a T off the whitelist (float32, float64,
#              String, an enum, a class, a struct). AssertionError from ces.active with no CES engine:
#              a compiler bug, never a user error.
#     """
#     for c in program.classes:
#         type_params = set(getattr(c, "type_params", None) or ())
#         for tr in _iter_type_refs(c):
#             if tr.name != "_cxxatomic":
#                 continue
#             if not tr.params:
#                 # `_cxxatomic` without `[T]` — bare-name use, treated as
#                 # an unparameterized type. The validator's primitive-set
#                 # check already accepts the bare name (so syntactically
#                 # valid), but the C++ emit `std::atomic` (no `<T>`) is
#                 # ill-formed. Treat this as a missing-T variant of
#                 # E2059.
#                 ces.active().report_fatal(2059, src, 0, 0, at=tr)
#                 continue
#             t_param = tr.params[0]
#             if t_param.name == "?":
#                 continue  # unknown — let downstream paths handle
#             if t_param.name in type_params:
#                 continue  # class-level type parameter; defer
#             if t_param.name not in _CXX_ATOMIC_LOCK_FREE_TYPES:
#                 ces.active().report_fatal(2059, src, 0, 0, at=tr)
#
#
# def _check_atomic_lock_free(program: "Program", src: str) -> None:
#     """Does:    requires every user-facing `Atomic[T]` TypeRef to have T in the lock-free primitive
#              set, one level up from _check_cxxatomic_lock_free.
#     When:    no caller: parametric `Atomic[T]` is retired, and run skips this check (E2050 is
#              dead).
#     Expects: program: the analyzed Program. src: the source file reported.
#     Returns: nothing.
#     Mutates: nothing.
#     Fails:   skips a bare `Atomic` (symbol resolution catches it earlier), an unknown argument
#              (`?`), and a class-level type parameter (inside `CLASS Wrapper[T] { Atomic[T] inner }`,
#              deferred to wherever the wrapper is instantiated).
#     Errors:  E2050, fatal, for a T off the whitelist. AssertionError from ces.active with no CES
#              engine: a compiler bug, never a user error.
#
#     The kernel's `Atomic[T]` class wraps `_cxxatomic[T]` internally, but the type-param
#     substitution doesn't expand at the Envzn-compile level, so a user writing `Atomic[String]` is
#     never seen by the `_cxxatomic` check. We catch it here with E2050.
#     """
#     for c in program.classes:
#         type_params = set(getattr(c, "type_params", None) or ())
#         for tr in _iter_type_refs(c):
#             if template_uses.head(tr) != "Atomic":  # M2
#                 continue
#             atomic_args = template_uses.type_args(tr)  # M3
#             if not atomic_args:
#                 continue
#             t_param = atomic_args[0]
#             if t_param.name == "?":
#                 continue
#             if t_param.name in type_params:
#                 continue
#             if t_param.name not in _CXX_ATOMIC_LOCK_FREE_TYPES:
#                 ces.active().report_fatal(2050, src, 0, 0, at=tr)


def _check_cxxcondvar_wait_args(program: "Program", src: str) -> None:
    """Does:    requires the first argument of `_cxxcondvar.wait` / `.waitFor` to be
             `_cxxmutex`-typed, the partner mutex the caller already holds.
    When:    run.
    Expects: program: the analyzed Program, its expression types resolved. src: the fallback source
             file.
    Returns: nothing.
    Mutates: records CXXCONDVAR_WAIT_MUTEX (through _vouch_wait) on a `wait` / `waitFor` call that
             is not a condvar's, and on a condvar wait whose argument was judged.
    Fails:   does nothing when expression types are not populated (a single-mode compile). A call
             whose receiver or argument type is unknown (`?`) is owed, not judged, per the
             analyzer-pass "permit on unknown" convention; a call with no argument is skipped.
    Errors:  E2058, fatal, so the build fails. AssertionError from ces.active with no CES engine: a
             compiler bug, never a user error.
    """
    expr_types = resolved_table(program)
    if expr_types is None:
        return
    for c in program.classes:
        for mce in _iter_method_calls(c):
            if mce.method not in ("wait", "waitFor"):
                continue
            recv_t = resolved_of(expr_types, mce.obj)
            if recv_t is None or head_name(recv_t) == "?":
                continue  # unknown: owed, not judged
            if head_name(recv_t) != "_cxxcondvar":
                _vouch_wait(program, mce)  # not a condvar's wait at all
                continue
            if not mce.args:
                continue
            arg_t = resolved_of(expr_types, mce.args[0])
            if arg_t is None or head_name(arg_t) == "?":
                continue
            if head_name(arg_t) != "_cxxmutex":
                ces.active().report_fatal(2058, getattr(c, "source_file", "") or src, 0, 0, at=mce)
            _vouch_wait(program, mce)


def _vouch_wait(program, call) -> None:
    """Does:    records CXXCONDVAR_WAIT_MUTEX on a call (the positive branch).
    When:    _check_cxxcondvar_wait_args.
    Expects: program: the analyzed Program. call: the MethodCallExpr.
    Returns: nothing.
    Mutates: the program's proofs.
    Fails:   does nothing when the program has no verdict ledger, or the ledger does not owe the
             claim for that call.
    Errors:  never.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(call):
        return
    from compiler.analyze.acceptance.obligations import CXXCONDVAR_WAIT_MUTEX
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(call).owes(CXXCONDVAR_WAIT_MUTEX.name):
        vouch(program, call, CXXCONDVAR_WAIT_MUTEX, "cxx_wrapper")


def run(program: "Program", source_file: str = "", index=None) -> None:
    """Does:    rejects `_cxx*` types in shapes their C++ types (std::mutex,
             std::condition_variable, std::atomic<T>, std::thread) cannot take (E2054): in fields,
             in every signature (METHOD, INIT, CONVERSIONS operator, interface METHOD) and in every
             executable body; and checks condvar waits (E2058).
    When:    the analyzer pipeline's `cxx_wrapper` pass (pipeline_definition), after expr_typing.
    Expects: program: the analyzed Program. source_file: the source file, or "" for the program's
             own. index: the shared node index, or None to build one.
    Returns: nothing.
    Mutates: through _check_cxxcondvar_wait_args, CXXCONDVAR_WAIT_MUTEX proofs.
    Fails:   does nothing when no CES engine is active.
    Errors:  E2058 and E2054, each fatal, so the build fails.
    """
    if ces._ces is None:
        return
    src = source_file or getattr(program, "source_file", "") or ""

    # `_cxxatomic[T]` + parametric `Atomic[T]` are retired — the
    # lock-free constraint is enforced by which AtomicX classes
    # exist (no AtomicFloat32 / AtomicString / etc. ship), so there
    # is no lock-free check to call here.
    _check_cxxcondvar_wait_args(program, src)

    # Signatures off the node index, bodies off `executable_bodies`, so a
    # CONVERSIONS operator's FROM parameter, return and body, a CLEANUP body and
    # an INTERFACE signature are checked as METHOD and INIT ones are.
    index = index_for(program, index, src)
    for entry in index.nodes_of_kind("ClassDecl"):
        for f in entry.node.fields or []:
            if _has_disallowed_shape(f.type):
                _fire_2054(f.type, src, "field", f.type)
    for entry in index.nodes_of_kind(("MethodDecl", "InitDecl", "ConversionOp", "MethodSig")):
        _check_signature(entry.node, src)
    for owner, c, body in executable_bodies(index):
        scope: dict[str, "TypeRef"] = {p.name: p.type for p in owner_params(owner)}
        return_type = getattr(owner, "return_type", None)
        if getattr(owner, "return_name", None) and return_type is not None:
            scope[owner.return_name] = return_type
        _walk_block(body, c, src, scope)


def _check_signature(m, src: str) -> None:
    """Does:    checks one signature for E2054: its parameters (an operator's FROM parameter among
             them) and its returns.
    When:    run, for each MethodDecl, InitDecl, ConversionOp and MethodSig.
    Expects: m: the signature node. src: the fallback source file.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a signature with no `_cxx*` type in it.
    Errors:  E2054 for a parameter in a disallowed shape, or a return or extra return slot that is a
             `_cxx*` type by value or in a disallowed shape, fatal, so the build fails.

    A by-value `_cxx*` return is forbidden for the non-copyable underlying types; a value-typed
    `_cxx*` (one in _CXX_VALUE_TYPES) would be exempt, and that set is now empty.
    """
    for p in owner_params(m):
        if _has_disallowed_shape(p.type):
            _fire_2054(p.type, src, "param", p.type)
    # Return type — by-value `_cxx*` returns are forbidden for
    # the non-copyable underlying types (std::mutex,
    # std::condition_variable, std::atomic, std::thread).
    # Value-typed `_cxx*` (`_cxxstring`) ARE copyable
    # std::string / std::vector under the hood; returning them
    # by value is sound and is how the kernel `String.data()`
    # method bridges to the std::exception integration in Error.
    return_type = getattr(m, "return_type", None)
    if return_type is not None:
        if _is_cxx_type(return_type) and return_type.name not in _CXX_VALUE_TYPES:
            _fire_2054(return_type, src, "return", return_type)
        elif _has_disallowed_shape(return_type):
            _fire_2054(return_type, src, "return", return_type)
    for extra in getattr(m, "extra_returns", None) or []:
        if extra.type is not None:
            if _is_cxx_type(extra.type) and extra.type.name not in _CXX_VALUE_TYPES:
                _fire_2054(extra.type, src, "return", extra.type)
            elif _has_disallowed_shape(extra.type):
                _fire_2054(extra.type, src, "return", extra.type)


def _walk_block(stmts, c: "ClassDecl", src: str, scope: dict) -> None:
    """Does:    checks each statement of a block for E2054.
    When:    run, per executable body; _check_stmt, for nested blocks and LAMBDA bodies.
    Expects: stmts: a statement list. c: the enclosing ClassDecl. src: the fallback source file.
             scope: local name -> TypeRef, in scope here.
    Returns: nothing.
    Mutates: scope, as _check_stmt records VarDecls.
    Fails:   never.
    Errors:  none of its own; E2054 from _check_stmt propagates.
    """
    for s in stmts:
        _check_stmt(s, c, src, scope)


def _fire_2054(node, src: str, situation: str, tref) -> None:
    """Does:    reports E2054 with a real location: the first of the subject and the type that has a
             line.
    When:    run, _check_signature and _check_stmt, at every E2054 site.
    Expects: node: the subject to underline (the TypeRef, or the statement or init for an
             assignment). src: the fallback source file. situation: "field", "param", "return",
             "local" or "assignment". tref: the type whose name goes in the detail.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never; a multi-line subject is reported as a point, with no node to span.
    Errors:  E2054, fatal, so the build fails. AssertionError from ces.active with no CES engine: a
             compiler bug, never a user error.

    All ten call sites reported `(src, 0, 0)` — no line, no column, no node —
    so the developer got a FILENAME and nothing else, for an error about a
    specific field / parameter / return / local. `src` is the PROGRAM
    source_file, which is EMPTY on a multi-file module, so even the filename
    was often absent. Every site had the offending node in hand the whole time.
    A caret spanning a whole statement reads worse than none.
    """
    # FALL BACK THROUGH CANDIDATES. Not every node carries a span: an `EMPTY`
    # initialiser and some synthesised expressions report line 0, and anchoring
    # blindly on one of those puts us straight back at `:0:0`. Try the subject
    # first, then the type that names the offence — measured on
    # `compiler-battery/e2054_cxxNoncopyable`, where the init expression had no
    # line but the declaration's TypeRef did.
    chosen, _ln, _col, _eln = None, 0, 0, 0
    for cand in (node, tref):
        if cand is None:
            continue
        l, c, el, _ = span_of(cand)
        if l:
            chosen, _ln, _col, _eln = cand, l, c, el
            break
    nm = getattr(tref, "name", None) or "_cxx*"
    ces.active().report_fatal(
        2054,
        (file_of(chosen) if chosen is not None else "") or src or "",
        _ln,
        _col,
        detail=f"`{nm}` cannot be copied or moved",
        situation=situation,
        at=(chosen if (chosen is not None and not (_eln and _ln and _eln > _ln)) else None),
    )


def _check_stmt(s, c: "ClassDecl", src: str, scope: dict) -> None:
    """Does:    checks one statement for E2054 and recurses into its nested blocks and LAMBDA
             bodies.
    When:    _walk_block.
    Expects: s: a statement. c: the enclosing ClassDecl, for its field types. src: the fallback
             source file. scope: local name -> TypeRef, in scope here.
    Returns: nothing.
    Mutates: scope: a VarDecl records its name and type. Nested blocks, a C-style FOR and LAMBDA
             bodies get a shallow copy, so a local declared there does not leak.
    Fails:   does nothing for a statement with no `_cxx*` type in reach.
    Errors:  E2054, fatal, so the build fails: a local in a disallowed shape; a `_cxx*` local with
             an initializer; an `=` / `:=` AssignStmt or SelfAssignStmt whose target is
             `_cxx*`-typed (each a copy or move at the C++ level). A value-typed `_cxx*` would be
             exempt; _CXX_VALUE_TYPES is empty.
    """
    # A LAMBDA's statement body declares locals like any block. It sees the
    # enclosing scope, in a copy.
    for lam_body in _lambda_bodies(s):
        _walk_block(lam_body, c, src, dict(scope))
    # VarDecl: declared type and (if present) init copies the RHS.
    # Value-typed `_cxx*` (`_cxxstring`) is exempt — the
    # underlying std::string / std::vector copy cleanly; init from a
    # std::string literal or another std::string just works.
    if isinstance(s, VarDecl):
        if _has_disallowed_shape(s.type):
            _fire_2054(s.type, src, "local", s.type)
        scope[s.name] = s.type
        if s.init is not None and _is_cxx_type(s.type) and s.type.name not in _CXX_VALUE_TYPES:
            # Any init form on a non-copyable `_cxx*` LHS is a copy/move attempt.
            # Anchor on the INIT expression — that is the copy being attempted.
            _fire_2054(s.init, src, "assignment", s.type)
        return

    # AssignStmt: `name op expr` — between non-copyable `_cxx*` values
    # this would copy/move at the C++ level. Value-typed `_cxx*` skip
    # the rejection (std::string / std::vector copy cleanly).
    if isinstance(s, AssignStmt):
        if s.op in ("=", ":=") and _is_cxx_type(scope.get(s.name)):
            lhs_t = scope.get(s.name)
            if lhs_t is not None and lhs_t.name not in _CXX_VALUE_TYPES:
                _fire_2054(s, src, "assignment", lhs_t)
        return

    # SelfAssignStmt: `.field op expr` — same logic, but field type
    # comes from the class's field map.
    if isinstance(s, SelfAssignStmt):
        field_type = next((f.type for f in c.fields if f.name == s.field), None)
        # `_is_cxx_type(None)` is False, so `field_type` is non-None by the
        # time the third clause runs — but that is a fact about the helper's
        # body, not its signature, so the check is made explicit here.
        if (
            s.op in ("=", ":=")
            and _is_cxx_type(field_type)
            and field_type is not None
            and field_type.name not in _CXX_VALUE_TYPES
        ):
            _fire_2054(s, src, "assignment", field_type)
        return

    # Recurse into compound statements — their bodies may contain
    # disallowed declarations / assignments. Each branch gets its own
    # shallow-copied scope so locals declared in a branch don't leak.
    if isinstance(s, CStyleForStmt):
        nested = dict(scope)
        if isinstance(s.init, VarDecl):
            nested[s.init.name] = s.init.type
        _walk_block(s.body, c, src, nested)
        return
    # Every other compound statement: each block it holds, derived from its
    # fields, in its own shallow-copied scope so a local declared in one block
    # does not leak: VALUE MATCH, WHEN IMPLEMENTS, REPEAT, UNTIL, DO-WHILE, the
    # N-D FOR, a bare block, SYNCHRONIZED, UNSAFE, CONCURRENT and PARALLEL alike.
    for block in statement_blocks(s):
        _walk_block(block, c, src, dict(scope))


def _lambda_bodies(node) -> list:
    """Does:    collects the statement bodies of the LAMBDAs in a statement's expressions, at any
             depth of expression nesting.
    When:    _check_stmt.
    Expects: node: a statement.
    Returns: the bodies, as lists; not those of LAMBDAs nested inside the statement's blocks, which
             are reached when those statements are. Empty when there are none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: list = []
    stack = list(expression_children(node))
    while stack:
        e = stack.pop()
        if isinstance(e, LambdaExpr) and isinstance(getattr(e, "body", None), list):
            out.append(e.body)
        stack.extend(expression_children(e))
    return out
