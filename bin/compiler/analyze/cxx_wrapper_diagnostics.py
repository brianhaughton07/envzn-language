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
#   appearing in containers, returned by value, or assigned across — and
#   constrain `_cxxatomic[T]` / `Atomic[T]` to the lock-free primitive
#   set. Also enforces the `_cxxcondvar.wait` partner-mutex rule.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Four diagnostics live in this module:
#
#     E2050 — user-facing `Atomic[T]` T must be lock-free.
#     E2054 — `_cxx*` type-shape rejection (Optional / array / generic-arg
#             container, by-value return on non-copyable `_cxx*`, copy on
#             VarDecl init or AssignStmt LHS for the non-value `_cxx*`).
#     E2058 — `_cxxcondvar.wait` / `.waitFor` first arg must be `_cxxmutex`.
#     E2059 — `_cxxatomic[T]` T must be lock-free.
#
#   `_CXX_VALUE_TYPES` (`_cxxstring`) are the copyable
#   `_cxx*` variants and are exempt from the by-value-return and
#   copy-form rules — std::string / std::vector copy cleanly under the
#   hood. `_CXX_ATOMIC_LOCK_FREE_TYPES` is sourced from the canonical
#   primitive table (signed_int / unsigned_int / boolean / char / byte /
#   binary kinds); floats are deliberately excluded as std::atomic<float>
#   isn't lock-free on most platforms.
#
#   `run(program, source_file)` is the public pipeline entry; it walks
#   every class's fields, INIT/method signatures, return types and
#   bodies, dispatching to `_walk_block` for statement-level checks.
#   The wait-arg check, the atomic checks, and the shape checks all
#   read from `program.expr_types` when scope-aware (`_check_*_wait_args`)
#   or operate purely on TypeRef structure. As of Phase 8.4 the parametric
#   `_cxxatomic[T]` / `Atomic[T]` lowering retired — E2050 / E2059 stay in
#   the catalog but the runtime calls are gated off in `run()`.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Module constants
#       _CXX_VALUE_TYPES                   — copyable `_cxx*` whitelist
#       _CXX_ATOMIC_LOCK_FREE_TYPES        — lock-free primitive set
#
#   ─ TypeRef-shape helpers
#       _is_cxx_type(t)
#       _has_disallowed_shape(t)           — Optional / array / generic-arg
#       _iter_method_calls(node)           — local MethodCallExpr walker
#       _iter_type_refs(node)              — local TypeRef walker
#
#   ─ Per-rule checks
#       _check_cxxatomic_lock_free(program, src)        — E2059
#       _check_atomic_lock_free(program, src)            — E2050
#       _check_cxxcondvar_wait_args(program, src)        — E2058
#
#   ─ Public entry + statement-level walk (E2054)
#       run(program, source_file="")
#       _walk_block(stmts, c, src, scope)
#       _check_stmt(s, c, src, scope)
# ─────────────────────────────────────────────────────────────────────────────
"""`_cxx*` reserved-namespace wrapper-type diagnostics (Bug #40).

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
from compiler.analyze.templates import uses as template_uses
from compiler.common import primitives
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

# DEAD-CANDIDATE 2026-10-09 — used only by the retired walk(s) below: IfStmt, WhileStmt, ForStmt, ForInStmt, ForEachStmt, MatchStmt, LoopIterStmt, TryStmt
from compiler.common.primitives import CXX_RESERVED_TYPES as _CXX_RESERVED_TYPES

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program, ClassDecl


# Phase 8.10 P6 (2026-05-26): `_CXX_VALUE_TYPES` is now empty.
# `_cxxbytes` retired with the Phase 8.6 ByteBuffer storage migration;
# `_cxxstring` retired with the Phase 8.10 `_EvStatus.message` →
# `_ValueArray<char8_t>` migration. All `_cxx*` types remaining are
# non-copyable (`_cxxmutex` / `_cxxcondvar` / `_cxxatomic[T]` /
# `_cxxrawthread`) and rejected by E2054 at copy / return / store
# positions. The whitelist machinery stays as a hook in case a future
# `_cxx*` value-type needs the exemption.
_CXX_VALUE_TYPES: frozenset[str] = frozenset()


# Bug #42: T-parameter constraint for `_cxxatomic[T]`. Mirrors the C++
# rule that std::atomic<T> is only guaranteed lock-free for the
# fundamental integer-shape primitives plus boolean / char / byte / binary.
# Floats are deliberately excluded — std::atomic<float> compiles but
# isn't lock-free on most platforms (it falls back to a mutex internally),
# and the user almost certainly wants the lock-free guarantee. String /
# enum / struct / class are out of scope (none are lock-free).
_CXX_ATOMIC_LOCK_FREE_TYPES: frozenset[str] = frozenset(
    p.name
    for p in primitives.all_active()
    if p.kind in {"signed_int", "unsigned_int", "boolean", "char", "binary"}
)


def _is_cxx_type(t: "TypeRef | None") -> bool:
    """True iff `t` names a reserved `_cxx*` type."""
    return t is not None and t.name in _CXX_RESERVED_TYPES


def _has_disallowed_shape(t: "TypeRef") -> str | None:
    """If `t` is a `_cxx*` type in any disallowed container shape, return
    a short tag describing the violation. Otherwise None."""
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
    """Yield every `MethodCallExpr` reachable from `node`. Generic
    dataclass/list walk — matches the `_iter_type_refs` shape in
    analyzer_support."""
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


def _iter_type_refs(node):
    """Yield every `TypeRef` reachable from `node` (dataclass / list /
    tuple recursion). Mirrors `analyzer_support._iter_type_refs`."""
    from dataclasses import is_dataclass, fields as dc_fields

    if node is None or isinstance(node, (str, int, float, bool)):
        return
    if isinstance(node, TypeRef):
        yield node
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _iter_type_refs(item)
        return
    if is_dataclass(node):
        for f in dc_fields(node):
            yield from _iter_type_refs(getattr(node, f.name))


def _check_cxxatomic_lock_free(program: "Program", src: str) -> None:
    """Bug #42: every `_cxxatomic[T]` TypeRef must have T in the lock-free
    primitive set. Fires E2059 on float32/float64/String/enum/class/struct
    or any other T not on the whitelist. The check is reachable-anywhere:
    field declaration, parameter, return type, generic argument, local
    variable — every TypeRef in the program is visited.

    Bug #39: skip when T is a class-level type parameter — e.g. inside
    `CLASS Atomic[T] { _cxxatomic[T] native }`, T is a placeholder, not
    a concrete type. The check defers to the user-facing instantiation
    site (Atomic[T]'s own check, also in this file)."""
    for c in program.classes:
        type_params = set(getattr(c, "type_params", None) or ())
        for tr in _iter_type_refs(c):
            if tr.name != "_cxxatomic":
                continue
            if not tr.params:
                # `_cxxatomic` without `[T]` — bare-name use, treated as
                # an unparameterized type. The validator's primitive-set
                # check already accepts the bare name (so syntactically
                # valid), but the C++ emit `std::atomic` (no `<T>`) is
                # ill-formed. Treat this as a missing-T variant of
                # E2059.
                ces.active().report_fatal(2059, src, 0, 0, at=tr)
                continue
            t_param = tr.params[0]
            if t_param.name == "?":
                continue  # unknown — let downstream paths handle
            if t_param.name in type_params:
                continue  # class-level type parameter; defer
            if t_param.name not in _CXX_ATOMIC_LOCK_FREE_TYPES:
                ces.active().report_fatal(2059, src, 0, 0, at=tr)


def _check_atomic_lock_free(program: "Program", src: str) -> None:
    """Bug #39: every user-facing `Atomic[T]` TypeRef must have T in the
    lock-free primitive set. Mirrors `_check_cxxatomic_lock_free` one
    level up — the kernel's `Atomic[T]` class wraps `_cxxatomic[T]`
    internally, but the type-param substitution doesn't expand at the
    Envzn-compile level, so a user writing `Atomic[String]` is never
    seen by the `_cxxatomic` check. We catch it here with E2050.

    Skip rules match the cxxatomic check: bare `Atomic` (no [T]) is
    not flagged here (compiler symbol resolution catches it earlier);
    `?` deferred to downstream; class-level type-params (e.g. inside
    `CLASS Wrapper[T] { Atomic[T] inner }`) defer to wherever the
    wrapper is itself instantiated."""
    for c in program.classes:
        type_params = set(getattr(c, "type_params", None) or ())
        for tr in _iter_type_refs(c):
            if template_uses.head(tr) != "Atomic":  # M2
                continue
            atomic_args = template_uses.type_args(tr)  # M3
            if not atomic_args:
                continue
            t_param = atomic_args[0]
            if t_param.name == "?":
                continue
            if t_param.name in type_params:
                continue
            if t_param.name not in _CXX_ATOMIC_LOCK_FREE_TYPES:
                ces.active().report_fatal(2050, src, 0, 0, at=tr)


def _check_cxxcondvar_wait_args(program: "Program", src: str) -> None:
    """Bug #41: `_cxxcondvar.wait` / `.waitFor` first argument must be
    `_cxxmutex`-typed (the partner mutex the caller already holds).
    Fires E2058 when it's anything else. Skips checks when `expr_types`
    isn't populated (single-mode compile) or when the type is unknown
    (`TypeRef("?")`) per the analyzer-pass "permit on unknown" convention."""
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
    """The positive branch (Phase 9 of 11, step 4): CXXCONDVAR_WAIT_MUTEX holds."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(call):
        return
    from compiler.analyze.acceptance.obligations import CXXCONDVAR_WAIT_MUTEX
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(call).owes(CXXCONDVAR_WAIT_MUTEX.name):
        vouch(program, call, CXXCONDVAR_WAIT_MUTEX, "cxx_wrapper")


def run(program: "Program", source_file: str = "", index=None) -> None:
    """Public pipeline entry. Walks every class for E2054 (`_cxx*` shape
    rejection) and dispatches the condvar-wait check (E2058). E2050 /
    E2059 paths are dead post-Phase-8.4 and gated off here."""
    if ces._ces is None:
        return
    src = source_file or getattr(program, "source_file", "") or ""

    # Phase 8.4 retired `_cxxatomic[T]` + parametric `Atomic[T]` — the
    # lock-free constraint is now enforced by which AtomicX classes
    # exist (no AtomicFloat32 / AtomicString / etc. ship). E2050 /
    # E2059 are dead — keep the catalog entries (other diagnostics
    # in the family may share the family slug) but skip the calls.
    _check_cxxcondvar_wait_args(program, src)

    # Signatures off the node index, bodies off `executable_bodies` (Phase 7 of
    # 11, step 14). The class-by-class loop this replaces read METHOD and INIT
    # signatures and bodies only: a CONVERSIONS operator's FROM parameter, return
    # and body, a CLEANUP body and an INTERFACE signature were never checked.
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
    # DEAD-CANDIDATE 2026-10-09 — the class-by-class loop replaced above.


#     for c in program.classes:
#         # Field declarations.
#         for f in c.fields:
#             tag = _has_disallowed_shape(f.type)
#             if tag:
#                 _fire_2054(f.type, src, "field", f.type)
#
#         # INIT and METHOD signatures + bodies.
#         # MIXED on purpose: INITs and methods are walked together because the
#         # `_cxx*`-shape rule applies to every signature alike. Inferred
#         # `list[InitDecl]` from the first append, which then rejected
#         # `c.methods` and made `m.return_name` unreachable to the checker.
#         all_methods: list = []
#         if c.init is not None:
#             all_methods.append(c.init)
#         all_methods.extend(getattr(c, "extra_inits", []) or [])
#         all_methods.extend(c.methods)
#         for m in all_methods:
#             scope: dict[str, "TypeRef"] = {}
#             for p in m.params:
#                 if _has_disallowed_shape(p.type):
#                     _fire_2054(p.type, src, "param", p.type)
#                 scope[p.name] = p.type
#
#             # Return type — by-value `_cxx*` returns are forbidden for
#             # the non-copyable underlying types (std::mutex,
#             # std::condition_variable, std::atomic, std::thread).
#             # Value-typed `_cxx*` (`_cxxstring`) ARE copyable
#             # std::string / std::vector under the hood; returning them
#             # by value is sound and is how the kernel `String.data()`
#             # method bridges to the std::exception integration in Error.
#             return_type = getattr(m, "return_type", None)
#             if return_type is not None:
#                 if (_is_cxx_type(return_type)
#                         and return_type.name not in _CXX_VALUE_TYPES):
#                     _fire_2054(return_type, src, "return", return_type)
#                 elif _has_disallowed_shape(return_type):
#                     _fire_2054(return_type, src, "return", return_type)
#             for extra in (getattr(m, "extra_returns", None) or []):
#                 if extra.type is not None:
#                     if (_is_cxx_type(extra.type)
#                             and extra.type.name not in _CXX_VALUE_TYPES):
#                         _fire_2054(extra.type, src, "return", extra.type)
#                     elif _has_disallowed_shape(extra.type):
#                         _fire_2054(extra.type, src, "return", extra.type)
#             if getattr(m, "return_name", None) and return_type is not None:
#                 scope[m.return_name] = return_type
#
#             _walk_block(m.body, c, src, scope)


def _check_signature(m, src: str) -> None:
    """E2054 on one signature: its parameters (an operator's FROM parameter
    among them) and its returns."""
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
    """Dispatch each statement in `stmts` to `_check_stmt`."""
    for s in stmts:
        _check_stmt(s, c, src, scope)


def _fire_2054(node, src: str, situation: str, tref) -> None:
    """E2054 with a real location.

    All ten call sites reported `(src, 0, 0)` — no line, no column, no node —
    so the developer got a FILENAME and nothing else, for an error about a
    specific field / parameter / return / local. `src` is the PROGRAM
    source_file, which is EMPTY on a multi-file module, so even the filename
    was often absent. Every site had the offending node in hand the whole time.

    `node` is the subject to underline (the TypeRef, or the statement for an
    assignment); `tref` is the type whose name goes in the detail. Multi-line
    subjects fall back to a point — a caret spanning a whole statement reads
    worse than none. (2026-09-03.)"""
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
    """Check a single statement for E2054 violations and recurse into
    nested blocks. Tracks the local-name → TypeRef map in `scope` so
    AssignStmt/SelfAssignStmt LHS types can be resolved."""
    # A LAMBDA's statement body declares locals like any block; it was never
    # walked (Phase 7 of 11, step 14). It sees the enclosing scope, in a copy.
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
    # does not leak (Phase 7 of 11, step 14). The per-kind list this replaces
    # skipped VALUE MATCH, WHEN IMPLEMENTS, REPEAT, UNTIL, DO-WHILE, the N-D FOR,
    # a bare block, SYNCHRONIZED, UNSAFE, CONCURRENT and PARALLEL.
    for block in statement_blocks(s):
        _walk_block(block, c, src, dict(scope))
    # DEAD-CANDIDATE 2026-10-09 — the per-kind branches replaced above.
    # if isinstance(s, IfStmt):
    #     _walk_block(s.if_clause.body, c, src, dict(scope))
    #     for clause in s.elif_clauses:
    #         _walk_block(clause.body, c, src, dict(scope))
    #     if s.else_body:
    #         _walk_block(s.else_body, c, src, dict(scope))
    #     return
    # if isinstance(s, WhileStmt):
    #     _walk_block(s.body, c, src, dict(scope))
    #     return
    # if isinstance(s, ForStmt):
    #     # `var` is the loop counter (an integer-typed local); add it to
    #     # the scope so the body's diagnostics see it. `_cxxmutex` cannot
    #     # be a ForStmt counter type, so this never permits a violation.
    #     nested = dict(scope)
    #     _walk_block(s.body, c, src, nested)
    #     return
    # if isinstance(s, (ForInStmt, ForEachStmt, LoopIterStmt)):
    #     _walk_block(s.body, c, src, dict(scope))
    #     return
    # if isinstance(s, CStyleForStmt):
    #     nested = dict(scope)
    #     if isinstance(s.init, VarDecl):
    #         nested[s.init.name] = s.init.type
    #     _walk_block(s.body, c, src, nested)
    #     return
    # if isinstance(s, MatchStmt):
    #     for arm in s.when_clauses:
    #         _walk_block(arm.body, c, src, dict(scope))
    #     if s.none_body:
    #         _walk_block(s.none_body, c, src, dict(scope))
    #     return
    # if isinstance(s, TryStmt):
    #     _walk_block(s.body, c, src, dict(scope))
    #     for handler in s.catch_clauses:
    #         _walk_block(handler.body, c, src, dict(scope))
    #     if s.finally_body:
    #         _walk_block(s.finally_body, c, src, dict(scope))
    #     return


def _lambda_bodies(node) -> list:
    """The statement bodies of the LAMBDAs in `node`'s expressions — not those
    nested inside its blocks, which are reached when those statements are."""
    out: list = []
    stack = list(expression_children(node))
    while stack:
        e = stack.pop()
        if isinstance(e, LambdaExpr) and isinstance(getattr(e, "body", None), list):
            out.append(e.body)
        stack.extend(expression_children(e))
    return out
