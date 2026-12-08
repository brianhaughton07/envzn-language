# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/unsafe_access_diagnostics.py — UNSAFE-block access gate
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.unsafe_access_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A FOREIGN_TYPE handle (`FOREIGN_TYPE BIND (struct addrinfo) AddrInfo
#   { ... }`) lowers to a raw C-struct pointer. Reading a field through it
#   (`res.ai_family` → `(res)->ai_family`) is a memory-unsafe operation: the
#   pointer's validity and the referent's lifetime are not tracked by the
#   compiler. This pass requires every such field access to sit lexically
#   inside an `UNSAFE { ... }` block — a bare access outside one is E3036.
#
#   Mirrors `mutex_data_access_diagnostics.py`'s SYNCHRONIZED-context gate:
#   an `in_unsafe` flag is threaded through the statement walk, set True
#   inside an `UnsafeStmt` body and reset across a PARALLEL task boundary
#   (a spawned task does not inherit the lexical UNSAFE scope). A CONCURRENT
#   body keeps the enclosing flag.
#   The check is conservative — an unresolved receiver does not fire.
# ─────────────────────────────────────────────────────────────────────────────
"""FOREIGN_TYPE-handle field-access gate — fires E3036 when a field of a
FOREIGN_TYPE handle is read or written outside any enclosing `UNSAFE { … }`
block."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces, primitives
from compiler.common.resolved_type import KERNEL_MODULE
from compiler.analyze.control_flow_scope import (
    executable_bodies,
    expression_children,
    statement_expressions,
    index_for,
    owner_params,
    statement_blocks,
)
from compiler.common.ast_nodes import (
    ConcurrentStmt,
    ExprStmt,
    FieldAccess,
    IfStmt,
    IsValidExpr,
    LambdaExpr,
    MethodCallExpr,
    MethodDecl,
    MultiReturnStmt,
    NoneLit,
    OpaqueReceiver,
    PanicStmt,
    ParallelStmt,
    ReturnStmt,
    SelfAssignStmt,
    SelfRef,
    UnreachableStmt,
    UnsafeStmt,
    VarDecl,
    VarRef,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_unsafe_access(program: "Program", src: str = "", index=None) -> None:
    """Does:    gates FOREIGN_TYPE typed handles: confines them to UNSAFE-block locals and
             requires every field access through one, and every `opaque[H]` box or unbox of
             one, to sit lexically inside an `UNSAFE { ... }` block. First, in every METHOD,
             checks that an `UNSAFE.HANDLE` field is not overwritten while it may be open.
    When:    the analyzer pipeline's unsafe-access pass (pipeline_definition); also
             test_unsafe_access, test_foreign_proofs and test_concurrency_family_reach.
    Expects: program: the analyzed Program; its `foreign_type_binds` of kind "concrete" are
             the typed handles. src: the fallback source file. index: the node index, or None
             to build one.
    Returns: nothing.
    Mutates: the verdict ledger: HANDLE_FIELD_RELEASED through _check_handle_field_overwrite,
             and HANDLE_CONFINED through _vouch_confined once the pass completes.
    Fails:   only checks handle-field overwrites and vouches when the program declares no
             typed handle. A receiver whose type cannot be resolved does not fire.
    Errors:  E3053 (through _check_handle_field_overwrite) for an UNSAFE.HANDLE field
             overwritten while it may still be open; E3037 (through _check_confinement) for a
             handle that escapes confinement; E3036 for a handle field access outside UNSAFE;
             E3050 for `opaque[H]` over a handle outside UNSAFE. Each is fatal, so the build
             fails. With no CES engine, a ValueError.

    Walks every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    CLEANUP. Local types are
    seeded from the body's parameters and VarDecls; class field types come from the
    program's class table. Every finding names its own class's file. FOREIGN BIND signatures
    are exempt from confinement: that is the whole point of the boundary.
    """
    index = index_for(program, index, src)
    # E3053: an UNSAFE.HANDLE field overwritten in a METHOD while it may still be open.
    for owner, c, _body in executable_bodies(index):
        if isinstance(owner, MethodDecl):
            _check_handle_field_overwrite(program, owner, c, getattr(c, "source_file", "") or src)
    handle_names = frozenset(
        tb.name
        for tb in getattr(program, "foreign_type_binds", [])
        if getattr(tb, "kind", None) == "concrete"
    )
    if not handle_names:
        _vouch_confined(program)
        return  # no typed handles → nothing to gate
    # Confinement (E3037): a typed handle may not be a class field, a method
    # parameter, or a return type — it is confined to UNSAFE-block locals so a
    # raw C pointer cannot escape into long-lived storage or across a method
    # boundary. FOREIGN BIND signatures (program.foreigns) are exempt — that
    # is the whole point of the boundary; only regular Envzn methods/fields
    # are checked. (UNSAFE.MUTEX / CONDVAR are out of scope — the kernel's
    # concurrency primitives legitimately hold them as fields.)
    index = index_for(program, index, src)
    _check_confinement(program, handle_names, src, index)
    field_types = _build_field_type_index(program)
    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP. Every
    # finding names its own class's file.
    for owner, c, body in executable_bodies(index):
        local_types: dict[str, object] = {}
        for p in owner_params(owner):
            ptype = getattr(p, "type", None)
            if ptype is not None:
                local_types[p.name] = ptype
        _walk_stmts(
            body,
            getattr(c, "source_file", "") or src,
            c,
            field_types,
            handle_names,
            local_types,
            in_unsafe=False,
        )
    _vouch_confined(program)


def _vouch_confined(program) -> None:
    """Does:    vouches HANDLE_CONFINED on every FOREIGN_TYPE bind that owes it: the positive
             branch).
    When:    diagnose_unsafe_access, when it returns, with or without typed handles.
    Expects: program: the Program, possibly carrying a verdict_ledger.
    Returns: nothing.
    Mutates: the verdict ledger, recording the claim with source "unsafe_access".
    Fails:   does nothing when there is no ledger.
    Errors:  none of its own; an error from vouch propagates.

    E3037 and E3050 are fatal, so a pass that returns has found every typed handle confined
    to UNSAFE-block locals and the `opaque` boundary. An untyped (`void *`) FOREIGN_TYPE is
    confined by no rule, and owes it vacuously.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    from compiler.analyze.acceptance.obligations import HANDLE_CONFINED
    from compiler.analyze.acceptance.proof import vouch

    for tb in getattr(program, "foreign_type_binds", None) or []:
        if ledger.has_entry(tb) and ledger.entry_of(tb).owes(HANDLE_CONFINED.name):
            vouch(program, tb, HANDLE_CONFINED, "unsafe_access")


def _check_handle_field_overwrite(program, method, c, src: str) -> None:
    """Does:    rejects a METHOD's write of a value into an `UNSAFE.HANDLE` field of its class
             while the field may still hold an open handle, and vouches HANDLE_FIELD_RELEASED
             on every such write it proves safe.
    When:    diagnose_unsafe_access, once per METHOD, before the FOREIGN_TYPE checks.
    Expects: program: the Program, possibly carrying a verdict_ledger. method: a MethodDecl
             (never INIT, CLEANUP or a CONVERSIONS operator). c: its ClassDecl. src: the
             class's source file.
    Returns: nothing.
    Mutates: the verdict ledger: HANDLE_FIELD_RELEASED on each write proven safe.
    Fails:   never fires on a write it cannot judge. It judges only writes on the method's
             straight-line path: top-level statements and the arms of IF statements. A write
             inside any other compound statement (a loop, MATCH, TRY, UNSAFE, SYNCHRONIZED,
             a block), and every write after such a statement that writes the field or calls a
             releasing method, is neither reported nor vouched. A write to an inherited field
             and a write inside a LAMBDA are not seen.
    Errors:  E3053, fatal, so the build fails. With no CES engine, a ValueError.

    On entry to the method every handle field may be open. A field is known released after:
    a write of EMPTY into it; a statement-level call of a releasing method of the same class;
    the ELSE side of `IF .f IS VALID` (and the THEN side of `IF .f IS NOT VALID`); and an IF
    whose every arm that falls through leaves it released, so `IF .f IS VALID THEN { RETURN
    (FAILURE(…)) }` releases it for what follows. A releasing method is a METHOD of the same
    class whose last top-level statement writes EMPTY into the field, or whose last top-level
    statement is `IF .f IS VALID THEN { … }` with no other arm and a THEN body that ends by
    writing EMPTY into the field. A write of any other value leaves the field open.
    """
    handle_fields = {
        f.name
        for f in c.fields
        if f.type.name == "HANDLE" and "UNSAFE" in (f.type.runtime_adjectives or ())
    }
    if not handle_fields:
        return
    ledger = getattr(program, "verdict_ledger", None)

    def _empty_write(stmt, field: str) -> bool:
        """Does:    tests whether a statement writes EMPTY into the field `field`.
        When:    _releases and _scan.
        Expects: stmt: a statement. field: a handle field's name.
        Returns: True for a chain-free `.field = EMPTY`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (
            isinstance(stmt, SelfAssignStmt)
            and stmt.field == field
            and not stmt.chain
            and isinstance(stmt.expr, NoneLit)
        )

    def _tested_field(cond) -> "tuple[str, bool] | None":
        """Does:    reads `.f IS VALID` / `.f IS NOT VALID` on a handle field.
        When:    _releases and _scan, on an IF's first condition.
        Expects: cond: a condition expression.
        Returns: (field, negated) for such a test; None for any other condition.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if not isinstance(cond, IsValidExpr):
            return None
        subject = cond.expr
        if (
            isinstance(subject, FieldAccess)
            and isinstance(subject.obj, SelfRef)
            and subject.field in handle_fields
        ):
            return subject.field, cond.negated
        return None

    def _releases(m) -> set:
        """Does:    names the handle fields a METHOD of this class leaves released.
        When:    once per METHOD of the class, building `releasers`.
        Expects: m: a MethodDecl of the class.
        Returns: the fields whose release the method's last top-level statement guarantees
                 (the narrow forms in the enclosing docstring); empty otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        body = m.body or []
        if not body:
            return set()
        last = body[-1]
        released = {f for f in handle_fields if _empty_write(last, f)}
        if isinstance(last, IfStmt) and not last.elif_clauses and not last.else_body:
            tested = _tested_field(last.if_clause.cond)
            then_body = last.if_clause.body or []
            if tested is not None and not tested[1] and then_body:
                if _empty_write(then_body[-1], tested[0]):
                    released.add(tested[0])
        return released

    releasers = {m.name: _releases(m) for m in c.methods if isinstance(m, MethodDecl)}

    def _released_by_call(stmt) -> set:
        """Does:    names the fields a statement-level call of a releasing method releases.
        When:    _scan and _touches.
        Expects: stmt: a statement.
        Returns: the releasing method's fields for an ExprStmt calling a method of SELF;
                 empty otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if not isinstance(stmt, ExprStmt) or not isinstance(stmt.expr, MethodCallExpr):
            return set()
        call = stmt.expr
        if not isinstance(call.obj, SelfRef):
            return set()
        return releasers.get(call.method, set())

    def _touches(block) -> set:
        """Does:    names the handle fields a block writes or releases by call, at any depth.
        When:    _scan, on a compound statement it does not judge.
        Expects: block: a statement list.
        Returns: the field names.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        found: set = set()
        for stmt in block or []:
            if isinstance(stmt, SelfAssignStmt) and stmt.field in handle_fields:
                found.add(stmt.field)
            found |= _released_by_call(stmt)
            for inner in statement_blocks(stmt):
                found |= _touches(inner)
        return found

    def _fire(stmt, field: str) -> None:
        """Does:    reports E3053 on a write of an UNSAFE.HANDLE field that may still be open.
        When:    _scan, on such a write.
        Expects: stmt: the SelfAssignStmt. field: its field.
        Returns: never.
        Mutates: nothing.
        Fails:   never returns.
        Errors:  E3053, fatal, so the build fails. With no CES engine, a ValueError.
        """
        line = getattr(stmt, "line", 0)
        if ces._ces:
            ces._ces.report_fatal(
                3053,
                src,
                line,
                0,
                at=stmt,
                detail=(
                    f"`.{field}` may still hold an open handle here; release it, or FAIL when "
                    f"it IS VALID, before writing it"
                ),
            )
        raise ValueError(
            f"line {line}: `.{field}` is overwritten while it may still hold an open "
            f"handle — see E3053."
        )

    def _scan(block, state: dict) -> "dict | None":
        """Does:    walks a statement list in order, judging each handle-field write.
        When:    the enclosing function, on the method body; itself, on each IF arm.
        Expects: block: a statement list. state: field -> True (released), False (may be
                 open) or None (not judged).
        Returns: the state at the block's end; None when the block always ends in RETURN,
                 PANIC or UNREACHABLE.
        Mutates: the verdict ledger (HANDLE_FIELD_RELEASED); `state` is copied, not changed.
        Fails:   never quietly; see the enclosing function's limits.
        Errors:  E3053 through _fire.
        """
        state = dict(state)
        for stmt in block or []:
            if isinstance(stmt, (ReturnStmt, MultiReturnStmt, PanicStmt, UnreachableStmt)):
                return None
            if isinstance(stmt, SelfAssignStmt) and stmt.field in handle_fields:
                if stmt.chain:
                    continue
                if isinstance(stmt.expr, NoneLit):
                    state[stmt.field] = True
                    continue
                verdict = state[stmt.field]
                if verdict is False:
                    _fire(stmt, stmt.field)
                if verdict is True and ledger is not None and ledger.has_entry(stmt):
                    from compiler.analyze.acceptance.obligations import HANDLE_FIELD_RELEASED
                    from compiler.analyze.acceptance.proof import vouch

                    if ledger.entry_of(stmt).owes(HANDLE_FIELD_RELEASED.name):
                        vouch(program, stmt, HANDLE_FIELD_RELEASED, "unsafe_access")
                state[stmt.field] = False
                continue
            for field in _released_by_call(stmt):
                state[field] = True
            if isinstance(stmt, IfStmt):
                tested = _tested_field(stmt.if_clause.cond)
                then_state, other_state = dict(state), dict(state)
                if tested is not None:
                    then_state[tested[0]] = tested[1]
                    other_state[tested[0]] = not tested[1]
                exits = [_scan(stmt.if_clause.body, then_state)]
                exits += [_scan(clause.body, other_state) for clause in stmt.elif_clauses]
                exits.append(_scan(stmt.else_body, other_state) if stmt.else_body else other_state)
                live = [e for e in exits if e is not None]
                if not live:
                    return None
                for field in handle_fields:
                    seen = [e[field] for e in live]
                    if False in seen:
                        state[field] = False
                    elif None in seen:
                        state[field] = None
                    else:
                        state[field] = True
                continue
            for inner in statement_blocks(stmt):
                for field in _touches(inner):
                    state[field] = None
        return state

    _scan(method.body, {f: False for f in handle_fields})


def _is_opaque_backing(chain) -> bool:
    """Does:    tests whether a member belongs to `opaque`'s backing PRIMITIVE class, or to a
             module's host of its generic instances (`template_id` = `ENVZN:Opaque`).
    When:    _check_confinement, to exempt those members' signatures.
    Expects: chain: the member's declaration chain from the node index, or None.
    Returns: True when a ClassDecl in the chain is the backing primitive or one of its
             instance hosts; False otherwise, and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Those members ARE the confinement boundary — `wrap[H]` takes the handle in, `unwrap[H]` /
    `peek[H]` hand it back inside the caller's UNSAFE block (I.I.viii (c.i)) — so a handle
    in their signatures escapes nothing.
    """
    backing = primitives.backing_class("opaque")
    for d in chain or ():
        if type(d).__name__ != "ClassDecl":
            continue
        if getattr(d, "is_primitive", False) and getattr(d, "name", None) == backing:
            return True
        if getattr(d, "template_id", None) == f"{KERNEL_MODULE}:{backing}":
            return True
    return False


def _check_confinement(program, handle_names: frozenset, src: str, index=None) -> None:
    """Does:    rejects a typed FOREIGN_TYPE handle that escapes its UNSAFE-block confinement:
             as a class data field, a parameter, a return or an extra return.
    When:    diagnose_unsafe_access, before walking the bodies.
    Expects: program: the Program. handle_names: the typed-handle names. src: the fallback
             source file. index: the node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never quietly. The members of `opaque` (_is_opaque_backing) are skipped, and a
             handle the C catalog classifies as a scalar (`nfds_t`) may be a parameter or a
             return, never a field.
    Errors:  E3037 for the first escape, through the nested _fire; fatal, so the build fails.
             With no CES engine, a ValueError.

    Reads every declaration that can carry a handle across a boundary off the node index: a
    class's fields, and the parameters and returns of every METHOD, INIT, CONVERSIONS
    operator and INTERFACE signature. FOREIGN BIND declarations are not among them, so they are
    exempt. (UNSAFE.MUTEX / CONDVAR are out of scope — the kernel's concurrency primitives
    legitimately hold them as fields.)
    """

    def _is_handle(t) -> bool:
        """Does:    tests whether a type names a typed FOREIGN_TYPE handle.
        When:    the field check, and _escapes_by_call.
        Expects: t: a TypeRef, or None.
        Returns: True when its name is in handle_names; False otherwise and for None.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return t is not None and getattr(t, "name", None) in handle_names

    # A FOREIGN_TYPE the C catalog classifies as a SCALAR (`nfds_t`) is a number, not a
    # pointer: nothing dangles, so it may cross a method boundary as a parameter or a return.
    # It stays out of class fields, so the field
    # check below keeps `_is_handle`.
    scalar_names = frozenset(
        tb.name
        for tb in getattr(program, "foreign_type_binds", None) or []
        if getattr(tb, "category", None) == "scalar"
    )

    def _escapes_by_call(t) -> bool:
        """Does:    tests whether a parameter or return type carries a handle that may not cross
                 a method boundary.
        When:    the parameter, return and extra-return checks.
        Expects: t: a TypeRef, or None.
        Returns: True for a typed handle the C catalog does not classify as a scalar; False
                 otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return _is_handle(t) and getattr(t, "name", None) not in scalar_names

    def _fire(line: int, at=None, file: str = "") -> None:
        """Does:    reports E3037, a handle escaping confinement.
        When:    each escape the enclosing checks find.
        Expects: line: the declaration's line. at: the node to span, or None. file: the entry's
                 source file, or "" for `src`.
        Returns: never.
        Mutates: nothing.
        Fails:   never returns.
        Errors:  E3037, fatal, so the build fails. With no CES engine, a ValueError.
        """
        if ces._ces:
            ces._ces.report_fatal(3037, file or src, line, at=at)
        else:
            raise ValueError(
                f"line {line}: FOREIGN_TYPE handle escapes UNSAFE confinement "
                f"(field / method param / return) — see E3037."
            )

    # Every declaration that can carry a handle across a boundary: a class's
    # fields, and the parameters and returns of every METHOD, INIT, CONVERSIONS
    # operator and INTERFACE signature — read off the node index.
    index = index_for(program, index, src)
    for entry in index.nodes_of_kind("ClassDecl"):
        for f in getattr(entry.node, "fields", None) or []:
            if _is_handle(getattr(f, "type", None)):
                _fire(getattr(f, "line", 0), at=f, file=entry.source_file)
    for entry in index.nodes_of_kind(("MethodDecl", "InitDecl", "ConversionOp", "MethodSig")):
        m = entry.node
        if _is_opaque_backing(entry.declaration_chain):
            continue  # the boundary itself: opaque.wrap/unwrap/peek[H]
        for p in owner_params(m):
            if _escapes_by_call(getattr(p, "type", None)):
                _fire(getattr(p, "line", 0) or getattr(m, "line", 0), at=p, file=entry.source_file)
        if _escapes_by_call(getattr(m, "return_type", None)):
            _fire(getattr(m, "line", 0), at=m, file=entry.source_file)
        for er in getattr(m, "extra_returns", None) or []:
            if _escapes_by_call(getattr(er, "type", None)):
                _fire(getattr(m, "line", 0), at=m, file=entry.source_file)


def _build_field_type_index(program) -> dict:
    """Does:    maps each class to its fields' declared types.
    When:    diagnose_unsafe_access, before walking the bodies, so _resolve_type can type a
             `.field` receiver.
    Expects: program: the Program.
    Returns: {class name: {field name: TypeRef}}; untyped fields are left out.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    idx: dict[str, dict[str, object]] = {}
    for c in program.classes:
        idx[c.name] = {}
        for f in getattr(c, "fields", None) or []:
            ftype = getattr(f, "type", None)
            if ftype is not None:
                idx[c.name][f.name] = ftype
    return idx


def _walk_stmts(stmts, src, c, field_types, handle_names, local_types, in_unsafe):
    """Does:    walks a statement list for unsafe handle uses.
    When:    diagnose_unsafe_access, once per body; _walk_stmt, for nested blocks;
             _walk_expr, for a lambda's body.
    Expects: stmts: the statements, possibly empty.
             src: the class's source file. c: the enclosing ClassDecl. field_types: from
             _build_field_type_index. handle_names: the typed-handle names. local_types: the
             body's name -> TypeRef map. in_unsafe: True inside a lexical UNSAFE block.
    Returns: nothing.
    Mutates: local_types, through _walk_stmt.
    Fails:   does nothing for an empty list.
    Errors:  none of its own; E3036 / E3050 from _walk_expr propagate.
    """
    if not stmts:
        return
    for s in stmts:
        _walk_stmt(s, src, c, field_types, handle_names, local_types, in_unsafe)


def _walk_stmt(stmt, src, c, field_types, handle_names, local_types, in_unsafe):
    """Does:    walks one statement: enters UNSAFE, records a VarDecl's type, and visits
             every expression and nested block.
    When:    _walk_stmts, for each statement.
    Expects: stmt: the statement, or None.
             src: the class's source file. c: the enclosing ClassDecl. field_types: from
             _build_field_type_index. handle_names: the typed-handle names. local_types: the
             body's name -> TypeRef map. in_unsafe: True inside a lexical UNSAFE block.
    Returns: nothing.
    Mutates: local_types: a VarDecl's name maps to its declared type, for the rest of the
             body.
    Fails:   does nothing for None.
    Errors:  none of its own; E3036 / E3050 from _walk_expr propagate.

    An UNSAFE body is walked with in_unsafe True. A PARALLEL body is walked with it False (a
    spawned task does not inherit the lexical UNSAFE scope); a CONCURRENT body keeps the
    enclosing flag. Every other statement's expressions and blocks are derived from its
    fields, so a handle field read in any arm, any loop, a VALUE MATCH or a multi-assign is
    checked; a hand-written branch per statement kind misses the shapes it did not name.
    """
    if stmt is None:
        return
    if isinstance(stmt, UnsafeStmt):
        # Enter the UNSAFE block — body sees in_unsafe=True.
        _walk_stmts(
            getattr(stmt, "body", None) or [],
            src,
            c,
            field_types,
            handle_names,
            local_types,
            in_unsafe=True,
        )
        return
    if isinstance(stmt, VarDecl):
        vtype = getattr(stmt, "type", None)
        if vtype is not None:
            local_types[stmt.name] = vtype
        init = getattr(stmt, "init", None)
        if init is not None:
            _walk_expr(init, src, c, field_types, handle_names, local_types, in_unsafe)
        return
    if isinstance(stmt, (ConcurrentStmt, ParallelStmt)):
        # A spawned task is a new thread and does NOT inherit the lexical
        # UNSAFE scope of the enclosing block — reset on a PARALLEL boundary.
        is_parallel = isinstance(stmt, ParallelStmt)
        inner = False if is_parallel else in_unsafe
        _walk_stmts(
            getattr(stmt, "body", None) or [], src, c, field_types, handle_names, local_types, inner
        )
        return
    # Every other statement: its expressions and its blocks, derived from its
    # fields, so a handle field read in any arm, any loop, a VALUE MATCH or a
    # multi-assign is checked. UNSAFE is lexical:
    # these bodies are inside the enclosing UNSAFE block or outside it with it.
    for e in statement_expressions(stmt):
        _walk_expr(e, src, c, field_types, handle_names, local_types, in_unsafe)
    for block in statement_blocks(stmt):
        _walk_stmts(block, src, c, field_types, handle_names, local_types, in_unsafe)


def _walk_expr(expr, src, c, field_types, handle_names, local_types, in_unsafe):
    """Does:    walks an expression and its sub-expressions, rejecting a handle field access
             or an `opaque[H]` box or unbox outside UNSAFE.
    When:    _walk_stmt, for each expression of a statement; itself, for sub-expressions.
    Expects: expr: the expression, or None.
             src: the class's source file. c: the enclosing ClassDecl. field_types: from
             _build_field_type_index. handle_names: the typed-handle names. local_types: the
             body's name -> TypeRef map. in_unsafe: True inside a lexical UNSAFE block.
    Returns: nothing.
    Mutates: nothing; a lambda's body is walked with a copy of local_types.
    Fails:   does nothing for None, or for a receiver _resolve_type cannot type.
    Errors:  E3036 for a field access whose receiver is a typed handle; E3050 for an
             OpaqueReceiver, or a call routed to its `Opaque.wrap[T]` / `unwrap[T]` instance
             (read through `opaque_type_arg`), over a typed handle (I.D.v (c), I.I.viii
             (c.i)). Both only outside UNSAFE, and fatal, so the build fails. With no CES
             engine, a ValueError.

    A LAMBDA's statement body runs when it is called, not where it is written, so it is
    walked outside UNSAFE — like PARALLEL. Sub-expressions are derived from the node's
    fields.
    """
    if expr is None:
        return
    if isinstance(expr, FieldAccess):
        if not in_unsafe:
            recv_type = _resolve_type(expr.obj, c, field_types, local_types)
            if recv_type is not None and getattr(recv_type, "name", None) in handle_names:
                line = getattr(expr, "line", 0)
                if ces._ces:
                    ces._ces.report_fatal(3036, src, line, 0, at=expr)
                else:
                    raise ValueError(
                        f"line {line}: foreign-handle field access outside "
                        f"UNSAFE block — see E3036."
                    )
    # E3050 — `opaque[H]->wrap/unwrap` over a typed FOREIGN_TYPE handle lives
    # where the handle lives: inside UNSAFE (I.D.v (c), I.I.viii (c.i)).
    # Run 2 sees the call ROUTED to its `Opaque.wrap[T]` / `unwrap[T]` instance
    # (analyze/templates/methods.py), which keeps the T as written in
    # `opaque_type_arg`; the receiver is no longer an OpaqueReceiver.
    routed = (
        getattr(expr, "opaque_type_arg", None) if not isinstance(expr, OpaqueReceiver) else None
    )
    if (isinstance(expr, OpaqueReceiver) or routed is not None) and not in_unsafe:
        type_arg = getattr(expr, "type_arg", None) if routed is None else routed
        if getattr(type_arg, "name", None) in handle_names:
            line = getattr(expr, "line", 0)
            if ces._ces:
                ces._ces.report_fatal(
                    3050,
                    src,
                    line,
                    0,
                    at=expr,
                    detail=(
                        f"`{type_arg.name}` is a FOREIGN_TYPE handle; box or "
                        f"unbox it inside the UNSAFE block that holds it"
                    ),
                )
            else:
                raise ValueError(
                    f"line {line}: opaque[...] over a FOREIGN_TYPE handle outside "
                    f"an UNSAFE block — see E3050."
                )
    # Every sub-expression, derived from the node's fields. A LAMBDA's statement
    # body runs when it is called, not where it is written, so it is walked
    # outside UNSAFE — like PARALLEL.
    for e in expression_children(expr):
        _walk_expr(e, src, c, field_types, handle_names, local_types, in_unsafe)
    if isinstance(expr, LambdaExpr) and isinstance(getattr(expr, "body", None), list):
        _walk_stmts(
            expr.body, src, c, field_types, handle_names, dict(local_types), in_unsafe=False
        )


def _resolve_type(expr, c, field_types: dict, local_types: dict):
    """Does:    types a receiver expression for the handle check.
    When:    _walk_expr, on a field access's receiver.
    Expects: expr: the receiver. c: the enclosing ClassDecl, or None. field_types: from
             _build_field_type_index. local_types: the body's name -> TypeRef map.
    Returns: a VarRef's local or parameter type; a `.field` (on SELF) field's declared type;
             None for anything else or an unknown name.
    Mutates: nothing.
    Fails:   returns None, so an unresolved receiver does not fire.
    Errors:  never.
    """
    if isinstance(expr, VarRef):
        return local_types.get(expr.name)
    if isinstance(expr, FieldAccess) and isinstance(expr.obj, SelfRef):
        if c is not None:
            return field_types.get(c.name, {}).get(expr.field)
    return None
