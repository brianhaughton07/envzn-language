# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/mutex_data_access_diagnostics.py — guarded-data access gate
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.mutex_data_access_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Data a lock guards is reachable only while a lock is held. Two kinds of
#   field are guarded:
#
#   - `Mutex[T].data`. `Mutex[T]` (Mutex.ev) bundles a Lock with typed data,
#     and the type itself declares the guard: `mutex.data` outside any
#     `SYNCHRONIZED { … }` block is E4110.
#   - A field its class touches under SYNCHRONIZED. The guard is inferred from
#     the class, with no keyword: a field that some METHOD reads or writes
#     inside a `SYNCHRONIZED <lock> { … }` block is guarded, and a METHOD that
#     reads or writes it outside every SYNCHRONIZED block is E4110. INIT and
#     CLEANUP are exempt (no second thread holds the object yet, or still).
#     Exempt too are Atomic fields, the lock fields themselves, and fields no
#     METHOD writes (assigns, or calls a method through), which cannot race
#     after construction. See _guarded_fields.
#
#   The check is "inside ANY SYNCHRONIZED block", not "inside SYNCHRONIZED on
#   THIS lock": matching the lock would need identity matching across
#   SYNCHRONIZED subject expressions. The simpler check still catches "no lock
#   taken at all" by construction.
#
#   The same walk warns (W10099) on a call that may block, written directly
#   inside a SYNCHRONIZED block: every other thread that needs the lock waits
#   for as long as the call does. See _BLOCKING_CALLS.
#
# ── Hardcoded names ──────────────────────────────────────────────────────────
#   The Mutex rule keys off the type name `Mutex` and the field name `data`,
#   parallel to the R6 / R7 rules (concurrent_scope_diagnostics.py) that name
#   `Task` and `Future`. The lock, Atomic and blocking-call sets name kernel
#   classes the same way.
# ─────────────────────────────────────────────────────────────────────────────
"""Guarded-data access gate — fires E4110 when `mutex.data`, or a field its class
touches under SYNCHRONIZED, is read or written outside any enclosing `SYNCHRONIZED
{ … }` block; warns W10099 on a blocking call inside one."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.analyze.templates import uses as template_uses
from compiler.analyze.control_flow_scope import (
    executable_bodies,
    expression_children,
    is_statement_node,
    statement_expressions,
    index_for,
    owner_params,
    statement_blocks,
)
from compiler.common.ast_nodes import (
    ConcurrentStmt,
    FieldAccess,
    LambdaExpr,
    MethodCallExpr,
    MethodDecl,
    ParallelStmt,
    SelfAssignStmt,
    SelfRef,
    SynchronizedStmt,
    VarDecl,
    VarRef,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


# The kernel's lock classes: a field of one is the guard, never guarded data.
_LOCK_CLASSES = frozenset({"Lock", "Mutex", "ThreadCondition"})

# The kernel methods that may block the calling thread, by class: a channel send or
# receive (counted whatever the channel's policy, which is a runtime value), a thread
# join, a future's wait and a pool's idle wait. ThreadCondition.wait / waitFor is left
# out: called under SYNCHRONIZED it is the condition-variable pattern and releases the
# lock while it sleeps, and the pass cannot tell whether the condition's partner lock is
# the one the block holds, so every such wait is exempt.
_BLOCKING_CALLS = frozenset(
    {
        ("Channel", "send"),
        ("Channel", "receive"),
        ("ChannelHandle", "send"),
        ("Subscription", "receive"),
        ("RawThread", "join"),
        ("Future", "await"),
        ("WorkerPool", "awaitIdle"),
    }
)


def diagnose_mutex_data_access(program: "Program", src: str = "", index=None) -> None:
    """Does:    rejects a read or write of guarded data outside any enclosing `SYNCHRONIZED
             { … }` block: `mutex.data` on a `Mutex[T]`-typed receiver, anywhere; or, in a
             METHOD, a field of its own class that _guarded_fields infers is guarded. Warns on a
             blocking kernel call written directly inside a SYNCHRONIZED block.
    When:    the analyzer pipeline's mutex data-access pass (pipeline_definition).
    Expects: program: the analyzed Program, with its verdict ledger open. src: the source file,
             or "". index: the shared node index, or None to build one.
    Returns: nothing.
    Mutates: the verdict ledger: MUTEX_DATA_IN_SYNCHRONIZED is discharged on each read of a
             guarded field inside SYNCHRONIZED in a METHOD (through _walk_expr).
    Fails:   reports nothing when no CES engine is active; a receiver whose type it cannot resolve
             is not checked (see _resolve_type). INIT, extra INIT, CONVERSIONS operator and CLEANUP
             bodies are walked for `mutex.data` and blocking calls, but not for guarded fields.
    Errors:  E4110 at the first unguarded access, fatal, so the build fails; the detail names the
             field when it is an inferred guard. W10099 per blocking call under a lock. Each
             finding names its own class's file.

    Scope is `control_flow_scope.executable_bodies` — METHOD, INIT, extra INIT,
    CONVERSIONS operator and CLEANUP. Local types come from the owner's parameters and the
    VarDecls the walk passes; field types from the program's class table. A class's guarded
    set is computed once, when the walk reaches its first body.
    """
    field_types = _build_field_type_index(program)
    index = index_for(program, index, src)
    guarded_class = None
    class_guarded: frozenset[str] = frozenset()
    for owner, c, body in executable_bodies(index):
        if c is not guarded_class:
            guarded_class = c
            class_guarded = _guarded_fields(c)
        guarded = class_guarded if isinstance(owner, MethodDecl) else frozenset()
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
            local_types,
            in_synchronized=False,
            guarded=guarded,
            program=program,
        )


def _guarded_fields(c) -> frozenset[str]:
    """Does:    infers which fields of a class a lock guards: those some METHOD reads or writes
             inside a SYNCHRONIZED block.
    When:    diagnose_mutex_data_access, once per class; concurrency_proofs, which leaves a
             guarded field's read in a METHOD for this pass to prove.
    Expects: c: a ClassDecl.
    Returns: the names of every SELF field (`.f`, or `.f = …`) touched inside a SYNCHRONIZED body
             of a METHOD, less: a field of an Atomic class (AtomicBoolean, AtomicInt64, …); a
             field of a lock class (Lock, Mutex, ThreadCondition); and a field no METHOD writes,
             by assigning it or calling a method through it, which cannot race once INIT is done.
    Mutates: nothing.
    Fails:   never. INIT, extra INIT, CONVERSIONS operator and CLEANUP bodies are not read. A
             PARALLEL body and a LAMBDA's statement body count as outside the lock, as in the
             walk. A field of a SHARED class whose own methods lock is not told apart: it is
             guarded like any other.
    Errors:  never.
    """
    touched: set[str] = set()
    written: set[str] = set()
    work: list[tuple[object, bool]] = [(s, False) for m in c.methods for s in (m.body or [])]
    while work:
        node, held = work.pop()
        if isinstance(node, SynchronizedStmt):
            work.extend((s, True) for s in node.body or [])
            continue
        if isinstance(node, ParallelStmt):
            work.extend((s, False) for s in node.body or [])
            continue
        if isinstance(node, SelfAssignStmt):
            written.add(node.field)
            if held:
                touched.add(node.field)
        elif isinstance(node, FieldAccess) and isinstance(node.obj, SelfRef):
            if held:
                touched.add(node.field)
        elif isinstance(node, MethodCallExpr):
            # A call through `.f` (or `.f.g`) may change what `.f` holds.
            receiver = node.obj
            while isinstance(receiver, FieldAccess) and not isinstance(receiver.obj, SelfRef):
                receiver = receiver.obj
            if isinstance(receiver, FieldAccess):
                written.add(receiver.field)
        if isinstance(node, LambdaExpr) and isinstance(node.body, list):
            work.extend((s, False) for s in node.body)
        if is_statement_node(node):
            work.extend((e, held) for e in statement_expressions(node))
            work.extend((s, held) for block in statement_blocks(node) for s in block)
        else:
            work.extend((e, held) for e in expression_children(node))
    exempt = set()
    for f in c.fields:
        cls = template_uses.head(f.type).rsplit(":", 1)[-1]
        if cls.startswith("Atomic") or cls in _LOCK_CLASSES or f.name not in written:
            exempt.add(f.name)
    return frozenset(touched - exempt)


def _build_field_type_index(program) -> dict:
    """Does:    indexes every class's declared field types.
    When:    diagnose_mutex_data_access, once, so the walker can resolve SelfRef-rooted `.field`
             accesses against the receiver class.
    Expects: program: the analyzed Program.
    Returns: class name -> {field name -> TypeRef}; a field with no type is left out.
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


def _walk_stmts(
    stmts,
    src: str,
    c,
    field_types: dict,
    local_types: dict,
    in_synchronized: bool,
    guarded: frozenset[str],
    program,
) -> None:
    """Does:    walks a statement list, checking each statement's guarded-data accesses and
             blocking calls.
    When:    diagnose_mutex_data_access, per executable body; _walk_stmt and _walk_expr, for nested
             blocks.
    Expects: stmts: a statement list, or None. src: the class's source file. c: the enclosing
             ClassDecl. field_types: from _build_field_type_index. local_types: local name ->
             TypeRef, for this body. in_synchronized: True inside a SYNCHRONIZED block. guarded:
             the class's guarded fields in a METHOD body (_guarded_fields), else empty. program:
             the Program, for the verdict ledger.
    Returns: nothing.
    Mutates: local_types, as VarDecls are passed (through _walk_stmt); the verdict ledger
             (through _walk_expr).
    Fails:   does nothing for an empty or None list.
    Errors:  none of its own; E4110 and W10099 from _walk_stmt and _walk_expr propagate.
    """
    if not stmts:
        return
    for s in stmts:
        _walk_stmt(s, src, c, field_types, local_types, in_synchronized, guarded, program)


def _walk_stmt(
    stmt,
    src: str,
    c,
    field_types: dict,
    local_types: dict,
    in_synchronized: bool,
    guarded: frozenset[str],
    program,
) -> None:
    """Does:    checks one statement's guarded-data accesses and blocking calls, and recurses into
             its blocks, tracking whether a lock is held.
    When:    _walk_stmts.
    Expects: stmt: a statement, or None. src, c, field_types, local_types, in_synchronized,
             guarded, program: as _walk_stmts.
    Returns: nothing.
    Mutates: local_types: a VarDecl with a type records it, so a later `local.data` resolves.
    Fails:   does nothing for None. A SYNCHRONIZED subject is not itself checked (it is the
             lock-target position); of a VarDecl only the initializer is walked.
    Errors:  E4110 for `.f = …` on a guarded field with no lock held, fatal, so the build fails;
             E4110 and W10099 from _walk_expr propagate.

    A SYNCHRONIZED body is walked holding the lock. A PARALLEL body is walked holding none: the
    spawned task is a new OS thread and inherits NO locks from the caller, so it must take its own
    SYNCHRONIZED before touching guarded data. A CONCURRENT body keeps the caller's state.
    Every other statement's expressions and blocks come from its fields; a lock is lexical, so
    every one of those bodies runs while the enclosing SYNCHRONIZED holds it.
    """
    if stmt is None:
        return
    if isinstance(stmt, SynchronizedStmt):
        # Enter the lock — body sees in_synchronized=True. The mutex_expr
        # itself is a normal expression (no .data access check needed
        # at this point — it's the lock-target syntax position).
        _walk_stmts(
            getattr(stmt, "body", None) or [],
            src,
            c,
            field_types,
            local_types,
            in_synchronized=True,
            guarded=guarded,
            program=program,
        )
        return
    if isinstance(stmt, VarDecl):
        # Track the local's type so later FieldAccess lookups can
        # resolve `local.data` against the receiver class.
        vtype = getattr(stmt, "type", None)
        if vtype is not None:
            local_types[stmt.name] = vtype
        init = getattr(stmt, "init", None)
        if init is not None:
            _walk_expr(init, src, c, field_types, local_types, in_synchronized, guarded, program)
        return
    if isinstance(stmt, (ConcurrentStmt, ParallelStmt)):
        # Crossing a PARALLEL boundary resets in_synchronized to False —
        # the spawned task is a new OS thread and inherits NO locks
        # from the caller. The body of a PARALLEL must take its own
        # SYNCHRONIZED before touching guarded data.
        is_parallel = isinstance(stmt, ParallelStmt)
        inner_synchronized = False if is_parallel else in_synchronized
        _walk_stmts(
            getattr(stmt, "body", None) or [],
            src,
            c,
            field_types,
            local_types,
            inner_synchronized,
            guarded,
            program,
        )
        return
    if isinstance(stmt, SelfAssignStmt) and stmt.field in guarded and not in_synchronized:
        # A write to a field the class touches under a lock elsewhere, with no lock held.
        if ces._ces:
            ces._ces.report_fatal(
                4110,
                src,
                getattr(stmt, "line", 0),
                0,
                at=stmt,
                detail=f"`.{stmt.field}` is touched under SYNCHRONIZED elsewhere in this class",
            )
    # Every other statement: its expressions and its blocks, derived from its
    # fields. A lock is lexical: every one of these bodies runs while the
    # enclosing SYNCHRONIZED holds it.
    for e in statement_expressions(stmt):
        _walk_expr(e, src, c, field_types, local_types, in_synchronized, guarded, program)
    for block in statement_blocks(stmt):
        _walk_stmts(block, src, c, field_types, local_types, in_synchronized, guarded, program)


def _walk_expr(
    expr,
    src: str,
    c,
    field_types: dict,
    local_types: dict,
    in_synchronized: bool,
    guarded: frozenset[str],
    program,
) -> None:
    """Does:    checks guarded-data accesses and blocking calls in an expression and every
             sub-expression: `.data` on a Mutex[T] receiver, `.f` on a guarded field, and a call to
             a _BLOCKING_CALLS method under a lock.
    When:    _walk_stmt, for each expression of a statement; recursively on itself.
    Expects: expr: an expression, or None. src, c, field_types, local_types, in_synchronized,
             guarded, program: as _walk_stmts.
    Returns: nothing.
    Mutates: the verdict ledger: MUTEX_DATA_IN_SYNCHRONIZED is discharged on a guarded field's
             read inside SYNCHRONIZED, when the ledger holds the node. A LAMBDA's statement body
             is walked with a copy of local_types.
    Fails:   does nothing for None; reports nothing when no CES engine is active. A receiver
             _resolve_type cannot resolve is not checked, for E4110 or W10099; a blocking call
             reached through a helper method is not seen.
    Errors:  E4110 for `<receiver>.data` on a Mutex receiver, or `.f` on a guarded field, with no
             lock held, fatal, so the build fails. W10099 for a blocking call with a lock held.

    A LAMBDA's statement body runs when the lambda is called, which may be after the lock is
    released, so it is walked as holding no lock — like PARALLEL.
    """
    if expr is None:
        return
    if isinstance(expr, FieldAccess):
        if isinstance(expr.obj, SelfRef) and expr.field in guarded:
            # A field the class touches under a lock elsewhere.
            if not in_synchronized:
                if ces._ces:
                    ces._ces.report_fatal(
                        4110,
                        src,
                        getattr(expr, "line", 0),
                        0,
                        at=expr,
                        detail=f"`.{expr.field}` is touched under SYNCHRONIZED elsewhere in this class",
                    )
            else:
                ledger = getattr(program, "verdict_ledger", None)
                if ledger is not None and ledger.has_entry(expr):
                    from compiler.analyze.acceptance.obligations import MUTEX_DATA_IN_SYNCHRONIZED
                    from compiler.analyze.acceptance.proof import vouch

                    vouch(program, expr, MUTEX_DATA_IN_SYNCHRONIZED, "mutex_data_access")
        # The check itself — `<receiver>.data` where receiver is
        # `Mutex[T]`-typed and we're not inside any SYNCHRONIZED block.
        elif expr.field == "data" and not in_synchronized:
            recv_type = _resolve_type(expr.obj, c, field_types, local_types)
            if recv_type is not None and template_uses.head(recv_type) == "Mutex":  # M2
                line = getattr(expr, "line", 0)
                if ces._ces:
                    ces._ces.report_fatal(4110, src, line, 0, at=expr)
    if isinstance(expr, MethodCallExpr) and in_synchronized and expr.obj is not None:
        # A call that may block, made while a lock is held.
        recv_type = _resolve_type(expr.obj, c, field_types, local_types)
        recv_class = template_uses.head(recv_type).rsplit(":", 1)[-1]
        if (recv_class, expr.method) in _BLOCKING_CALLS and ces._ces:
            ces._ces.report_warning(
                10099,
                src,
                getattr(expr, "line", 0),
                0,
                at=expr,
                detail=f"`{recv_class}.{expr.method}` may block",
            )
    # Every sub-expression, derived from the node's fields. A LAMBDA's statement
    # body runs when the lambda is called, which may be after the lock is
    # released, so it is walked as holding no lock — like PARALLEL.
    for e in expression_children(expr):
        _walk_expr(e, src, c, field_types, local_types, in_synchronized, guarded, program)
    if isinstance(expr, LambdaExpr) and isinstance(getattr(expr, "body", None), list):
        _walk_stmts(
            expr.body,
            src,
            c,
            field_types,
            dict(local_types),
            in_synchronized=False,
            guarded=guarded,
            program=program,
        )


def _resolve_type(expr, c, field_types: dict, local_types: dict):
    """Does:    resolves the declared type of a `.data` receiver.
    When:    _walk_expr, before E4110.
    Expects: expr: the receiver. c: the enclosing ClassDecl, or None. field_types: from
             _build_field_type_index. local_types: local name -> TypeRef.
    Returns: the TypeRef of a VarRef local or parameter, or of a SelfRef-rooted single-segment
             FieldAccess (`.field` of the enclosing class).
    Mutates: nothing.
    Fails:   returns None for anything else, including bare SELF (banned, E1085), so the check is
             conservative: an unresolved receiver never fires E4110.
    Errors:  never.
    """
    if isinstance(expr, VarRef):
        return local_types.get(expr.name)
    if isinstance(expr, SelfRef):
        return None  # bare SELF is banned (E1085); shouldn't reach here
    if isinstance(expr, FieldAccess) and isinstance(expr.obj, SelfRef):
        if c is not None:
            return field_types.get(c.name, {}).get(expr.field)
    return None


def _is_lock(resolved) -> bool:
    """Does:    tests whether a resolved type is a lock: the kernel's `Lock`, or an instance of its
             `Mutex[T]` (named `ENVZN:Mutex[...]` in the module that uses it), the two classes whose
             `native` mutex the SYNCHRONIZED lowering acquires (kernel/src/Mutex.ev).
    When:    diagnose_synchronized_subjects.
    Expects: resolved: a proven ResolvedType.
    Returns: True for those classes; False for anything else, or a type with no declaration.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    decl = resolved.decl
    if decl is None or resolved.kind.name != "CLASS":
        return False
    if decl.module == "ENVZN" and (
        decl.name == "Lock" or decl.name == "Mutex" or decl.name.startswith("Mutex[")
    ):
        return True
    return decl.name.startswith("ENVZN:Mutex[")


def diagnose_synchronized_subjects(program: "Program", src: str = "", index=None) -> None:
    """Does:    requires a SYNCHRONIZED subject to be a lock (I.L.v (c)): any other value has
             nothing to acquire, and the C++ lowering would read a `native` it does not have.
    When:    the analyzer pipeline's synchronized-subjects pass (pipeline_definition).
    Expects: program: the analyzed Program. src: the source file, or "". index: the shared node
             index, or None to build one.
    Returns: nothing.
    Mutates: records a SUBJECT_IS_MUTEX proof (the positive branch, Phase 9 of 11, step 4) for a
             lock subject the verdict ledger has an entry for.
    Fails:   a subject whose type is not proven is left for the census: neither refused nor vouched.
             A REFERENCE is seen through to its referent.
    Errors:  E4111 per subject that is not a lock, fatal, so the build fails. AssertionError from
             ces.active when no CES engine is set: a compiler bug, never a user error.
    """
    from compiler.analyze.acceptance.obligations import SUBJECT_IS_MUTEX
    from compiler.analyze.acceptance.proof import is_proven, proven_type, vouch

    index = index_for(program, index, src)
    ledger = getattr(program, "verdict_ledger", None)
    for entry in index.nodes_of_kind("SynchronizedStmt"):
        subject = entry.node.mutex_expr
        resolved = proven_type(program, subject)
        if resolved is not None and resolved.kind.name == "REFERENCE" and resolved.args:
            resolved = resolved.args[0]
        if not is_proven(resolved):
            continue
        if not _is_lock(resolved):
            name = resolved.decl.name if resolved.decl is not None else resolved.kind.name.lower()
            ces.active().report_fatal(
                4111,
                entry.source_file or src,
                getattr(entry.node, "line", 0),
                0,
                at=subject,
                detail=f"the subject is `{name}`, which holds no lock",
            )
            continue
        if ledger is not None and ledger.has_entry(entry.node):
            vouch(program, entry.node, SUBJECT_IS_MUTEX, "synchronized_subjects")
