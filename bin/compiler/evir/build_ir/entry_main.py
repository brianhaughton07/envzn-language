# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/entry_main.py — the program entry (`int main`) as EvIR.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""The program entry as EvIR.

`build_entry_main` builds `IrModule.main` for an executable: the stack size, then
ordinary sentences inside one TRY — `CREATE <entry>()` with no arguments, then
`start()` and STATUS to an exit code, or, for an options entry, the argument
array and `entryRun(argv)` — with an Error handler and a catch-all that report
on stderr and exit 1. Every backend lowers the entry from this node, so
none of them makes one up (I.A, relocate the cost inward).

The sentences carry the stamps lowering would give the same source (the shapes,
the `arg_ops`, the chosen INIT, the method symbols), because they are built after
the stamping passes and before `insert_module_drops`, which then drops and pads
them like any other body.
"""

from __future__ import annotations

import dataclasses as dc

from .. import nodes as ir
from ..facts import MethodId, method_id_of
from compiler.common.method_symbol import method_symbol
from compiler.common.resolved_type import (
    BOOLEAN,
    CHAR32,
    INT32,
    array_of,
    LANGUAGE_MODULE,
    ResolvedType,
    TypeKind,
    ValueShape,
)
from compiler.common.type_universe import TypeId

DEFAULT_STACK_BYTES = 8 * 1024 * 1024  # M5.D: when the manifest names none
ERROR_REPORT = "uncaught Envzn error: "
ENTRY_RUNNER = "entryRun"  # analyze/entry_options.py writes it on an options entry
OTHER_REPORT = "uncaught non-Envzn exception\n"
_KERNEL = "ENVZN"
_STATUS = ResolvedType(TypeKind.STATUS, TypeId("STATUS", None, LANGUAGE_MODULE))
_ERROR = ResolvedType(TypeKind.CLASS, TypeId("Error", None, _KERNEL))
_MESSAGE_FIELD = "msg"  # kernel/src/Error.ev: `INTERNAL char[] msg`


def error_report(sp) -> ir.IrReportUncaught:
    """Does:    builds the report of an Error nothing caught: ERROR_REPORT, then the message of
             the caught `e`.
    When:    build_entry_main and build_thread_entry, in their `RECOVER (Error e)` handler.
    Expects: sp: the Span the report carries.
    Returns: an IrReportUncaught whose `error` reads `e` and whose `message` reads `e.msg`, the
             Error's message field, so no backend names the field.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    e = ir.IrVarRef(
        name="e", binding=ir.Binding.LOCAL, type=_ERROR, span=sp, value_shape=ValueShape.VALUE
    )
    msg = ir.IrFieldRead(obj=e, field=_MESSAGE_FIELD, type=array_of(CHAR32), span=sp)
    return ir.IrReportUncaught(text=ERROR_REPORT, error=e, message=msg, span=sp)


def entry_class(root, entry_name: str | None):
    """Does:    finds the entry class: the class the manifest names.
    When:    build_entry_main, with the target's `entry_class`.
    Expects: root: the IrModule. entry_name: the class name the manifest gives, or None or "".
    Returns: the root class whose name is `entry_name`; None when no class has that name, and
             None when the manifest names none: a TaskStarter or a
             `start` method marks nothing.
    Mutates: nothing.
    Fails:   returns None, as above.
    Errors:  never.
    """
    classes = root.classes
    if entry_name:
        return next((c for c in classes if c.id.name == entry_name), None)
    # The entry class is the one the manifest names, and only that; a TaskStarter or
    # a `start` method marks nothing.
    return None


def build_entry_main(root, target):
    """Does:    returns `root` with `main` set when `target` is an executable with an entry class.
    When:    build_ir, after every stamping pass and _lift_identities, and before
             insert_module_drops, which then drops and pads the entry like any other body.
    Expects: root: the stamped IrModule. target: the BuildTarget; its `is_executable`,
             `entry_class` and `thread_stack_bytes` are read.
    Returns: a copy of `root` whose `main` is an IrMain: the entry, the stack size (the
             manifest's, else DEFAULT_STACK_BYTES), `takes_options` (True when the class has
             `entryRun`), and one TRY body. `root` itself when the target is not an executable or
             has no entry class.
    Mutates: nothing.
    Fails:   returns `root` unchanged, as above.
    Errors:  none of its own; an error from method_id_of on the `entryRun` method propagates.

    The entry class declares no INIT, so it is CREATEd with no
    arguments, in one of two shapes:

      plain     entry := CREATE <entry>()   status = entry->start()
                IF status IS SUCCESS THEN { RETURN (0) }   RETURN (1)
      options   String[] argv := <IrMainArgv>   entry := CREATE <entry>()
                int32 code = entry->entryRun(argv)   RETURN (code)

    `entryRun` is the method the analyzer writes on a TaskStarterWithOptions entry
    (analyze/entry_options.py): it fills the options through the kernel's
    EntryOptions[T], answers 0 or 2 itself on --help or a usage error, and calls
    start(options). Its presence is what marks the options shape, so this phase reads
    no analyzer fact. Both shapes sit inside the one TRY whose handlers report an
    escaping Error or other exception and exit 1.
    """
    if not target.is_executable:
        return root
    cls = entry_class(root, target.entry_class)
    if cls is None:
        return root
    sp = cls.span
    entry_t = ResolvedType(TypeKind.CLASS, cls.id)
    runner = next((m for m in cls.methods if m.name == ENTRY_RUNNER), None)

    def ref(name, t, shape=ValueShape.VALUE):
        """Does:    builds a read of one of the entry body's locals.
        When:    wherever the entry body names `entry`, `status`, `argv`, `code` or the caught
                 `e`.
        Expects: name: the local's name. t: its ResolvedType. shape: its value shape, VALUE
                 unless given.
        Returns: a new IrVarRef with LOCAL binding and the entry class's span.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return ir.IrVarRef(name=name, binding=ir.Binding.LOCAL, type=t, span=sp, value_shape=shape)

    def exit_with(code):
        """Does:    builds `RETURN (code)` with an int32 literal.
        When:    the plain shape's success and failure exits, and each TRY handler's exit 1.
        Expects: code: the exit code, an int.
        Returns: a new IrReturn of an IrIntLit typed INT32.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return ir.IrReturn(value=ir.IrIntLit(value=code, type=INT32, span=sp), span=sp)

    create = ir.IrCreate(
        cls=cls.id,
        type_args=(),
        args=(),
        type=entry_t,
        span=sp,
        value_shape=ValueShape.OWNING,
        arg_ops=(),
        init_params=(),
        init_symbol=None,
    )
    entry = ir.IrLet(name="entry", type=entry_t, init=create, kind=ir.AssignKind.DEEP, span=sp)
    if runner is None:
        start = ir.IrCall(
            recv=ref("entry", entry_t, ValueShape.OWNING),
            callee=MethodId(
                owner=cls.id,
                name="start",
                params=(),
                returns=(_STATUS,),
                params_declared=True,
                symbol=method_symbol(cls.id, "start", (), (_STATUS,)),
            ),
            args=(),
            kind=ir.CallKind.INSTANCE,
            type=_STATUS,
            span=sp,
        )
        status = ir.IrLet(name="status", type=_STATUS, init=start, span=sp)
        succeeded = ir.IrIf(
            clauses=(
                ir.IrClause(
                    cond=ir.IrIsStatus(
                        subject=ref("status", _STATUS),
                        kind=ir.StatusKind.SUCCESS,
                        type=BOOLEAN,
                        span=sp,
                    ),
                    body=(exit_with(0),),
                ),
            ),
            span=sp,
        )
        body = (entry, status, succeeded, exit_with(1))
    else:
        argv_t = ResolvedType(
            TypeKind.ARRAY, args=(ResolvedType(TypeKind.CLASS, TypeId("String", None, _KERNEL)),)
        )
        argv = ir.IrLet(
            name="argv",
            type=argv_t,
            kind=ir.AssignKind.DEEP,
            span=sp,
            init=ir.IrMainArgv(type=argv_t, span=sp),
        )
        params = method_id_of(cls.id, runner).params
        run = ir.IrCall(
            recv=ref("entry", entry_t, ValueShape.OWNING),
            callee=MethodId(
                owner=cls.id,
                name=ENTRY_RUNNER,
                params=params,
                returns=(INT32,),
                params_declared=True,
                symbol=method_symbol(cls.id, ENTRY_RUNNER, params, (INT32,)),
            ),
            args=(
                ir.IrAddressOf(
                    inner=ref("argv", argv_t), type=argv_t, span=sp, value_shape=ValueShape.BORROW
                ),
            ),
            arg_ops=("PASS_EXPR",),
            kind=ir.CallKind.INSTANCE,
            type=INT32,
            span=sp,
        )
        code = ir.IrLet(name="code", type=INT32, init=run, span=sp)
        body = (argv, entry, code, ir.IrReturn(value=ref("code", INT32), span=sp))
    on_error = ir.IrRecover(
        error_type=_ERROR.decl,
        bind_name="e",
        bind_read=True,
        span=sp,
        body=(error_report(sp), exit_with(1)),
    )
    guarded = ir.IrTry(
        body=body,
        catches=(on_error,),
        span=sp,
        catch_all=(ir.IrReportUncaught(text=OTHER_REPORT, span=sp), exit_with(1)),
    )
    main = ir.IrMain(
        entry=cls.id,
        stack_bytes=target.thread_stack_bytes or DEFAULT_STACK_BYTES,
        takes_options=runner is not None,
        body=(guarded,),
        span=sp,
    )
    return dc.replace(root, main=main)


THREAD_ENTRY_SYMBOL = "ev_thread_entry"  # the name EV_stack_checker.h declares
THREAD_ENTRY_PARAM = "id"
_THREAD_ROOT = ("ThreadEntry", "run")  # the kernel's INTERNAL NAMESPACE and its method


def build_thread_entry(root):
    """Does:    returns `root` with `thread_entry` set when it is the kernel and declares
             `ThreadEntry.run(int64)`.
    When:    build_ir, right after build_entry_main and before insert_module_drops.
    Expects: root: the stamped IrModule.
    Returns: a copy of `root` whose `thread_entry` is an IrThreadEntry named `ev_thread_entry`,
             taking `id`, with one TRY around the call; `root` itself when the module has no
             kernel ThreadEntry namespace or the namespace has no `run`.
    Mutates: nothing.
    Fails:   returns `root` unchanged, as above; every module but the kernel takes this path.
    Errors:  none of its own; an error from method_id_of propagates.

    C's thread trampoline calls `ev_thread_entry(int64 id)`. It is built here, the way
    `main` is, so both backends lower one definition and its uncaught reports are
    `main`'s own nodes:

        ThreadEntry.run(id)
        RECOVER (Error e) { <IrReportUncaught ERROR_REPORT e> }    then exit 1
        catch_all         { <IrReportUncaught OTHER_REPORT> }      then exit 1

    The exit is not a node here: after either report the backend exits with the
    IrThreadEntry's exit code. `run` holds no TRY of its own (Envzn has no catch-all,
    E4016), so this is the one place a panic escaping a thread's root is caught, and
    it never unwinds into C. The work's ownership never touches this node: `run`
    takes it out of the kernel's ThreadHandoff by id.
    """
    host_name, method_name = _THREAD_ROOT
    host = next(
        (
            n
            for n in getattr(root, "namespaces", ()) or ()
            if n.id.module == _KERNEL and n.id.name.rsplit(":", 1)[-1] == host_name
        ),
        None,
    )
    if host is None:
        return root
    run = next((m for m in host.methods if m.name == method_name), None)
    if run is None:
        return root
    sp = run.span
    callee = method_id_of(host.id, run)
    callee = dc.replace(
        callee,
        symbol=getattr(run, "symbol", None)
        or method_symbol(host.id, run.name, callee.params, callee.returns),
    )
    param_t = callee.params[0]
    arg = ir.IrVarRef(
        name=THREAD_ENTRY_PARAM,
        binding=ir.Binding.PARAM,
        type=param_t,
        span=sp,
        value_shape=ValueShape.VALUE,
    )
    call = ir.IrCall(
        recv=None,
        callee=callee,
        args=(arg,),
        arg_ops=("PASS_EXPR",),
        kind=ir.CallKind.NAMESPACE,
        type=None,
        span=sp,
    )
    on_error = ir.IrRecover(
        error_type=_ERROR.decl,
        bind_name="e",
        bind_read=True,
        span=sp,
        body=(error_report(sp),),
    )
    guarded = ir.IrTry(
        body=(ir.IrExprStmt(expr=call, span=sp),),
        catches=(on_error,),
        catch_all=(ir.IrReportUncaught(text=OTHER_REPORT, span=sp),),
        span=sp,
    )
    entry = ir.IrThreadEntry(
        symbol=THREAD_ENTRY_SYMBOL, param=THREAD_ENTRY_PARAM, body=(guarded,), span=sp
    )
    return dc.replace(root, thread_entry=entry)
