# compiler/evir/build_ir/entry_main.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The program entry as EvIR (translate request entry_main; Brian, 2026-10-14).

`build_entry_main` builds `IrModule.main` for an executable: the stack size, then
ordinary sentences inside one TRY — the argument array, `CREATE <entry>(argv)`,
`start()`, STATUS to an exit code — with an Error handler and a catch-all that
report on stderr and exit 1. Every backend lowers the entry from this node, so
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
    INT32,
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


def entry_class(root, entry_name: str | None):
    """The entry class: the class the manifest names, or None when it names none
    (gh #386 — a TaskStarter or a `start` method marks nothing)."""
    classes = root.classes
    if entry_name:
        return next((c for c in classes if c.id.name == entry_name), None)
    # The entry class is the one the manifest names, and only that (gh #386, Brian
    # 2026-11-19); a TaskStarter or a `start` method marks nothing.
    return None
    # DEAD-CANDIDATE 2026-11-19 — the TaskStarter / `start`-method fallback (gh #386):
    #     cands = [c for c in classes if any(i.name == "TaskStarter" for i in c.implements)]
    #     if not cands:
    #         return next((c for c in classes if any(m.name == "start" for m in c.methods)), None)
    #     return cands[0] if len(cands) == 1 else None


def build_entry_main(root, target):
    """`root` with `main` set when `target` is an executable with an entry class.

    Program-entry design (docs/specifications-drafted/program-entry-design.md §7,
    Brian 2026-10-30). The entry class declares no INIT, so it is CREATEd with no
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
    escaping Error or other exception and exit 1."""
    if not target.is_executable:
        return root
    cls = entry_class(root, target.entry_class)
    if cls is None:
        return root
    sp = cls.span
    entry_t = ResolvedType(TypeKind.CLASS, cls.id)
    runner = next((m for m in cls.methods if m.name == ENTRY_RUNNER), None)

    def ref(name, t, shape=ValueShape.VALUE):
        return ir.IrVarRef(name=name, binding=ir.Binding.LOCAL, type=t, span=sp, value_shape=shape)

    def exit_with(code):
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
    error_t = ResolvedType(TypeKind.CLASS, TypeId("Error", None, _KERNEL))
    on_error = ir.IrRecover(
        error_type=error_t.decl,
        bind_name="e",
        bind_read=True,
        span=sp,
        body=(
            ir.IrReportUncaught(text=ERROR_REPORT, error=ref("e", error_t), span=sp),
            exit_with(1),
        ),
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
    """`root` with `thread_entry` set when it is the kernel and declares
    `ThreadEntry.run(int64)` (native-array-primitive-design §12.3, as built
    2026-11-06; Brian: "a clean solution with a straightforward sequence of
    interactions between Envzn and the system").

    C's thread trampoline calls `ev_thread_entry(int64 id)`. It is built here, the way
    `main` is, so both backends lower one definition and its uncaught reports are
    `main`'s own nodes:

        ThreadEntry.run(id)
        RECOVER (Error e) { <IrReportUncaught ERROR_REPORT e> }    then exit 1
        catch_all         { <IrReportUncaught OTHER_REPORT> }      then exit 1

    `run` holds no TRY of its own (Envzn has no catch-all, E4016), so this is the
    one place a panic escaping a thread's root is caught, and it never unwinds into
    C. The work's ownership never touches this node: `run` takes it out of the
    kernel's ThreadHandoff by id."""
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
    error_t = ResolvedType(TypeKind.CLASS, TypeId("Error", None, _KERNEL))
    on_error = ir.IrRecover(
        error_type=error_t.decl,
        bind_name="e",
        bind_read=True,
        span=sp,
        body=(
            ir.IrReportUncaught(
                text=ERROR_REPORT,
                span=sp,
                error=ir.IrVarRef(
                    name="e",
                    binding=ir.Binding.LOCAL,
                    type=error_t,
                    span=sp,
                    value_shape=ValueShape.VALUE,
                ),
            ),
        ),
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


# DEAD-CANDIDATE 2026-10-30 program-entry-design: the entry class took the argument
# array through INIT(String[] argv) and the entry was `CREATE <entry>(argv)`; the entry
# class now declares no INIT (E9069) and argv reaches only an options program, through
# entryRun. Remove after a clean full-suite run.
# def _entry_init(cls):
#     """The INIT taking the argument array (one parameter), else the first INIT."""
#     inits = [i for i in (cls.init, *cls.extra_inits) if i is not None]
#     one = [i for i in inits if len(i.params) == 1]
#     return one[0] if one else (inits[0] if inits else None)
#
#
# def build_entry_main(root, target):
#     """`root` with `main` set when `target` is an executable with an entry class."""
#     if not target.is_executable:
#         return root
#     cls = entry_class(root, target.entry_class)
#     if cls is None:
#         return root
#     sp = cls.span
#     entry_t = ResolvedType(TypeKind.CLASS, cls.id)
#     init = _entry_init(cls)
#     init_mid = method_id_of(cls.id, init) if init is not None else None
#     init_params = init_mid.params if init_mid is not None else ()
#     borrowed = bool(init is not None and init.params
#                     and init.params[0].ref_shape is not RefShape.NONE)
#     # The argument array's type is the one the INIT declares, unwrapped from its
#     # REFERENCE — so the CREATE type-checks exactly as a written one would.
#     if init_params:
#         argv_t = init_params[0]
#         if argv_t.kind is TypeKind.REFERENCE and argv_t.args:
#             argv_t = argv_t.args[0]
#     else:
#         argv_t = ResolvedType(TypeKind.ARRAY,
#                               args=(ResolvedType(TypeKind.CLASS,
#                                                  TypeId("String", None, _KERNEL)),))
#
#     def ref(name, t, shape=ValueShape.VALUE):
#         return ir.IrVarRef(name=name, binding=ir.Binding.LOCAL, type=t, span=sp,
#                            value_shape=shape)
#
#     argv = ir.IrLet(name="argv", type=argv_t, kind=ir.AssignKind.DEEP, span=sp,
#                     init=ir.IrMainArgv(type=argv_t, span=sp))
#     args: tuple = ()
#     arg_ops: tuple = ()
#     if init_params:
#         if borrowed:
#             args = (ir.IrAddressOf(inner=ref("argv", argv_t), type=argv_t, span=sp,
#                                    value_shape=ValueShape.BORROW),)
#             arg_ops = ("PASS_EXPR",)
#         else:
#             args = (ref("argv", argv_t),)
#             arg_ops = ("PASS",)
#     create = ir.IrCreate(
#         cls=cls.id, type_args=(), args=args, type=entry_t, span=sp,
#         value_shape=ValueShape.OWNING, arg_ops=arg_ops, init_params=init_params,
#         init_symbol=(method_symbol(cls.id, "INIT", init_params, ())
#                      if init is not None else None))
#     entry = ir.IrLet(name="entry", type=entry_t, init=create,
#                      kind=ir.AssignKind.DEEP, span=sp)
#     start = ir.IrCall(
#         recv=ref("entry", entry_t, ValueShape.OWNING),
#         callee=MethodId(owner=cls.id, name="start", params=(), returns=(_STATUS,),
#                         params_declared=True,
#                         symbol=method_symbol(cls.id, "start", (), (_STATUS,))),
#         args=(), kind=ir.CallKind.INSTANCE, type=_STATUS, span=sp)
#     status = ir.IrLet(name="status", type=_STATUS, init=start, span=sp)
#
#     def exit_with(code):
#         return ir.IrReturn(value=ir.IrIntLit(value=code, type=INT32, span=sp), span=sp)
#
#     succeeded = ir.IrIf(clauses=(ir.IrClause(
#         cond=ir.IrIsStatus(subject=ref("status", _STATUS), kind=ir.StatusKind.SUCCESS,
#                            type=BOOLEAN, span=sp),
#         body=(exit_with(0),)),), span=sp)
#     error_t = ResolvedType(TypeKind.CLASS, TypeId("Error", None, _KERNEL))
#     on_error = ir.IrRecover(
#         error_type=error_t.decl, bind_name="e", bind_read=True, span=sp,
#         body=(ir.IrReportUncaught(text=ERROR_REPORT, error=ref("e", error_t), span=sp),
#               exit_with(1)))
#     guarded = ir.IrTry(
#         body=(argv, entry, status, succeeded, exit_with(1)),
#         catches=(on_error,), span=sp,
#         catch_all=(ir.IrReportUncaught(text=OTHER_REPORT, span=sp), exit_with(1)))
#     main = ir.IrMain(entry=cls.id,
#                      stack_bytes=target.thread_stack_bytes or DEFAULT_STACK_BYTES,
#                      argv_borrowed=borrowed, body=(guarded,), span=sp)
#     return dc.replace(root, main=main)
