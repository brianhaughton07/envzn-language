# compiler/analyze/module_checks.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The module-level checks the analyzer runs as one pass: the target-aware entry check (an executable
needs `start()`, a shared library must not have one) and the residual per-module validators.
Moved out of module_driver.py (`analyze_module`) in Phase 4 of 11 of the compiler stage restructure."""

from __future__ import annotations


from compiler.common import ces
from compiler.analyze.analyzer import _analyze_stmts
from compiler.analyze.control_flow_scope import body_label, executable_bodies, index_for
from compiler.analyze.cross_module_diagnostics import _validate_namespaces
from compiler.analyze.support import _iter_field_accesses
from compiler.analyze.support import _iter_type_refs
from compiler.analyze.support import assert_nid_unique
from compiler.common.ast_nodes import Program
from compiler.common.ast_nodes import TypeRef
from compiler.common.ast_nodes import VarRef
from compiler.common.supertype_edges import class_interface_refs


def analyze_module(
    program: Program,
    target: str,
    module_name: str = "",
    dep_programs: "dict[str, Program] | None" = None,
    kernel_surface=None,
    entry_class_name: "str | None" = None,
    index=None,
) -> None:
    """Like analyze() but target-aware: executable requires start(), shared_library forbids it.
    Phase 4 additions: enforce namespace resolution, reserved-name shadowing,
    and leading-underscore rules when ``module_name`` is supplied."""
    # IR transition Step 10: nid-uniqueness invariant, checked post-parse /
    # pre-emit over the local program + every dep program in this process.
    assert_nid_unique(
        [program, *(dep_programs.values() if dep_programs else ())], where=module_name or target
    )
    # The lock walker vouches RECEIVER_NOT_LOCKED through the program it judges
    # (Phase 9 of 11, step 4).
    from compiler.analyze import analyzer as _lock_walker

    _lock_walker._active_program = program
    # Phase E: populate the MODIFY-method-name registry from `.ev`
    # declarations across the program AND its deps. The kernel's
    # collection MODIFY methods (append / popLast / clear / etc.) live
    # in `dep_programs` for downstream module builds, so the analyzer's
    # mutation-lock check needs to see them too.
    from compiler.analyze.analyzer import (
        _collect_modify_method_names,
        set_active_program,
        set_modify_method_names,
    )

    _modify_names = _collect_modify_method_names(program, dep_programs)
    set_modify_method_names(_modify_names)
    set_active_program(program)
    # B2 (IR step 38): the borrow prover's rule-3 mutation check consumes the
    # same metadata-derived MODIFY name-set (program + deps + kernel baseline)
    # instead of its own hand-maintained list.
    program.modify_method_names = _modify_names  # type: ignore[attr-defined]  # dynamic attach

    impl_names = {c.name for c in program.classes if class_interface_refs(c)}

    # DEAD-CANDIDATE 2026-11-19 — E9015 / E9016 / E9046 (gh #386, Brian): they found
    # "the" entry by counting `start` methods, and refused a library holding
    # `start(String[] argv)`. The manifest is the only authority: an executable
    # names its entry class (E9032 refuses one that does not, E9033 a library that
    # does), and `_validate_entry_class` judges that class (E9036 / E9037 / E9069).
    # A method named `start` is an ordinary name in a library or an executable.
    # if target == "executable":
    #     # §21 entry-point: only count classes whose `start()` has the
    #     # new no-arg `start() RETURNS STATUS` signature (the
    #     # TaskStarter contract). Other classes that legitimately
    #     # declare a method named `start` (e.g. worker threads) won't
    #     # collide with the entry-class count.
    #     def _is_entry_start(m) -> bool:
    #         """True if `m` is a TaskStarter-shaped `start() RETURNS STATUS`, or the
    #         TaskStarterWithOptions form `start(REFERENCE T options) RETURNS STATUS`
    #         (program-entry design §1)."""
    #         return (
    #             m.name == "start"
    #             and len(m.params) <= 1
    #             and m.return_type is not None
    #             and m.return_type.name == "STATUS"
    #         )
    #     entry_classes = [c for c in program.classes
    #                      if any(_is_entry_start(m) for m in c.methods)]
    #     # Subgroup 7 (9015 / 9016): split the existing != 1 check so 0 entry
    #     # classes fires 9015 (no entry point) and >1 fires 9016 (multiple
    #     # entry points). Location pointer is the module name (no specific
    #     # source file — this is a module-level invariant).
    #     if entry_class_name is not None:
    #         # entrypoint.json names the entry class explicitly, so any other
    #         # `start() RETURNS STATUS` classes are legitimate job / worker
    #         # TaskStarter bodies (e.g. WorkerPool jobs, thread bodies), NOT
    #         # competing entry points — do not fire 9016 for them. A missing
    #         # or ill-shaped named entry is reported by `_validate_entry_class`
    #         # / the entry_checks pass; here we still fire 9015 only when there
    #         # is no entry-shaped class at all to back the name.
    #         if len(entry_classes) == 0:
    #             if ces._ces:
    #                 ces._ces.report_fatal(9015, module_name or "", 0, 0)
    #             raise ValueError(
    #                 "executable module needs exactly 1 class with METHOD start, "
    #                 "found 0"
    #             )
    #     else:
    #         if len(entry_classes) == 0:
    #             if ces._ces:
    #                 ces._ces.report_fatal(9015, module_name or "", 0, 0)
    #             raise ValueError(
    #                 "executable module needs exactly 1 class with METHOD start, "
    #                 "found 0"
    #             )
    #         if len(entry_classes) > 1:
    #             if ces._ces:
    #                 ces._ces.report_fatal(9016, module_name or "", 0, 0)
    #             raise ValueError(
    #                 f"executable module needs exactly 1 class with METHOD start, "
    #                 f"found {len(entry_classes)}"
    #             )
    #     # No additional shape check needed — `_is_entry_start` above
    #     # already enforced no-arg + STATUS-return. The legacy post-
    #     # filter `len(m.params) != 1` / `m.return_type.name != "int32"`
    #     # checks were retired with the §21 entry-point rework.
    # elif target == "shared_library":
    #     # Only the executable-entry shape `start(String[] argv)` is forbidden
    #     # in shared_library modules. A zero-arg `start()` is a regular method
    #     # name — used by TaskStarter implementations (interface contract)
    #     # and Thread.start() (outer kickoff). Carve-out: System.start in the
    #     # ENVZN kernel is the abstract entry-point base that consumer-module
    #     # subclasses override; it stays exempt.
    #     is_envzn_kernel = (module_name == "ENVZN")
    #     _bad_decls = [c for c in program.classes
    #                   if any(m.name == "start" and len(m.params) > 0 for m in c.methods)
    #                   and not (is_envzn_kernel and c.name == "System")]
    #     bad = [c.name for c in _bad_decls]
    #     if bad:
    #         # 9046: entry-point shape in a library module. Located at the FIRST
    #         # offending class — ClassDecl carries line + source_file, so this
    #         # need not be the location-less report the toolchain codes are.
    #         if ces._ces:
    #             _c0 = _bad_decls[0]
    #             ces._ces.report_fatal(
    #                 9046, getattr(_c0, "source_file", "") or "",
    #                 getattr(_c0, "line", 0) or 0, 0,
    #                 detail=f"classes: {', '.join(bad)}")
    #         raise ValueError(
    #             f"shared_library module may not define entry-point start(String[] argv) "
    #             f"— classes: {bad}"
    #         )
    from compiler.analyze.acceptance.proof import vouch_module_rule

    # Phase 4 — namespace resolution, reserved names, leading-underscore checks.
    # Skipped when module_name is empty (e.g. in --single file mode).
    if module_name:
        _validate_namespaces(program, module_name, dep_programs, kernel_surface, index=index)
        # E2107 / E9040 / E9026 held (a failure fails the build).
        for claim_name in (
            "ALIAS_TARGETS_EXIST",
            "NO_KERNEL_SHADOW",
            "DEPENDENCIES_DECLARED_AND_USED",
        ):
            vouch_module_rule(program, claim_name, "namespaces")
        # Each ALIAS, as the declaration owes it: E2108 (ambiguous, fatal per file
        # before the merge) and E2107 (no such target, just above) both passed.
        _ledger = getattr(program, "verdict_ledger", None)
        if _ledger is not None:
            from compiler.analyze.acceptance.obligations import ALIAS_RESOLVES
            from compiler.analyze.acceptance.proof import vouch

            for alias in getattr(program, "aliases", None) or []:
                if _ledger.has_entry(alias) and _ledger.entry_of(alias).owes(ALIAS_RESOLVES.name):
                    vouch(program, alias, ALIAS_RESOLVES, "namespaces")

    # W10050 — PRIVATE nested ENUM / STRUCT declared inside a CLASS body
    # but never referenced anywhere in that class. Walks each class once,
    # gathering type-name references from method bodies, field types,
    # INIT / CLEANUP, and nested decls (so a nested STRUCT may reference
    # a nested ENUM and both are considered used).
    for c in program.classes:
        # A nested ENUM the switch gate hoisted is still the class's (hoisted_enums);
        # its references were renamed with it, so the same test applies.
        nested = list(getattr(c, "nested_decls", []) or []) + list(
            getattr(c, "hoisted_enums", []) or []
        )
        if not nested:
            continue
        ref_names: set[str] = set()
        for tr in _iter_type_refs(c):
            if isinstance(tr.name, str):
                ref_names.add(tr.name)
        # Enum-member access (`Stage.BEGIN`) appears as FieldAccess(VarRef("Stage"), "BEGIN")
        # — the `Stage` doesn't ride along as a TypeRef. Walk FieldAccess
        # nodes and record the leading VarRef name.
        for fa in _iter_field_accesses(c):
            obj = getattr(fa, "obj", None)
            if isinstance(obj, VarRef) and isinstance(obj.name, str):
                ref_names.add(obj.name)
        for nd in nested:
            if nd.name not in ref_names and ces._ces:
                ln = getattr(nd, "line", 0) or getattr(c, "line", 0) or 0
                ces._ces.report_warning(
                    10050,
                    getattr(c, "source_file", "") or getattr(program, "source_file", "") or "",
                    ln,
                    0,
                )

    # Every executable body, read off the shared node index (Phase 7 step 4):
    # METHOD, INIT, extra INIT, CONVERSIONS operator and CLEANUP. The loop this
    # replaces walked `[c.init] + extra_inits + c.methods` — it had already
    # been corrected once for constructors (an INIT body is where a class most
    # naturally stores into its own fields) and still stopped at the operator
    # and CLEANUP doors. `executable_bodies` is the one list every migrated
    # pass shares, so the next body kind is added once, not per pass.
    #
    # A constructor and CLEANUP carry no return slots and a ConversionOp keeps
    # its single source parameter on `from_param`, hence the defensive reads.
    for method, cls, body in executable_bodies(
        index_for(program, index, getattr(program, "source_file", "") or "")
    ):
        field_names = {f.name for f in getattr(cls, "fields", None) or []}
        params = list(getattr(method, "params", None) or [])
        from_param = getattr(method, "from_param", None)
        if from_param is not None:
            params.append(from_param)
        if method is cls:
            params = []
        param_names = {p.name for p in params}
        rn = getattr(method, "return_name", None) if method is not cls else None
        if rn:
            param_names.add(rn)
        extra_returns = (getattr(method, "extra_returns", None) or []) if method is not cls else []
        for er in extra_returns:
            param_names.add(er.name)
        declared: dict[str, TypeRef] = {p.name: p.type for p in params}
        return_type = getattr(method, "return_type", None)
        if rn and return_type is not None:
            declared[rn] = return_type
        for er in extra_returns:
            declared[er.name] = er.type
        _analyze_stmts(
            body,
            field_names,
            declared,
            set(param_names),
            set(),
            impl_names,
            body_label(cls, method),
            source_file=getattr(cls, "source_file", ""),
        )


# ── DEAD-CANDIDATE 2026-10-06 — the per-class body loop analyze_module used before
# the node index (Phase 7 step 4); replaced by `executable_bodies`, which adds the
# operator and CLEANUP bodies. Remove after a clean full-suite run.
# for c in program.classes:
#     field_names = {f.name for f in c.fields}
#     # Constructors live on `c.init` / `c.extra_inits` and are NEVER in
#     # `c.methods`, so walking methods alone left every INIT body unchecked by
#     # this pass — the move/use-after-move walk, the E5003 iterator-and-view
#     # mutation lock, the E3012 redeclare/shadow checks, and E3044's field
#     # clause all stopped at the constructor door. An INIT body is where a
#     # class most naturally stores into its own fields, so that is the worst
#     # place for them to be absent rather than an obscure corner.
#     #
#     # This is a KNOWN shape in this compiler, already corrected once:
#     # move_analysis.py's collector records the same bug ("the old collector
#     # walked `c.methods` only … which is why `CREATE T(x)` never poisoned
#     # anything, whatever T's INIT declared"). A dozen analyze passes walk
#     # `[c.init] + extra_inits`; this call site was the outlier.
#     #
#     # An InitDecl carries `params` and `body` and nothing else this loop
#     # wants: no `name` (hence the supplied "INIT" label), and no
#     # `return_name` / `return_type` / `extra_returns` — a constructor has no
#     # return slots — hence the defensive reads below. A plain
#     # `[c.init] + c.methods` AttributeErrors on the first class with a
#     # constructor.
#     units = [("INIT", ii) for ii in
#              (([c.init] if c.init is not None else [])
#               + list(getattr(c, "extra_inits", None) or []))]
#     units += [(m.name, m) for m in c.methods]
#     for label, method in units:
#         param_names = {p.name for p in method.params}
#         rn = getattr(method, "return_name", None)
#         if rn:
#             param_names.add(rn)
#         for er in (getattr(method, "extra_returns", None) or []):
#             param_names.add(er.name)
#         declared: dict[str, TypeRef] = {p.name: p.type for p in method.params}
#         if rn:
#             declared[rn] = method.return_type
#         for er in (getattr(method, "extra_returns", None) or []):
#             declared[er.name] = er.type
#         loc = f"{c.name}.{label}"
#         _analyze_stmts(method.body, field_names, declared,
#                        set(param_names), set(), impl_names, loc,
#                        source_file=getattr(c, "source_file", ""))
