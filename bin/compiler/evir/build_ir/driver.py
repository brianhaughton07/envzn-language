# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/driver.py — build_ir(), the one construction entry point:
# build universe + facts, run the indexers, lower every module, freeze into EvIR.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import dataclasses as _dc

import os as _os


from ..module import EvIR, BuildTarget
from .. import nodes as ir

from .builder import _Builder

from compiler.evir.value_shape import stamp_synth_shapes
from .normalize_constant_reads import normalize_constant_args, normalize_constant_reads
from .normalize_shapes import normalize_borrow_transitions
from .normalize_reference_sources import normalize_reference_sources
from .normalize_value_derefs import normalize_value_derefs
from .normalize_receivers import normalize_receivers
from .normalize_arg_ops import normalize_arg_ops
from .normalize_foreign_ops import normalize_foreign_ops
from .normalize_storage_cells import normalize_storage_cells
from .stamp_pipe_subscripts import stamp_pipe_subscripts
from .coerce_pass import coerce_stamp
from .stamp_symbols import stamp_dep_lens_closures, stamp_symbols
from .param_slots import stamp_param_slots
from ..blittability import stamp_module
from .drop_insertion import insert_module_drops
from .entry_main import build_entry_main, build_thread_entry
from .site_marks import build_site_index, stamp_site_marks, verify_site_marks
from .verify_call_kind import verify_call_kinds
from .facts_build import _build_facts, build_contracts
from .indexers import (
    _build_conv_registry,
    _compute_override_sets,
    _compute_virtual_sets,
    _index_class_constants,
    _index_class_decls,
    _index_class_fields,
    _index_class_foreign_constants,
    _index_class_method_overloads,
    _index_class_methods,
    _index_foreign_binds,
    _index_foreign_constant_modules,
    _index_foreign_constants,
    _index_foreign_type_fields,
    _index_operator_overloads,
)
from compiler.common.type_resolution import _build_type_universe, _declaring_modules


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point.
# ─────────────────────────────────────────────────────────────────────────────
def build_ir(program, dep_programs, *, target: BuildTarget, template_instantiations=None) -> EvIR:
    """Does:    projects the fully-analyzed `program` (plus its resolved `dep_programs`) into a
             frozen EvIR: builds the universe and the facts, runs the indexers, lowers the module
             and its dependencies, runs every build_ir pass in order, and freezes the result.
    When:    evir/driver.py's lower_program, once per module build, right after analysis; it is
             the ONE construction entry point both compile_module and compile_file route through.
    Expects: program: the analyzed Program; because build_ir REQUIRES its facts (no getattr
             default), a path that does not produce them fails loudly. dep_programs: a
             dependency's name mapped to its analyzed Program, or an iterable of Programs, or
             empty. target: the BuildTarget (keyword-only). template_instantiations: the
             analyzer's template collection, handed to the facts as data, or None.
    Returns: the EvIR: the root module, the lowered dependencies, the type universe, the facts
             (with their contract cache), the target, the blittability table and the dependency
             sidecars (None when there are none).
    Mutates: the process-wide instance tables in shape_queries, through
             _record_instance_templates. Under EV_DUMP_BLIT, EV_OVERLAY_DEBUG or
             EV_MONO_PRUNE_REPORT it prints to stdout.
    Fails:   never.
    Errors:  none of its own; IrBuildError from a pass or from verify_call_kinds /
             verify_site_marks propagates (the stage guard reports it as E9039, so the build
             fails), and so does a diagnostic a lowering step reports.

    Steps:
      1. build TypeUniverse  — promote program.symbols + the closures (frozen)
      2. build AnalysisFacts — narrowing(_emit/_strong), moves, guarantors,
                               cross-module instantiation catalog
      3. lower every decl    — walk bodies, attach ResolvedType to every node,
                               applying the desugars
      4. freeze + return EvIR

    When the build is monomorphized, an instance method no reachable code calls
    keeps its declaration and loses its body;
    `EV_MONO_PRUNE=0` turns that off for measurement.
    """
    _record_instance_templates(program, dep_programs)
    universe = _build_type_universe(program, dep_programs)
    facts = _build_facts(program, dep_programs, universe, template_instantiations)
    builder = _Builder(
        universe,
        facts,
        target,
        getattr(program, "expr_resolved_types", None) or {},
        getattr(program, "call_resolutions", None) or {},
        getattr(program, "operator_plans", None) or {},
    )
    builder._lambda_signatures = (
        getattr(getattr(program, "symbols", None), "lambda_signatures", None) or {}
    )
    # The universe's declaring-module map, for the IR's supertype edges.
    builder._module_of_declaration, builder._names_declared_by_module = _declaring_modules(
        program, dep_programs, getattr(program.symbols, "current_module", "") or ""
    )
    builder._class_methods = _index_class_methods(program, dep_programs)
    builder._class_decls = _index_class_decls(program, dep_programs)
    # Every overload, not the by-name collapse above — this is what resolve_overload
    # picks from so a MethodId carries the resolved callee's full signature.
    builder._method_overloads = _index_class_method_overloads(program, dep_programs)
    builder._op_overloads = _index_operator_overloads(program, dep_programs)
    builder._override_sets = _compute_override_sets(program, dep_programs)
    builder._virtual_sets = _compute_virtual_sets(program, dep_programs)
    builder._conv_registry = _build_conv_registry(program, dep_programs, universe)
    builder._class_constants = _index_class_constants(program, dep_programs, universe)
    builder._class_foreign_constants = _index_class_foreign_constants(program, dep_programs)
    builder._class_fields = _index_class_fields(program, dep_programs, universe)
    builder._foreign_binds = _index_foreign_binds(program, dep_programs)
    builder._foreign_constants = _index_foreign_constants(program, dep_programs, universe)
    builder._foreign_type_fields = _index_foreign_type_fields(program, dep_programs, universe)
    builder._foreign_constant_modules = _index_foreign_constant_modules(
        program, dep_programs, target.module_name
    )
    root = builder.lower_module(program, is_dep=False)
    # Each object class's IDENTITY record rides a method body through the
    # stamping passes below; `_lift_identities` sets it back on the class.
    root = _carry_identities(root)
    # A CONSTANT read in an OWNING position duplicates implicitly.
    # Runs IMMEDIATELY after lowering, before every stamping/normalization pass,
    # so the IrDuplicate it inserts is indistinguishable from one an explicit
    # `DUPLICATE` produced: it gets the same value_shape stamp and the same
    # borrow/deref/arg-op treatment. Inserted later it would be a node the
    # shape passes never saw, and `_ev_duplicate` would lower to a VALUE where
    # the destination wants an owning handle.
    root = normalize_constant_reads(root)
    root = stamp_synth_shapes(root, universe)  # value_shape on synth nodes
    # deps lowered BEFORE the borrow-transition pass, which indexes their methods so
    # a call to a dep method resolves its params.
    dep_iter = dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ())
    deps = tuple(builder.lower_module(dp, is_dep=True) for dp in dep_iter)
    # …and at an OWNING call / CREATE argument, which needs the deps' parameters
    # to resolve. Before the shape passes, for the reason above.
    root = stamp_pipe_subscripts(root)  # which `arr[i]` a pipe consumes — before every shape pass
    root = normalize_constant_args(root, deps, universe)
    root = normalize_borrow_transitions(root, deps, universe)  # insert borrow transitions
    root = normalize_reference_sources(root, universe)  # insert `=@` reference-source transitions
    root = normalize_value_derefs(
        root, universe, deps
    )  # insert BORROW→VALUE derefs at value edges (incl. call args)
    root = normalize_receivers(root, universe)  # insert receiver shape transitions at call sites
    root = normalize_storage_cells(
        root
    )  # TYPE_PARAM storage-cell reads → IrElementRef (never the write proxy)
    root = normalize_arg_ops(root, deps, universe)  # stamp portable arg ownership ops
    # Stamp every scalar crossing with the CoerceKind that admits
    # it. MUST run here — after every shape-transition pass above has
    # already pattern-matched the un-wrapped tree (four deref edges in
    # normalize_value_derefs.py go blind if IrCoerce sits
    # under them at an earlier stamp point) and before insert_module_drops.
    root = coerce_stamp(root, universe, deps)
    # Which parameters a body writes (or takes the address of), stated on the
    # declaration and on every read. After coerce_stamp, the last pass that builds
    # or wraps an expression, so no read is minted unstamped behind it.
    root = stamp_param_slots(root)
    # The method SYMBOL on every definition and call (constitution II.D(c)). After
    # every pass that builds a call or settles a callee, so none is minted unstamped.
    root = stamp_symbols(root, deps)
    deps = stamp_dep_lens_closures(root, deps)  # the flat base list reads a dep parent's lens list
    root = normalize_foreign_ops(root)  # every FOREIGN crossing, decided once
    root = _lift_identities(root)  # after the last stamping pass, before the entry and the drops
    # The program entry (executables only). Built stamped, after every stamping
    # pass, and before the drops — which it gets like any body.
    root = build_entry_main(root, target)
    root = build_thread_entry(root)  # the kernel's raw-thread C entry
    root = insert_module_drops(root, deps)  # Part 1: IrDrop scope-exit markers (inert)
    # Two-axis blittability: stamp trivially-COPYABLE + trivially-RELOCATABLE onto
    # every ResolvedType reachable from the IR, so a downstream verify pass or
    # emitter decision point READS the verdict instead of re-deriving it. Runs LAST
    # because it must see the final types (post arg-op / receiver / deref
    # normalization). A read-walk with a side table — no nodes are rebuilt.
    # The CallKind invariant — runs on the FINAL tree (deps included) so an
    # unstamped construction site fails the build instead of reaching the emitter,
    # where a residual adapter would quietly re-derive a plausible answer.
    verify_call_kinds(root)
    for _d in deps:
        verify_call_kinds(_d)

    # THE SITE STAMP, then its invariant — same order and same reasoning as the
    # CallKind pair above. Stamping runs on the FINAL tree so a statement created
    # by a late normalization is classified too; verifying immediately after means
    # an unstamped statement fails HERE, at the point of construction, instead of
    # reaching a hazard walk that would simply find no site and report clean.
    root = stamp_site_marks(root)
    deps = tuple(stamp_site_marks(_d) for _d in deps)  # stays a TUPLE (line 84)
    verify_site_marks(root)
    for _d in deps:
        verify_site_marks(_d)

    # The module-level index, built AFTER verification so it can only
    # ever summarise a tree whose stamps are known total — an index over an
    # unstamped tree would silently under-report, which is the failure mode the
    # whole mechanism exists to remove.
    root = _dc.replace(root, site_index=build_site_index(root))
    deps = tuple(_dc.replace(_d, site_index=build_site_index(_d)) for _d in deps)
    # The sidecar's contract CACHE, derived from that index — after it, never beside it.
    # Deriving escape verdicts at `_build_facts` time (:64, before lowering) would
    # need a second walk of the tree and stand a second escape-site authority next
    # to `site_marks`. See `build_contracts`.
    facts = build_contracts(root, facts)
    blit = stamp_module(root, deps, universe)
    if _os.environ.get("EV_DUMP_BLIT"):
        _dump_blit(root, blit)
    # The dep BODIES. `deps` above carries structure and signatures lowered from
    # `.headers`, which holds no body. The sidecars are where the bodies are, and they
    # ride as INDEXES so nothing is decoded until `EvIR.dep_body` is asked for one.
    _sc = getattr(program, "dep_sidecars", None) or None
    if _os.environ.get("EV_OVERLAY_DEBUG") and _sc:
        # The overlay census. Counts what is REACHABLE, not what is decoded — asking for
        # the count must not itself materialize anything, or the instrument becomes
        # the eager decode it exists to guard against.
        _n = sum(len(ix.method_ids()) for ix in _sc.values())
        _m = sum(ix.materialized_count() for ix in _sc.values())
        print(
            f"overlay: {len(_sc)} sidecar(s), {_n} dep method(s) reachable, "
            f"{_m} body/bodies materialized",
            flush=True,
        )
    # An instance method no reachable code in this
    # image calls keeps its declaration and loses its weak body — a third to a half
    # of instance bodies per module, up to 62% of a library's size. On whenever the
    # build is monomorphized; `EV_MONO_PRUNE=0` turns it off for measurement.
    if (
        target is not None
        and getattr(target, "monomorphized", False)
        and _os.environ.get("EV_MONO_PRUNE", "1") != "0"
    ):
        from compiler.evir.instance_reach import census, prune_instance_bodies

        root = prune_instance_bodies(root, deps)
        if _os.environ.get("EV_MONO_PRUNE_REPORT"):
            _total, _pruned = census(root)
            print(
                f"prune: {target.module_name if target else '?'}: {_pruned} of {_total} "
                f"instance method bodies pruned",
                flush=True,
            )
    return EvIR(
        root=root, deps=deps, types=universe, facts=facts, target=target, blit=blit, sidecars=_sc
    )


_IDENTITY_CARRIER = "_ev_identity_record"


def _carry_identities(root):
    """Does:    moves each class's IDENTITY record into a carrier
             method, `_ev_identity_record`, whose body is the record as one expression statement.
    When:    build_ir, right after the root module is lowered and before every stamping pass;
             _lift_identities undoes it.
    Expects: root: the lowered IrModule.
    Returns: a copy of the module in which each class with an identity record has `identity=None`
             and the carrier appended to its methods; a class with no record is kept as it is.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The record is built of Identity STRUCT CREATEs, and every stamping pass
    (arg ops, borrow transitions, coercions, symbols, …) walks method bodies, not
    `IrClass.identity`. Left on the class, its arguments reached the emitter
    unstamped and the emitter re-derived each one (fallback census `argop`).
    Carried this way, the record is stamped exactly as an `IDENTITY(T)` written
    in a body is.
    """
    from compiler.common.resolved_type import VOID

    classes = []
    for c in root.classes:
        if c.identity is None:
            classes.append(c)
            continue
        carrier = ir.IrMethod(
            name=_IDENTITY_CARRIER,
            params=(),
            return_type=VOID,
            return_name="",
            span=c.identity.span,
            body=(ir.IrExprStmt(expr=c.identity, span=c.identity.span),),
        )
        classes.append(_dc.replace(c, identity=None, methods=(*c.methods, carrier)))
    return _dc.replace(root, classes=tuple(classes))


def _lift_identities(root):
    """Does:    undoes _carry_identities: the stamped record goes back on the class and the carrier
             method leaves the tree, before any pass that would treat it as code.
    When:    build_ir, after normalize_foreign_ops (the last stamping pass) and before the entry
             main and the drops.
    Expects: root: the IrModule after the stamping passes.
    Returns: a copy of the module with each carrier's stamped record set as its class's
             `identity` and the carrier removed; a class with no carrier is kept as it is.
    Mutates: nothing.
    Fails:   never.
    Errors:  AssertionError when a carrier's first statement is not an IrExprStmt holding an
             IrStaticValue: a compiler bug, never a user error.
    """
    classes = []
    for c in root.classes:
        carrier = next((m for m in c.methods if m.name == _IDENTITY_CARRIER), None)
        if carrier is None:
            classes.append(c)
            continue
        stmt = carrier.body[0]
        assert isinstance(stmt, ir.IrExprStmt) and isinstance(stmt.expr, ir.IrStaticValue), stmt
        classes.append(
            _dc.replace(
                c, identity=stmt.expr, methods=tuple(m for m in c.methods if m is not carrier)
            )
        )
    return _dc.replace(root, classes=tuple(classes))


def _dump_blit(root, table) -> None:
    """Does:    prints the two-axis blittability verdict (copyable, relocatable) for every class in
             the module, sorted by name.
    When:    build_ir, under `EV_DUMP_BLIT=1`, after stamp_module. A read-only inspection aid:
             this is how you check what the compiler actually concluded about a type instead of
             reasoning about what it ought to conclude.
    Expects: root: the IrModule. table: the blittability table stamp_module returned.
    Returns: nothing.
    Mutates: stdout.
    Fails:   never.
    Errors:  none of its own; an error in table.classify propagates.
    """
    from compiler.common.resolved_type import ResolvedType, TypeKind

    m = {True: "yes", False: "no ", None: " ? "}
    rows = []
    for c in getattr(root, "classes", ()) or ():
        kind = TypeKind.VALUE_CLASS if getattr(c, "is_value_class", False) else TypeKind.CLASS
        tp = tuple(getattr(c, "type_params", ()) or ())
        t = ResolvedType(
            kind, c.id, tuple(ResolvedType(TypeKind.TYPE_PARAM, type(c.id)(p)) for p in tp)
        )
        v = table.classify(t)
        rows.append(
            (
                c.id.name,
                "VALUE" if kind is TypeKind.VALUE_CLASS else "class",
                f"[{','.join(tp)}]" if tp else "",
                v,
            )
        )
    rows.sort()
    print(f"\n── EV_DUMP_BLIT — {len(rows)} classes ─────────────────────────")
    # Distinct loop names: `kind` / `tp` above are a TypeKind and a tuple, and
    # rebinding them to str here is a genuine type error mypy is right to flag.
    for _name, _kindlabel, _tplabel, _v in rows:
        print(
            f"  {_kindlabel:<5} {_name + _tplabel:<42} "
            f"copyable={m[_v.copyable]} relocatable={m[_v.relocatable]}"
        )


def _record_instance_templates(program, dep_programs) -> None:
    """Does:    records every template instance's template (`ClassDecl.template_id` is `home:Name`)
             and its template arguments, so the class-shape predicates in `shape_queries` see
             `Array[X]` as an Array.
    When:    build_ir, first, before the universe is built.
    Expects: program: the analyzed Program. dep_programs: a name-to-Program mapping, an iterable
             of Programs, or None.
    Returns: nothing.
    Mutates: shape_queries' process-wide tables, through record_instance_templates and
             record_instance_args: an entry per class or interface that carries a template_id.
    Fails:   never; a declaration with no template_id is skipped.
    Errors:  never.
    """
    from compiler.evir import shape_queries

    progs = [program] + list(
        dep_programs.values() if isinstance(dep_programs, dict) else (dep_programs or ())
    )
    decls = [
        d
        for prog in progs
        for d in list(getattr(prog, "classes", None) or ())
        + list(getattr(prog, "interfaces", None) or ())
        if getattr(d, "template_id", None)
    ]
    shape_queries.record_instance_templates(
        {d.name: d.template_id.partition(":")[2] for d in decls}
    )
    shape_queries.record_instance_args(
        {d.name: tuple(getattr(d, "template_args", None) or ()) for d in decls}
    )
