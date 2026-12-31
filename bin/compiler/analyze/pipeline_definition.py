# compiler/analyze/pipeline_definition.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The analyzer pipeline: the ordered list of `Pass`es every module build runs between symbol-table
construction and lowering. `analyze.pass_registry` holds the machinery (Pass, validation, the runner);
this file holds the list, in GROUP order — stage first, then construct family among the checks —
which `_require_group_order` enforces."""

from __future__ import annotations

import os


from compiler.analyze import conversion_coherence_diagnostics
from compiler.analyze import cxx_wrapper_diagnostics
from compiler.analyze import facts as analysis_facts
from compiler.analyze import fixed_array_diagnostics
from compiler.analyze import identity_diagnostics
from compiler.analyze.acyclicity_diagnostics import diagnose_acyclicity
from compiler.analyze.arg_ownership_diagnostics import diagnose_arg_ownership
from compiler.analyze.array_bool_diagnostics import diagnose_array_bool
from compiler.analyze.blittability_diagnostics import populate_blittable_types
from compiler.analyze.blittability_diagnostics import validate_value_class_copyability
from compiler.analyze.call_type_arg_diagnostics import diagnose_call_type_args
from compiler.analyze.callsite_conformance import census_call_sites
from compiler.analyze.cleanup_self_reference_diagnostics import diagnose_cleanup_self_reference
from compiler.analyze.clone_diagnostics import _validate_auto_clones
from compiler.analyze.clone_diagnostics import _validate_clone_call_sites
from compiler.analyze.concurrency_migration_diagnostics import _validate_no_retired_concurrency
from compiler.analyze.concurrent_scope_diagnostics import (
    diagnose_concurrent_scopes,
    diagnose_current_task_uses,
)
from compiler.analyze.cross_module_diagnostics import _check_modify_contract
from compiler.analyze.cxx_restriction_diagnostics import _validate_cxx_reserved_use
from compiler.analyze.definite_return_diagnostics import diagnose_definite_return
from compiler.analyze.dict_key_diagnostics import diagnose_dict_keys

from compiler.analyze.entry_point_diagnostics import _validate_entry_class
from compiler.analyze.expr_diagnostics import adopt_octet_literal_arguments
from compiler.analyze.expr_diagnostics import diagnose_arg_coercion
from compiler.analyze.expr_diagnostics import diagnose_expr_types
from compiler.analyze.expr_diagnostics import diagnose_literal_fit
from compiler.analyze.array_allocation import diagnose_array_allocations
from compiler.analyze.expr_typing import reclassify_fixed_array_dims

# DEAD-CANDIDATE 2026-12-12 — see the commented-out `foreign_marshal` Pass below.
# from compiler.analyze.foreign_marshal import stamp_foreign_marshals
from compiler.analyze.expr_typing import type_program
from compiler.analyze.field_validity_diagnostics import diagnose_field_validity
from compiler.analyze.path_validity_proofs import prove_path_validity
from compiler.analyze.immutable_class_diagnostics import diagnose_immutable_classes
from compiler.analyze.element_receiver_diagnostics import diagnose_element_receivers
from compiler.analyze.entry_options_diagnostics import diagnose_given_calls
from compiler.analyze.field_validity_diagnostics import diagnose_return_slot_validity
from compiler.analyze.foreign_block_diagnostics import diagnose_foreign_blocks
from compiler.analyze.foreign_return_diagnostics import diagnose_foreign_results_returned
from compiler.analyze.foreign_type_diagnostics import _validate_no_foreign_type
from compiler.analyze.group_diagnostics import diagnose_group_slot_use
from compiler.analyze.group_diagnostics import populate_group_closure
from compiler.analyze.hidden_class_diagnostics import diagnose_hidden_class_definitions
from compiler.analyze.hidden_class_diagnostics import diagnose_hidden_class_usage
from compiler.analyze.hotloop_diagnostics import diagnose_hotloops
from compiler.analyze.init_field_diagnostics import diagnose_init_field_assignment
from compiler.analyze.is_valid_applicability_diagnostics import diagnose_is_valid_applicability
from compiler.analyze.is_valid_applicability_diagnostics import diagnose_status_test_applicability
from compiler.analyze.iterator_diagnostics import diagnose_iterators
from compiler.analyze.label_diagnostics import diagnose_labels
from compiler.analyze.lifetime_analysis import analyze_program as analyze_lifetimes
from compiler.analyze.loop_elision import elide_loops
from compiler.analyze.loop_index_diagnostics import diagnose_loop_index
from compiler.analyze.method_sig_diagnostics import diagnose_method_sigs
from compiler.analyze.module_checks import analyze_module
from compiler.analyze.move_analysis import analyze_program as analyze_moves_cfg
from compiler.analyze.move_rhs_diagnostics import diagnose_move_rhs
from compiler.analyze.multi_return_diagnostics import _validate_multi_assign_operator
from compiler.analyze.multi_return_diagnostics import _validate_multi_return_homogeneity
from compiler.analyze.mutex_data_access_diagnostics import (
    diagnose_mutex_data_access,
    diagnose_synchronized_subjects,
)
from compiler.analyze.namespace_diagnostics import diagnose_namespace
from compiler.analyze.ndarray_call_arg_diagnostics import diagnose_ndarray_call_arg
from compiler.analyze.ndarray_diagnostics import diagnose_ndarray
from compiler.analyze.octet_diagnostics import diagnose_octets
from compiler.analyze.foreign_scalar_diagnostics import diagnose_foreign_scalars
from compiler.analyze.oop_diagnostics import diagnose_oop
from compiler.analyze.opaque_method_call_diagnostics import diagnose_opaque_method_calls
from compiler.analyze.over_retention_diagnostics import diagnose_over_retention
from compiler.analyze.param_modes import stamp_param_ownership
from compiler.analyze.param_mutation_diagnostics import diagnose_readonly_array_write
from compiler.analyze.param_mutation_diagnostics import diagnose_readonly_field_write
from compiler.analyze.param_mutation_diagnostics import diagnose_readonly_ref_mutation
from compiler.analyze.pass_registry import Pass
from compiler.common import ces
from compiler.common.ces import CompilerInvariantError
from compiler.common.ast_node_index import build_node_index, same_shape
from compiler.analyze.acceptance.census import record_acceptance_census
from compiler.analyze.acceptance.verdict_ledger import open_verdict_ledger
from compiler.analyze.pipe_caller_diagnostics import diagnose_pipe_caller
from compiler.analyze.pipe_return_diagnostics import diagnose_pipe_returns
from compiler.analyze.rebind_source_diagnostics import diagnose_rebind_sources
from compiler.analyze.receiver_diagnostics import _validate_internal_access
from compiler.analyze.receiver_diagnostics import _validate_self_method_calls
from compiler.analyze.receiver_diagnostics import build_ref_returning_methods_by_class
from compiler.analyze.receiver_diagnostics import diagnose_cloneable_inheritance
from compiler.analyze.receiver_diagnostics import diagnose_field_existence
from compiler.analyze.receiver_diagnostics import diagnose_internal_access
from compiler.analyze.receiver_diagnostics import diagnose_method_existence
from compiler.analyze.recovery_diagnostics import diagnose_recover_catch_type
from compiler.analyze.recovery_diagnostics import diagnose_recovery
from compiler.analyze.recursive_value_type_diagnostics import diagnose_recursive_value_type
from compiler.analyze.reference_checker import check_references
from compiler.analyze.reference_field_diagnostics import _collect_reference_returning_methods
from compiler.analyze.reference_field_diagnostics import (
    _collect_reference_returning_methods_positions,
)
from compiler.analyze.reference_field_diagnostics import _validate_local_handles
from compiler.analyze.reference_field_diagnostics import _validate_reference_fields
from compiler.analyze.reference_field_diagnostics import _validate_reference_returns
from compiler.analyze.reference_init_diagnostics import diagnose_reference_init
from compiler.analyze.reference_op_diagnostics import _reject_rebind_on_non_reference
from compiler.analyze.reference_op_diagnostics import _reject_shared_bind_outside_init
from compiler.analyze.reference_op_diagnostics import diagnose_reference_op
from compiler.analyze.return_slot_diagnostics import diagnose_return_slots

from compiler.analyze.shared_class_diagnostics import diagnose_shared_classes
from compiler.analyze.shared_eligibility_diagnostics import populate_shared_eligible_types
from compiler.analyze.shared_layout_diagnostics import diagnose_shared_layout
from compiler.analyze.shift_diagnostics import diagnose_shifts
from compiler.analyze.singleton_diagnostics import diagnose_singleton
from compiler.analyze.status_exhaustiveness_diagnostics import (
    diagnose_match_exhaustive,
    diagnose_status_exhaustiveness,
    diagnose_status_literal_places,
)
from compiler.analyze.style_diagnostics import diagnose_style
from compiler.analyze.template_qualifier_diagnostics import check_forwarded_argument_constraints
from compiler.analyze.template_qualifier_diagnostics import validate_qualifier_definitions
from compiler.analyze.template_qualifier_diagnostics import validate_qualifier_instantiations
from compiler.analyze.template_expansion_diagnostics import diagnose_expansive_templates
from compiler.analyze.internal_type_visibility_diagnostics import diagnose_internal_type_visibility
from compiler.analyze.temporary_borrow_diagnostics import diagnose_temporary_borrows
from compiler.analyze.format_calls import (
    classify_format_arguments,
    diagnose_format_argument_confinement,
)
from compiler.analyze.undefined_type_diagnostics import diagnose_undefined_types
from compiler.analyze.call_resolutions import record_call_resolutions
from compiler.analyze.operator_plans import record_operator_plans
from compiler.analyze.expression_type_proofs import prove_expression_types
from compiler.analyze.conversion_proofs import prove_conversions
from compiler.analyze.operator_proofs import prove_operators
from compiler.analyze.object_shape_proofs import (
    prove_interface_signatures,
    prove_object_shapes,
    prove_super_calls,
)
from compiler.analyze.qualifier_licence import diagnose_unlicensed_generics, prove_licensed_generics
from compiler.analyze.access_proofs import prove_access
from compiler.analyze.ownership_proofs import (
    prove_call_and_target_ownership,
    prove_field_ownership,
    prove_fields_initialized,
    prove_operator_fit,
    prove_stable_handle_modes,
    prove_unmovable_names,
    prove_vacuous_ownership,
)
from compiler.analyze.control_flow_proofs import prove_control_flow, prove_if_chains
from compiler.analyze.array_proofs import prove_arrays
from compiler.analyze.foreign_proofs import prove_foreign
from compiler.analyze.return_proofs import prove_returns
from compiler.analyze.primitive_proofs import prove_primitives
from compiler.analyze.module_proofs import prove_module_names
from compiler.analyze.generic_proofs import (
    prove_conjunctions,
    prove_generics_absent,
    prove_instance_qualifiers,
)
from compiler.analyze.concurrency_proofs import prove_concurrency
from compiler.analyze.style_proofs import prove_style
from compiler.analyze.serde_proofs import prove_serde
from compiler.analyze.resolve_names import (
    build_run_type_universe,
    check_expression_type_refusals,
    ensure_expression_types_resolved,
    resolve_declared_types,
    resolve_expression_types,
)
from compiler.analyze.union_diagnostics import (
    validate_union_arm_reads,
    validate_union_arm_writes,
    validate_union_arms,
    validate_union_kernel_only,
)
from compiler.analyze.foreign_bind_diagnostics import validate_element_facts_kernel_only
from compiler.analyze.unreachable_diagnostics import diagnose_unreachable
from compiler.analyze.unsafe_access_diagnostics import diagnose_unsafe_access
from compiler.analyze.usage_scan_diagnostics import diagnose_usage_scans
from compiler.analyze.value_class_diagnostics import diagnose_value_class
from compiler.analyze.support import populate_callee_index


def _vouch_module(program, claim_name: str, rule: str) -> None:
    """Does:    vouches a module-level claim after a module-level rule ran to the end and held.
    When:    _recursive_value_types and _acyclicity, after their diagnostics.
    Expects: program: the Program. claim_name: the claim's name in acceptance/obligations.
             rule: the rule's name.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch_module_rule.
    Fails:   does nothing with no ledger, no entry for the program, or the claim not owed.
    Errors:  never.
    """
    from compiler.analyze.acceptance.proof import vouch_module_rule

    vouch_module_rule(program, claim_name, rule)


def _recursive_value_types(p, ctx) -> None:
    """Does:    runs the recursive value-type check, then vouches VALUE_TYPES_FINITE (E4028
             held).
    When:    the analyzer pipeline's recursive_value_type pass, built here.
    Expects: p: the Program. ctx: the pass context, carrying dep_programs.
    Returns: nothing.
    Mutates: the verdict ledger.
    Fails:   never quietly.
    Errors:  E4028 from diagnose_recursive_value_type, fatal, so the build fails.
    """
    diagnose_recursive_value_type(p, ctx.dep_programs)
    _vouch_module(p, "VALUE_TYPES_FINITE", "recursive_value_type")  # E4028 held


def _acyclicity(p, ctx) -> None:
    """Does:    runs the strong-reference cycle check, then vouches OWNERSHIP_ACYCLIC (E3033
             held).
    When:    the analyzer pipeline's acyclicity pass, built here.
    Expects: p: the Program, carrying shared_eligible_types. ctx: the pass context, carrying
             dep_programs.
    Returns: nothing.
    Mutates: the verdict ledger.
    Fails:   never quietly.
    Errors:  E3033 from diagnose_acyclicity, fatal, so the build fails.
    """
    diagnose_acyclicity(p, ctx.dep_programs)
    _vouch_module(p, "OWNERSHIP_ACYCLIC", "acyclicity")  # E3033 held


def build_pipeline(lint: bool = False) -> "list[Pass]":
    """Does:    constructs the analyzer pipeline as an ordered `Pass` list: the source of truth
             for analyzer-pass ordering, each pass tagged with its stage and family and the
             list checked to run in group order.
    When:    analyze/driver (analyze_program, analyze_single_file: whole, or through
             resolution_prefix for run 1); `lint=True` only from the `envzn lint` front door.
             Several *_diagnostics.py docstrings and tests refer to it.
    Expects: lint: True to append the lint-only advisory detectors, each at the end of its own
             group.
    Returns: the passes. A normal build never passes `lint=True`, so it stays errors-only and
             byte-identical.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  CompilerInvariantError from _with_stage_and_family for a pass with no valid tag,
             and from _require_group_order for a pass listed out of group order.

    Each `Pass` wraps an existing diagnostic / validator; `requires` and `produces` name the
    side-tables it reads / writes (see `analyze/pass_registry.py`), so `run_pipeline` rejects a
    mis-order before any pass runs. Adding a pass: append a `Pass(...)` at the right point with
    its `requires` / `produces`, and its tag to _PASS_STAGE_AND_FAMILY.
    """

    def _src(p):
        """Does:    reads the program's source file.
        When:    the passes that need a fallback location.
        Expects: p: the Program.
        Returns: its source_file; "" when it has none (the merged program).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return getattr(p, "source_file", "")

    def _expr_typing(p, ctx):
        """Does:    runs expression typing, filling `program.expr_types` and the assignment-target
                 side table (only the typing walk holds a live Scope, so an assignment's
                 destination type is captured there or nowhere).
        When:    the expr_typing pass.
        Expects: p: the Program, carrying symbols. ctx: the pass context, or None.
        Returns: nothing.
        Mutates: p.assign_target_types and p.expr_types, replaced; in an instantiation round, the
                 expression types retargeted at this module's instances (a dependency's
                 published signature names the generic).
        Fails:   never quietly.
        Errors:  none of its own; type_program's diagnostics.
        """
        # The assignment-target side table rides alongside expr_types —
        # only the typing walk holds a live Scope, so the destination type of an
        # assignment is captured there or nowhere.
        p.assign_target_types = {}
        p.expr_types = type_program(p, p.symbols, p.assign_target_types)
        if ctx is not None and ctx.instantiation_round:
            # A dependency's published signature names the generic; point it
            # at this module's instance like every signature the module owns.
            from compiler.analyze.templates.retarget import retarget_expr_types

            retarget_expr_types(p, ctx.instance_items, ctx.instance_templates)

    def _collect_ref_methods(p, ctx):
        """Does:    collects the REFERENCE-returning methods across the program and its
                 dependencies.
        When:    the collect_ref_returning_methods pass.
        Expects: p: the Program. ctx: the pass context, carrying dep_programs.
        Returns: nothing.
        Mutates: p.ref_returning_methods.
        Fails:   never.
        Errors:  none of its own; a callee's error propagates.
        """
        p.ref_returning_methods = _collect_reference_returning_methods(p, ctx.dep_programs)

    def _collect_ref_by_class(p, ctx):
        """Does:    builds the class -> REFERENCE-returning methods map, for chain validation.
        When:    the collect_ref_returning_by_class pass.
        Expects: p: the Program. ctx: the pass context, carrying dep_programs.
        Returns: nothing.
        Mutates: p.ref_returning_by_class.
        Fails:   never.
        Errors:  none of its own; a callee's error propagates.
        """
        p.ref_returning_by_class = build_ref_returning_methods_by_class(
            p, list((ctx.dep_programs or {}).values()) or None
        )

    def _clone_validation(p, ctx):
        """Does:    runs the clone checks: the AUTO METHOD clone() cascade, then the call-site
                 receiver check, judging a DUPLICATE operand by its resolved type.
        When:    the clone_validation pass, once the verdict ledger is open.
        Expects: p: the Program. ctx: the pass context, carrying dep_programs and node_index.
        Returns: nothing.
        Mutates: what ensure_expression_types_resolved fills when it runs; the verdict ledger.
        Fails:   never quietly.
        Errors:  the diagnostics of _validate_auto_clones and _validate_clone_call_sites.

        clone() calls accept subclasses of Cloneable, so the call-site check is passed the
        transitive EXTENDS closure when the symbol tables carry it.
        """
        # AUTO METHOD clone() cascade + call-site receiver check.
        # clone() calls accept subclasses-of-Cloneable, so pass the
        # transitive EXTENDS closure when symbols carry it.
        cloneable_classes = _validate_auto_clones(p, ctx.dep_programs, src=_src(p))
        tables = getattr(p, "symbols", None)
        closure = (
            getattr(tables, "cloneable_classes", set()) if tables is not None else cloneable_classes
        )
        # The DUPLICATE operand is judged by its resolved type.
        ensure_expression_types_resolved(p, ctx.node_index)
        _validate_clone_call_sites(p, closure, src=_src(p), index=ctx.node_index)

    def _build_node_index(p, ctx):
        """Does:    builds the program's node index once, for every check to query.
        When:    the node_index pass.
        Expects: p: the Program. ctx: the pass context.
        Returns: nothing.
        Mutates: ctx.node_index.
        Fails:   never.
        Errors:  none of its own; build_node_index's propagate.
        """
        ctx.node_index = build_node_index(p, _src(p))

    def _open_verdict_ledger(p, ctx):
        """Does:    opens one verdict entry, owing everything, for every node the index reached.
        When:    the verdict_ledger pass.
        Expects: p: the Program. ctx: the pass context, carrying node_index.
        Returns: nothing.
        Mutates: ctx.verdict_ledger and p.verdict_ledger (on the program too, as the analyzer's
                 other facts travel: a rule vouches through the program it already reads).
        Fails:   never.
        Errors:  none of its own; open_verdict_ledger's propagate.
        """
        ctx.verdict_ledger = open_verdict_ledger(ctx.node_index)
        # On the program too, as the analyzer's other facts travel: a rule vouches
        # through the program it already reads (acceptance/proof.vouch).
        p.verdict_ledger = ctx.verdict_ledger

    def _verify_node_index(p, ctx):
        """Does:    refuses a pipeline in which a pass after `node_index` reshaped the tree, by
                 comparing the index with one rebuilt now.
        When:    the node_index_verify instrument, at the end of the pipeline.
        Expects: p: the Program. ctx: the pass context, carrying node_index.
        Returns: nothing.
        Mutates: nothing.
        Fails:   never quietly.
        Errors:  CompilerInvariantError naming the first difference: reshaping is a prepare's
                 job, and every prepare runs before the index is built.
        """
        problem = same_shape(ctx.node_index, build_node_index(p, _src(p)))
        if problem is not None:
            raise CompilerInvariantError(
                f"node index stale at the end of the pipeline: {problem}. A pass "
                f"after `node_index` reshaped the tree; reshaping is a prepare's "
                f"job, and every prepare runs before the index is built"
            )

    def _entry_checks(p, ctx):
        """Does:    runs the I.N.c.v entry-class checks when the module declares an entry point,
                 then vouches ENTRY_CLASS_SHAPE (E9036 / E9037 / E9069 held, or no entry class to
                 judge).
        When:    the entry_checks pass.
        Expects: p: the Program. ctx: the pass context, carrying entry_point, folder and
                 module_name.
        Returns: nothing.
        Mutates: the verdict ledger.
        Fails:   skips the checks when there is no entry point.
        Errors:  the diagnostics of _validate_entry_class.
        """
        # I.N.c.v entry-class semantic checks; gated on entry_point existing.
        ep = ctx.entry_point
        from compiler.analyze.acceptance.proof import vouch_module_rule

        if ep is not None:
            _validate_entry_class(ep, p, ctx.folder / f"{ctx.module_name}.json")
        # The positive branch: E9036 / E9037 / E9069 held, or
        # the module declares no entry point, so there is no entry class to judge.
        vouch_module_rule(p, "ENTRY_CLASS_SHAPE", "entry_point")

    T_EXPR = frozenset({"expr_types"})
    T_INDEX = frozenset({"node_index"})
    T_CALLEE = frozenset({"callee_index"})
    T_REF = frozenset({"ref_returning_methods", "ref_returning_by_class", "handle_guarantors"})

    passes: "list[Pass]" = [
        # ══ PREPARE — the facts the checks read, built before any check runs ══════════════════════
        # In the order the facts depend on each other; every check below sees the finished program.
        # The type universe FIRST: the typer is the
        # conversion algebra's first caller, and the algebra reads resolved types,
        # so the universe they resolve against exists before anything is typed.
        # Nothing before `resolve_names` changes what it holds.
        Pass("type_universe", build_run_type_universe, produces=frozenset({"type_universe"})),
        Pass(
            "reclassify_fixed_array",
            lambda p, ctx: reclassify_fixed_array_dims(p, p.symbols),
            produces=frozenset({"fixed_array_dims"}),
        ),  # typing reads the rewritten dims
        # DEAD-CANDIDATE 2026-12-12 — the FOREIGN Dictionary expansion runs once, before
        # run 1, beside the other source synthesis (analyze/driver.py), so it is reported
        # once and COLLECT sees its CREATE; remove after a clean full-suite run.
        # # The class a FOREIGN Dictionary return is marshalled into, as a
        # # TypeRef on the declaration — a template use COLLECT must see (run 1).
        # Pass(
        #     "foreign_marshal",
        #     lambda p, ctx: stamp_foreign_marshals(p),
        #     produces=frozenset({"foreign_marshal"}),
        # ),
        # The GROUP membership closure (I.K.ii(a)). MUST precede BOTH
        # qualifier checks: the definition-site EXCEPT check (E2113, next pass)
        # and the use-site satisfaction check (E2114,
        # `template_qualifier_instantiations`) both ask "is this type a member
        # of that group?", and a group may name another group — so `String`
        # satisfies `Collectable` through `Text`, which no single `.members`
        # list holds. Carries its own diagnostics (E6080/E6081/E6082) and the
        # cycle check that keeps the closure terminating.
        Pass("group_closure", populate_group_closure, produces=frozenset({"group_closure"})),
        # Blittability closure (I.J.i.b + Appendix "Blittable types") — populates
        # `program.symbols.blittable_types`. Still needed: the emitter
        # reads the set (SSO read-wrap, fixed-dims value-array branch) and
        # the kernel-header trait emission (`ev_is_blittable<S>`). The
        # former E2098 "value-array element must be blittable" enforcement
        # pass RETIRED with the object-array migration: a
        # non-blittable `T[]` now lowers to `_ObjectArray<T>` (clone-on-
        # copy), so `T[]` is universal for every T — it is no longer an
        # error. Code E2098 stays reserved.
        Pass("blittability", populate_blittable_types, produces=frozenset({"blittable_types"})),
        # A plain NON-BLITTABLE parameter
        # OWNS its argument. Stamped here, once blittability is known and before
        # any pass reads the owning flag (move analysis, argument ownership,
        # build_ir). See analyze/param_modes.py.
        Pass("param_ownership", stamp_param_ownership),
        Pass(
            "expr_typing",
            _expr_typing,
            produces=T_EXPR,
            requires=frozenset({"fixed_array_dims", "type_universe"}),
        ),
        # The callee index — one whole-program walk, produced once and read by
        # every call-site arm downstream. Building it per call site would be quadratic.
        Pass(
            "callee_index",
            lambda p, ctx: populate_callee_index(p, getattr(ctx, "dep_programs", None)),
            produces=T_CALLEE,
        ),
        Pass(
            "collect_ref_returning_methods",
            _collect_ref_methods,
            produces=frozenset({"ref_returning_methods"}),
        ),
        Pass(
            "collect_ref_returning_by_class",
            _collect_ref_by_class,
            produces=frozenset({"ref_returning_by_class"}),
        ),
        # ARC shared-eligibility.
        # Producer: attaches `program.shared_eligible_types` (every SHARED
        # CLASS — each is owned via `_ev_shared<T>`).
        # Consumed by the emitter's lowering. Emits no diagnostics; the
        # force-borrow / acyclicity / layout errors (E3032/E3033/E3049) land
        # in their own later passes.
        Pass(
            "shared_eligibility",
            lambda p, ctx: populate_shared_eligible_types(p, ctx.dep_programs),
            produces=frozenset({"shared_eligible_types"}),
        ),
        # The node index (common/ast_node_index): ONE walk, queried by every check.
        # LAST of the prepares on purpose — every pass that reshapes the tree
        # (reclassify_fixed_array, serde_inject, serde_prune) is a prepare, so the
        # index is current for every check that follows.
        Pass("node_index", _build_node_index, produces=frozenset({"node_index"})),
        # The verdict ledger (analyze/acceptance): one entry per indexed node, each
        # owing the obligations its kind declares. Opened before every check, so a
        # check can discharge from its positive branch; it reads the index and
        # reshapes nothing. It reports; it does not yet refuse a build.
        Pass(
            "verdict_ledger",
            _open_verdict_ledger,
            requires=T_INDEX,
            produces=frozenset({"verdict_ledger"}),
        ),
        # Names resolved FIRST: every declaration-position
        # TypeRef and every supertype ref resolved once, strictly, against the
        # type universe it builds here — a name nothing declares is a recorded
        # refusal, never a guessed type parameter. E2103 decides from it.
        Pass(
            "resolve_names",
            resolve_declared_types,
            requires=T_INDEX,
            produces=frozenset({"resolved_declared_types"}),
        ),
        # Expression types dual-written as resolved types:
        # every TypeRef in `expr_types` resolved in its expression's own scope, so
        # the family migrations read one answer (`resolved_type_of`).
        Pass(
            "resolve_expression_types",
            resolve_expression_types,
            requires=T_INDEX | frozenset({"expr_types", "resolved_declared_types"}),
            produces=frozenset({"expr_resolved_types"}),
        ),
        # An integer literal passed where a `binary` is expected ADOPTS that
        # type (`append(0x3F)`), and every later pass must see the adopted type.
        # This was a write made from inside the `arg_coercion` CHECK, so a pass
        # saw `int64` or `binary` for the same literal depending on whether it
        # ran before or after that check. Needs the callee index: which slot an
        # argument lands in is a resolved-overload question. The refusals
        # (E2147 / E2136) stay in `arg_coercion`.
        Pass(
            "octet_literal_adoption",
            lambda p, ctx: adopt_octet_literal_arguments(p),
            requires=T_INDEX | T_CALLEE | frozenset({"expr_resolved_types"}),
            produces=frozenset({"octet_literal_types"}),
        ),
        # Each call's resolution, recorded ONCE: the
        # overload the analyzer chose, the class that declares it (an ancestor,
        # for an inherited member) and a static call's owner — after the octet
        # adoption, so the argument types it resolves against are final. build_ir
        # reads the record instead of resolving the call again.
        Pass(
            "call_resolutions",
            record_call_resolutions,
            requires=T_INDEX | T_CALLEE | frozenset({"expr_resolved_types", "octet_literal_types"}),
            produces=frozenset({"call_resolutions"}),
        ),
        # Each operator's lowering, decided ONCE: which
        # method it calls, the swap, the negation, the widening — and the overload
        # a method arm calls, added to the call records. build_ir follows the plan.
        Pass(
            "operator_plans",
            record_operator_plans,
            requires=T_INDEX | T_CALLEE | frozenset({"expr_resolved_types", "call_resolutions"}),
            produces=frozenset({"operator_plans"}),
        ),
        # ══ CHECK — legality and advisory rules, grouped by construct family (pass_registry.PASS_FAMILIES) ════
        # ── check · module ────────────────────────────────────────────────────────────────────────
        # Names the retired tables do not list; types that are not kernel-internal.
        Pass("module_proofs", prove_module_names, requires=T_INDEX | frozenset({"verdict_ledger"})),
        # E2103 undefined-type — every type name in a declaration position
        # must resolve to a known type. Runs BEFORE the E2114 use-site check
        # so an unresolved cross-module type (e.g. `Array[Logger::Field]` when
        # Logger was never built) is reported as "type not found", not as a
        # misleading qualifier violation. The instantiation pass below skips
        # unresolved args via the shared `name_resolves` predicate.
        Pass(
            "undefined_type",
            lambda p, ctx: diagnose_undefined_types(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX | frozenset({"resolved_declared_types"}),
        ),
        # E2157 — I.N (f): naming another module's INTERNAL type. An instance's
        # body belongs to its template's home module. Reachable once a dependency
        # publishes its INTERNAL classes; until then E2103 answers first.
        Pass(
            "internal_type_visibility",
            lambda p, ctx: diagnose_internal_type_visibility(p, index=ctx.node_index),
            requires=T_INDEX,
            after=frozenset({"undefined_type"}),
        ),
        Pass(
            "union_kernel_only",
            lambda p, ctx: validate_union_kernel_only(p, ctx.module_name, src=_src(p)),
        ),
        # E2174 — `ELEMENT OF T` is the array floor's, kernel-only (`LAYOUT OF T` is not).
        Pass(
            "element_facts_kernel_only",
            lambda p, ctx: validate_element_facts_kernel_only(p, ctx.module_name, src=_src(p)),
        ),
        # E6110 / E6111 — what a UNION arm may be, and when an owning arm may be
        # written. Only the kernel
        # declares a union (E6062), so these are kernel checks.
        Pass(
            "union_arms",
            lambda p, ctx: validate_union_arms(p, ctx.module_name, src=_src(p)),
            after=frozenset({"union_kernel_only"}),
        ),
        Pass(
            "union_arm_writes",
            lambda p, ctx: validate_union_arm_writes(p, ctx.module_name, src=_src(p)),
            after=frozenset({"union_arms"}),
        ),
        # E6119 — a UNION arm is read only where its tag is proven to name it.
        Pass(
            "union_arm_reads",
            lambda p, ctx: validate_union_arm_reads(p, ctx.module_name, src=_src(p)),
            after=frozenset({"union_arm_writes"}),
        ),
        Pass(
            "analyze_module",
            lambda p, ctx: analyze_module(
                p,
                ctx.target,
                module_name=ctx.module_name,
                dep_programs=ctx.dep_programs,
                kernel_surface=ctx.kernel_surface,
                entry_class_name=(
                    ctx.entry_point.class_name if ctx.entry_point is not None else None
                ),
                index=ctx.node_index,
            ),
            requires=T_INDEX,
            produces=frozenset({"modify_method_names"}),
            # `undefined_type` is the AUTHORITATIVE "type not found" (E2103);
            # the namespace arm in here declines a name it already reported
            # itself, which only works when it has already run.
            after=frozenset({"undefined_type"}),
        ),
        # Ungated: a module with no entry point is judged
        # too (it has no entry class), so the claim is proven there, not skipped.
        Pass("entry_checks", _entry_checks),
        # ── check · object-oriented ───────────────────────────────────────────────────────────────
        # Declaration shapes, proven from the declaration whole.
        Pass(
            "object_shape_proofs",
            prove_object_shapes,
            requires=T_INDEX | frozenset({"verdict_ledger"}),
        ),
        # Names, fields, calls and CREATE targets, by each rule's positive condition.
        Pass(
            "access_proofs",
            prove_access,
            requires=T_INDEX
            | frozenset({"verdict_ledger", "expr_resolved_types", "call_resolutions"}),
        ),
        Pass(
            "singleton",
            lambda p, ctx: diagnose_singleton(p, src=_src(p), module_name=ctx.module_name),
        ),
        Pass(
            "value_class",
            lambda p, ctx: diagnose_value_class(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX | frozenset({"expr_resolved_types"}),
        ),
        # NAMESPACE body rules: CONSTANT-only data (E1107), no MODIFY (E1108).
        Pass("namespace", lambda p, ctx: diagnose_namespace(p, src=_src(p))),
        # HIDDEN class modifier (language_version 2.0). Both passes
        # are purely structural (no typing) and run on every module.
        # Definition-site (E1130) and
        # use-site (E1131) — a HIDDEN class name may appear only as a
        # CREATE target.
        Pass("hidden_class_definitions", lambda p, ctx: diagnose_hidden_class_definitions(p)),
        Pass(
            "hidden_class_usage",
            lambda p, ctx: diagnose_hidden_class_usage(
                p, getattr(ctx, "dep_programs", None), index=ctx.node_index
            ),
            requires=T_INDEX,
        ),
        # A value type (STRUCT / VALUE CLASS) that contains itself by value —
        # directly or through a chain of by-value members/bases — has infinite
        # size (E4028). The value-type analogue of E3033; shares the emitter's
        # structural class-ordering edge definition. No-op without value types.
        Pass("recursive_value_type", _recursive_value_types),
        # E1134 — a declared VALUE CLASS must be able to keep its copy-by-value
        # promise. NARROW by design: fires only on a field that can be neither
        # copied nor cloned (mutex / condvar / rawthread / opaque), NOT on mere
        # non-blittability (DynamicString, DynamicByteBuffer and HashBucket are
        # all legitimately non-blittable VALUE CLASSes). See the pass docstring.
        Pass("value_class_copyability", validate_value_class_copyability),
        Pass(
            "oop_diagnostics",
            lambda p, ctx: diagnose_oop(p, index=ctx.node_index),
            requires=T_INDEX,
        ),
        Pass(
            "method_sig_diagnostics",
            lambda p, ctx: diagnose_method_sigs(p, index=ctx.node_index),
            requires=T_INDEX,
        ),
        Pass(
            "internal_access_receiver",
            lambda p, ctx: diagnose_internal_access(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        Pass(
            "method_existence",
            lambda p, ctx: diagnose_method_existence(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        Pass(
            "field_existence",
            lambda p, ctx: diagnose_field_existence(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        Pass("cloneable_inheritance", lambda p, ctx: diagnose_cloneable_inheritance(p)),
        Pass(
            "init_field_assignment",
            lambda p, ctx: diagnose_init_field_assignment(
                p, ctx.dep_programs, index=ctx.node_index
            ),
            requires=T_INDEX | frozenset({"verdict_ledger"}),
        ),
        # T_EXPR: the REFERENCE-argument read point resolves each
        # call's callee through arg_ownership's `_callee_params`, which types a
        # `local->m(x)` receiver from `program.expr_types`. The pass reads
        # `program.symbols` / `program.expr_types` directly; declaring the
        # requirement makes the ordering a checked fact, not an accident.
        # E6114–E6118 — the five rules of an IMMUTABLE CLASS (I.K.i(c)).
        Pass(
            "immutable_classes",
            diagnose_immutable_classes,
            requires=T_INDEX | frozenset({"expr_resolved_types"}),
        ),
        # E2179 — a member of an EMPTY-able object-array element needs IS VALID first.
        Pass(
            "element_receivers",
            diagnose_element_receivers,
            requires=T_INDEX | frozenset({"expr_resolved_types"}),
        ),
        # E9075 — `given(name)` on an options class names a declared option (I.N(c.v)).
        Pass(
            "entry_options_given",
            diagnose_given_calls,
            requires=T_INDEX | frozenset({"expr_resolved_types"}),
        ),
        Pass(
            "field_validity",
            lambda p, ctx: diagnose_field_validity(p, ctx.dep_programs, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        Pass(
            "self_method_calls",
            lambda p, ctx: _validate_self_method_calls(p, ctx.dep_programs, index=ctx.node_index),
            requires=T_INDEX,
        ),
        Pass(
            "internal_access_xmodule",
            lambda p, ctx: _validate_internal_access(
                p, ctx.module_name, ctx.dep_programs, index=ctx.node_index
            ),
            requires=T_INDEX,
        ),
        Pass(
            "opaque_method_calls",
            lambda p, ctx: diagnose_opaque_method_calls(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        Pass(
            "cleanup_self_reference",
            lambda p, ctx: diagnose_cleanup_self_reference(p, index=ctx.node_index),
            requires=T_INDEX,
        ),
        Pass(
            "clone_validation", _clone_validation, requires=T_INDEX | frozenset({"verdict_ledger"})
        ),
        # MODIFY contract check (E1098): a method NOT marked `MODIFY` must not
        # mutate `*this`. Mutation paths:
        #   (1) direct field write — `SelfAssignStmt` / `IndexedAssignStmt` on a
        #       self field;
        #   (2) sibling `MODIFY` call — `->mutateMethod()` on `*this` where the
        #       sibling is in this class's MODIFY set;
        #   (3) self-field-chain `MODIFY` call — `.field->mutateMethod()` (or
        #       longer chain) where the resolved receiver class's method is
        #       MODIFY.
        # Path (3) is the one C++ does NOT catch on its own when the field is
        # `std::unique_ptr<T>` — `unique_ptr<T>::operator->()` returns `T*`, so
        # const-method calls through unique_ptr fields silently allow non-const
        # member-function calls. This pass closes that hole.
        #
        # Was the last statement inside `analyze_module` until 3b,
        # then a sibling pass — and the dependency it always had (the MODIFY
        # name registry that analyze_module installs) is DECLARED and enforced
        # by `validate_pipeline` rather than implied by call-site adjacency.
        Pass(
            "modify_contract",
            lambda p, ctx: _check_modify_contract(p, ctx.dep_programs),
            requires=frozenset({"modify_method_names"}),
        ),
        # ── check · primitives ────────────────────────────────────────────────────────────────────
        # Literals in range, integer indices, and the operator-vacuous claims.
        Pass(
            "primitive_proofs",
            prove_primitives,
            requires=T_INDEX | frozenset({"verdict_ledger", "expr_resolved_types"}),
        ),
        # I.C literal-fit: every float literal, and an integer literal a float slot
        # stores, lands on a finite value of the type it adopts (E1027) — wherever
        # it sits, not only as a declaration's initializer.
        Pass(
            "literal_fit",
            lambda p, ctx: diagnose_literal_fit(p, ctx.node_index),
            requires=T_INDEX | frozenset({"verdict_ledger", "expr_resolved_types"}),
        ),
        # I.F.ii(c.iv): illegal shifts. Needs operand types, so it sits after
        # expr_typing; the emitter checks at runtime only what this cannot prove.
        Pass(
            "shift_diagnostics",
            lambda p, ctx: diagnose_shifts(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX | frozenset({"verdict_ledger"}),
        ),
        # I.D.i: the octet's own rules — no arithmetic, hex/binary literals,
        # a uint8 shift count. Needs operand types, so it sits beside the shift
        # pass. WARNINGS while the corpus is measured; the flip to fatal is a
        # severity change in the catalog, not a change here.
        Pass(
            "octet_diagnostics",
            lambda p, ctx: diagnose_octets(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX | frozenset({"verdict_ledger"}),
        ),
        # A FOREIGN_TYPE scalar (`nfds_t`) lands nowhere
        # implicitly and has no arithmetic. Needs operand types, like the octet pass.
        Pass(
            "foreign_scalar_diagnostics",
            lambda p, ctx: diagnose_foreign_scalars(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        # ── check · arrays-collections ────────────────────────────────────────────────────────────
        # Array claims an array's parts, or the absence of an array, make true.
        Pass(
            "array_proofs",
            prove_arrays,
            requires=T_INDEX | frozenset({"verdict_ledger", "expr_resolved_types"}),
        ),
        # Dense N-D array: blittable element (E2121), subscript rank (E2122),
        # positive fixed extent (E2123). Must reject a non-blittable element here,
        # before emit, so the _NdArray static_assert is never the clang gate.
        Pass(
            "ndarray",
            lambda p, ctx: diagnose_ndarray(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX | frozenset({"verdict_ledger", "expr_resolved_types"}),
            produces=frozenset({"nd_shapes_judged"}),
        ),
        Pass(
            "fixed_array_diagnostics",
            lambda p, ctx: fixed_array_diagnostics.run(
                p, p.symbols, source_file=_src(p), index=ctx.node_index
            ),
            requires=T_INDEX
            | frozenset({"verdict_ledger", "nd_shapes_judged", "expr_resolved_types"}),
        ),
        Pass(
            "ndarray_call_arg",
            lambda p, ctx: diagnose_ndarray_call_arg(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        Pass(
            "dict_keys",
            lambda p, ctx: diagnose_dict_keys(p, ctx.dep_programs, index=ctx.node_index),
            requires=T_INDEX | frozenset({"verdict_ledger"}),
        ),
        Pass(
            "array_bool",
            lambda p, ctx: diagnose_array_bool(p, index=ctx.node_index),
            requires=T_INDEX,
        ),
        # An array allocation is CREATE(), CREATE(n) or CREATE(source)
        # (E2057 / E2074).
        Pass(
            "array_allocations",
            lambda p, ctx: diagnose_array_allocations(p, ctx.node_index),
            requires=T_INDEX | frozenset({"expr_resolved_types"}),
        ),
        # ── check · serde ─────────────────────────────────────────────────────────────────────────
        # A class with no AUTO codec has no serialization shape to get wrong.
        Pass("serde_proofs", prove_serde, requires=T_INDEX | frozenset({"verdict_ledger"})),
        # ── check · types-expressions ─────────────────────────────────────────────────────────────
        # The typed facts, proven (Phase 9 of 11, step 4): every `*_TYPED` obligation
        # an expression's settled type discharges, read through `proven_type`.
        Pass(
            "expression_type_proofs",
            prove_expression_types,
            requires=T_INDEX
            | frozenset(
                {
                    "verdict_ledger",
                    "expr_resolved_types",
                    "resolved_declared_types",
                    "octet_literal_types",
                }
            ),
        ),
        # Stored values, proven to convert: the conversion algebra's strict yes for a
        # declaration, an assignment, a field write and an element write.
        Pass(
            "conversion_proofs",
            prove_conversions,
            requires=T_INDEX
            | frozenset(
                {
                    "verdict_ledger",
                    "expr_resolved_types",
                    "resolved_declared_types",
                    "octet_literal_types",
                }
            ),
        ),
        # Operators, proven defined from the language's operator table, or from the
        # recorded method the operator plan routes them to.
        Pass(
            "operator_proofs",
            prove_operators,
            requires=T_INDEX
            | frozenset(
                {"verdict_ledger", "expr_resolved_types", "operator_plans", "call_resolutions"}
            ),
        ),
        # CONVERSIONS coherence (E2088 duplicate pair) +
        # orphan rule (E2089). Pure structural over program.conversions; needs
        # symbols (pre-built) + dep_programs (to seed cross-module duplicates).
        Pass(
            "conversion_coherence",
            lambda p, ctx: conversion_coherence_diagnostics.run(
                p, ctx.dep_programs, ctx.module_name
            ),
        ),
        # FormatArgument: mark the handle arguments
        # of a format call before the call-site checker resolves INITs, and
        # confine the type to format calls (E8024).
        Pass(
            "format_argument_handles",
            lambda p, ctx: classify_format_arguments(p, index=ctx.node_index),
            requires=T_EXPR,
        ),
        Pass(
            "format_argument_confinement",
            lambda p, ctx: diagnose_format_argument_confinement(p, index=ctx.node_index),
        ),
        # Also STAMPS each fallible conversion (`ConvertExpr.is_fallible`), which
        # `pipe_caller` reads to require the conversion be PIPEd.
        Pass(
            "expr_diagnostics",
            lambda p, ctx: diagnose_expr_types(p),
            requires=T_EXPR,
            produces=frozenset({"fallible_conversions"}),
        ),
        Pass(
            "identity_diagnostics",
            lambda p, ctx: identity_diagnostics.run(p, index=ctx.node_index),
            requires=T_INDEX,
        ),
        # Each object class's own Identity, for its descriptor.
        Pass("class_identities", lambda p, ctx: identity_diagnostics.record_class_identities(p)),
        Pass(
            "is_valid_applicability",
            lambda p, ctx: diagnose_is_valid_applicability(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        # E6113 — IS SUCCESS / IS FAILURE tests a STATUS or a pipe call.
        Pass(
            "status_test_applicability",
            lambda p, ctx: diagnose_status_test_applicability(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX | frozenset({"call_resolutions"}),
        ),
        Pass(
            "call_type_args",
            lambda p, ctx: diagnose_call_type_args(p, ctx.dep_programs, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        # E10096 argument arm. Needs T_EXPR: it compares each argument's
        # RESOLVED type against the callee's declared parameter type.
        Pass(
            "arg_coercion",
            lambda p, ctx: diagnose_arg_coercion(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX | frozenset({"octet_literal_types"}),
        ),
        # ── check · generics-groups ───────────────────────────────────────────────────────────────
        # The generics claims a node without generics makes vacuous.
        Pass(
            "generic_proofs",
            prove_generics_absent,
            requires=T_INDEX | frozenset({"verdict_ledger"}),
        ),
        # E6083 — the other half of the classification/storage split: a group
        # that classifies but has no C++ storage form, named where a VALUE is
        # required. The emitter skips storage for exactly this set
        # (`shell._group_is_slot_legal`), so without this pass the skip would
        # surface as an undeclared C++ name instead of a located diagnostic.
        Pass(
            "group_slot_use",
            lambda p, ctx: diagnose_group_slot_use(p, ctx, index=ctx.node_index),
            requires=T_INDEX | frozenset({"group_closure"}),
        ),
        # Template qualifier preamble (language_version 2.0).
        # Definition-site check (E2110–E2113), purely structural — every
        # templated CLASS must carry a well-formed `TEMPLATE: GIVEN ...:`
        # preamble. The use-site check is `template_qualifier_instantiations`.
        # Neither applies a `language_version` gate.
        Pass(
            "template_qualifier_definitions",
            lambda p, ctx: validate_qualifier_definitions(p, ctx, index=ctx.node_index),
            requires=T_INDEX,
        ),
        # E2146 — a type parameter forwarded into another parametric type must
        # be constrained at least as tightly as the receiving slot. AFTER the
        # shape validation above, because it reads qualifiers and should not run
        # on one the shape pass has already rejected.
        Pass(
            "template_forwarded_constraints",
            check_forwarded_argument_constraints,
            after=frozenset({"template_qualifier_definitions"}),
        ),
        # Use-site check (language_version 2.0) that every
        # `Foo[X]` instantiation satisfies Foo's qualifier (E2114). Runs
        # after expr_typing + array_bool so structural / specific bans
        # surface first; this pass is the general fallback.
        Pass(
            "template_qualifier_instantiations",
            lambda p, ctx: validate_qualifier_instantiations(p, ctx, index=ctx.node_index),
            requires=T_INDEX,
            after=frozenset({"undefined_type", "array_bool"}),
        ),
        # E2155 — I.K.ix (h): a template naming itself through a constructed
        # argument. Declaration-time and structural, so every build checks it.
        Pass(
            "template_expansion",
            lambda p, ctx: diagnose_expansive_templates(p, index=ctx.node_index),
            after=frozenset({"template_qualifier_definitions"}),
        ),
        # E2178 — a generic body's operator or DUPLICATE on T must
        # be licensed by T's qualifier, judged at the definition.
        Pass(
            "template_body_licence",
            diagnose_unlicensed_generics,
            requires=T_INDEX | frozenset({"expr_resolved_types"}),
            after=frozenset({"template_qualifier_definitions"}),
        ),
        # CONJUNCTS_PROVEN, derived from the atoms the qualifier rules above judged.
        Pass(
            "conjunction_proofs",
            prove_conjunctions,
            requires=T_INDEX | frozenset({"verdict_ledger"}),
        ),
        # QUALIFIER_ADMITS_INSTANCE, read from SUBSTITUTE's admission stamp.
        Pass(
            "instance_qualifier_proofs",
            prove_instance_qualifiers,
            requires=T_INDEX | frozenset({"verdict_ledger"}),
        ),
        # ── check · control-flow ──────────────────────────────────────────────────────────────────
        # Statements whose parts carry their typing claims.
        Pass(
            "control_flow_proofs",
            prove_control_flow,
            requires=T_INDEX | frozenset({"verdict_ledger", "expr_resolved_types"}),
        ),
        # Definite-return — a non-void method that can fall off the
        # end without a RETURN/THROW (path-coverage, not "trailing RETURN").
        # Structural; needs only the parsed AST.
        Pass(
            "definite_return",
            lambda p, ctx: diagnose_definite_return(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        # E4001 unreachable code after a direct terminator (RETURN/THROW/
        # UNREACHABLE!/BREAK/CONTINUE). CORE error pass; needs only the AST.
        Pass(
            "unreachable",
            lambda p, ctx: diagnose_unreachable(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        # Concrete-type recovery. A downcast from an
        # interface/superclass handle to a concrete binding is legal only when
        # flow provenance proves the type (E2126 provably-wrong / E2127 not-
        # provable → use WHEN IS). Straight-line, move-only (V1); reads
        # program.symbols.hierarchy. No-op on code without a recovery site.
        Pass(
            "recovery",
            lambda p, ctx: diagnose_recovery(p, ctx, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        # E4032 — the LOOP index is read-only. Always-on:
        # a hard error, never lint.
        Pass(
            "loop_index",
            lambda p, ctx: diagnose_loop_index(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        # E4023/E4035-E4039 — the LABEL rules. Always-on: these are what
        # make a labelled jump structured rather than a goto.
        Pass(
            "labels",
            lambda p, ctx: diagnose_labels(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        # RECOVER catch type must resolve (E2103) + be an Error subclass (E4027)
        # — the catch type is a bare string, so it bypasses the TypeRef undefined-
        # type pass; without this it leaked to clang.
        Pass(
            "recover_catch_type",
            lambda p, ctx: diagnose_recover_catch_type(p, ctx, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        Pass(
            "status_exhaustiveness",
            lambda p, ctx: diagnose_status_exhaustiveness(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        # A STATUS literal outside its three places (E4113, I.M.i (a.i)).
        Pass(
            "status_literal_places",
            lambda p, ctx: diagnose_status_literal_places(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX | frozenset({"expr_resolved_types"}),
        ),
        # A MATCH over an ENUM or a STATUS names every case (E4040).
        Pass(
            "match_exhaustive",
            lambda p, ctx: diagnose_match_exhaustive(p, ctx.node_index),
            requires=T_INDEX | frozenset({"verdict_ledger", "expr_resolved_types"}),
        ),
        Pass(
            "iterators",
            lambda p, ctx: diagnose_iterators(p, ctx.dep_programs),
            requires=frozenset({"verdict_ledger"}),
        ),
        # ── check · references-ownership ──────────────────────────────────────────────────────────
        # The ownership claims a primitive place, or SELF, makes true.
        Pass(
            "ownership_proofs",
            prove_vacuous_ownership,
            requires=T_INDEX | frozenset({"verdict_ledger", "expr_resolved_types"}),
        ),
        # Call, parameter, return and write-target claims that hold by what the node is.
        Pass(
            "handle_mode_proofs",
            prove_stable_handle_modes,
            requires=T_INDEX | frozenset({"verdict_ledger"}),
        ),
        Pass(
            "unmovable_name_proofs",
            prove_unmovable_names,
            requires=T_INDEX | frozenset({"verdict_ledger"}),
        ),
        Pass(
            "operator_fit_proofs",
            prove_operator_fit,
            requires=T_INDEX | frozenset({"verdict_ledger", "expr_resolved_types"}),
        ),
        Pass(
            "field_ownership_proofs",
            prove_field_ownership,
            requires=T_INDEX | frozenset({"verdict_ledger", "expr_resolved_types"}),
        ),
        Pass(
            "call_ownership_proofs",
            prove_call_and_target_ownership,
            requires=T_INDEX
            | frozenset({"verdict_ledger", "expr_resolved_types", "call_resolutions"}),
        ),
        # SHARED CLASS monitor contract + SHARED MUTABLE
        # REFERENCE referent gate (E2115/E2116/E2117).
        Pass("shared_class_diagnostics", lambda p, ctx: diagnose_shared_classes(p)),
        # E3021 — a temporary passed to a param whose borrow is RETAINED (`=@`
        # field-store). An ordinary temporary borrow is safe and stays legal; only
        # the retaining shape can dangle. See the pass docstring.
        Pass(
            "temporary_borrow",
            lambda p, ctx: diagnose_temporary_borrows(p, ctx, index=ctx.node_index),
            requires=T_INDEX,
        ),
        Pass(
            "move_rhs",
            lambda p, ctx: diagnose_move_rhs(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        # Rule 3 (a mutation of a source with live references) reads the MODIFY
        # name set `analyze_module` builds, so it runs after that set exists rather
        # than falling back to the built-in floor list.
        Pass(
            "check_references",
            lambda p, ctx: check_references(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX | frozenset({"modify_method_names"}),
        ),
        Pass(
            "arg_ownership",
            lambda p, ctx: diagnose_arg_ownership(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        Pass(
            "readonly_ref_mutation",
            lambda p, ctx: diagnose_readonly_ref_mutation(p, src=_src(p), index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        Pass(
            "readonly_array_write",
            lambda p, ctx: diagnose_readonly_array_write(p, src=_src(p), index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        Pass(
            "readonly_field_write",
            lambda p, ctx: diagnose_readonly_field_write(p, src=_src(p), index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        Pass(
            "lifetimes",
            lambda p, ctx: analyze_lifetimes(p),
            requires=T_EXPR,
            produces=frozenset({"handle_guarantors"}),
        ),
        Pass(
            "reference_init",
            lambda p, ctx: diagnose_reference_init(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        Pass(
            "rebind_sources",
            lambda p, ctx: diagnose_rebind_sources(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        Pass(
            "reference_op",
            lambda p, ctx: diagnose_reference_op(p, str(ctx.folder), index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        # E1125 (gh #733): a SHARED MUTABLE REFERENCE field is bound only by its own
        # class's INIT (I.I.vi(c)); any other `=@` into one is refused before emit.
        Pass(
            "shared_bind_outside_init",
            lambda p, ctx: _reject_shared_bind_outside_init(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
        ),
        # ARC no-leak theorem (E3033): reject strong-reference cycles over the
        # combined owning ∪ strong edge graph. Owning recursion is exempt.
        # Requires the shared-eligibility side-table (which fields are strong).
        Pass("acyclicity", _acyclicity, requires=frozenset({"shared_eligible_types"})),
        # E3049: a shared object is `[ count : 8 ][ object ]`, allocated and
        # freed at `obj − 8`, so its layout may need at most 8-byte alignment —
        # no int128 / uint128 / decimal128 inline.
        Pass(
            "shared_layout",
            lambda p, ctx: diagnose_shared_layout(p),
            requires=frozenset({"shared_eligible_types"}),
        ),
        # ARC over-retention advisory (W10091, non-blocking): a `=@` reference
        # local never read pins its referent for nothing.
        Pass(
            "over_retention",
            lambda p, ctx: diagnose_over_retention(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        Pass(
            "reference_fields",
            lambda p, ctx: _validate_reference_fields(
                p,
                ref_returning_methods=p.ref_returning_methods,
                ref_returning_by_class=p.ref_returning_by_class,
            ),
            requires=T_REF | frozenset({"verdict_ledger"}),
        ),
        Pass(
            "local_handles",
            lambda p, ctx: _validate_local_handles(
                p,
                ref_returning_methods=p.ref_returning_methods,
                ref_returning_by_class=p.ref_returning_by_class,
                index=ctx.node_index,
            ),
            requires=T_REF | T_INDEX,
        ),
        Pass(
            "moves_cfg",
            lambda p, ctx: analyze_moves_cfg(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
            produces=frozenset({"moves"}),
        ),
        Pass(
            "reject_rebind_non_reference",
            lambda p, ctx: _reject_rebind_on_non_reference(p, index=ctx.node_index),
            requires=T_INDEX,
        ),
        # ── check · returns ───────────────────────────────────────────────────────────────────────
        # Plain signatures, RETURNs that match them, void calls.
        Pass(
            "return_proofs",
            prove_returns,
            requires=T_INDEX
            | frozenset({"verdict_ledger", "expr_resolved_types", "call_resolutions"}),
        ),
        Pass(
            "pipe_returns",
            lambda p, ctx: diagnose_pipe_returns(p, index=ctx.node_index),
            requires=T_INDEX,
        ),
        Pass(
            "pipe_caller",
            lambda p, ctx: diagnose_pipe_caller(p, index=ctx.node_index),
            requires=T_EXPR | T_INDEX | frozenset({"fallible_conversions"}),
        ),
        Pass(
            "return_slot_validity",
            lambda p, ctx: diagnose_return_slot_validity(p, ctx.dep_programs, index=ctx.node_index),
            requires=T_INDEX | frozenset({"verdict_ledger"}),
        ),
        Pass(
            "return_slots",
            lambda p, ctx: diagnose_return_slots(p, index=ctx.node_index),
            requires=T_INDEX,
        ),
        Pass(
            "reference_returns",
            lambda p, ctx: _validate_reference_returns(
                p,
                ref_returning_methods=p.ref_returning_methods,
                ref_returning_by_class=p.ref_returning_by_class,
            ),
            requires=T_REF | frozenset({"verdict_ledger"}),
        ),
        Pass(
            "multi_return_homogeneity",
            lambda p, ctx: _validate_multi_return_homogeneity(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        Pass(
            "multi_assign_operator",
            lambda p, ctx: _validate_multi_assign_operator(
                p,
                _collect_reference_returning_methods_positions(p, ctx.dep_programs),
                src=_src(p),
                index=ctx.node_index,
            ),
            requires=T_INDEX,
        ),
        # ── check · concurrency ───────────────────────────────────────────────────────────────────
        # The CONCURRENT claims outside every CONCURRENT/PARALLEL body.
        Pass(
            "concurrency_proofs",
            prove_concurrency,
            requires=T_INDEX | frozenset({"verdict_ledger"}),
        ),
        # Retired-concurrency migration gate.
        # Fires E4090–E4095 on consumer modules touching the pre-rebuild
        # Thread / Switchboard / send_message / DeliveryMode / currentThread
        # surface. Skipped for module_name == "ENVZN" (the kernel itself
        # still uses those names).
        Pass(
            "concurrency_migration",
            lambda p, ctx: _validate_no_retired_concurrency(
                p, ctx.module_name, src=_src(p), index=ctx.node_index
            ),
            requires=T_INDEX,
        ),
        # Structured-concurrency scope contract. R1 is E4106 (DETACHED review
        # warning); R2–R5 are E4100–E4108 (capture / SELF / VOLATILE / hot-loop).
        Pass(
            "concurrent_scopes",
            lambda p, ctx: diagnose_concurrent_scopes(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX
            | frozenset({"verdict_ledger", "expr_resolved_types", "call_resolutions"}),
        ),
        # `currentTask` only as the receiver of its three calls (E4114, I.L.ii (c)).
        Pass(
            "current_task_uses",
            lambda p, ctx: diagnose_current_task_uses(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        # Mutex[T].data access gate. Fires E4110 on any
        # `mutex.data` read or write outside an enclosing SYNCHRONIZED
        # block (where mutex is a Mutex[T] local or self-field).
        # Independent of concurrent_scopes — runs as its own pass so the
        # state (in_synchronized, local_types) stays local.
        Pass(
            "mutex_data_access",
            lambda p, ctx: diagnose_mutex_data_access(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        # A SYNCHRONIZED subject is a Lock or a Mutex[T] (E4111), read off its
        # resolved type.
        Pass(
            "synchronized_subjects",
            lambda p, ctx: diagnose_synchronized_subjects(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX | frozenset({"verdict_ledger", "expr_resolved_types"}),
        ),
        # A FOREIGN_TYPE-handle field access must sit inside an
        # `UNSAFE { … }` block (E3036). Same lexical-context walk as
        # mutex_data_access; gates raw C-struct-pointer reads.
        Pass(
            "unsafe_access",
            lambda p, ctx: diagnose_unsafe_access(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        # ── check · foreign ───────────────────────────────────────────────────────────────────────
        # FOREIGN calls bound to their BIND, and the boundary claims ordinary code makes
        # vacuous.
        Pass(
            "foreign_proofs",
            prove_foreign,
            requires=T_INDEX | frozenset({"verdict_ledger", "expr_resolved_types"}),
        ),
        Pass(
            "cxx_wrapper",
            lambda p, ctx: cxx_wrapper_diagnostics.run(
                p, source_file=_src(p), index=ctx.node_index
            ),
            requires=T_EXPR | T_INDEX,
        ),
        Pass(
            "cxx_reserved_use",
            lambda p, ctx: _validate_cxx_reserved_use(
                p, ctx.module_name, src=_src(p), index=ctx.node_index
            ),
            requires=T_INDEX,
        ),
        # No `cxxexception_inheritance` pass:
        # `_cxxexception` no longer exists as a reserved type, so the
        # "only Error in ENVZN may extend it" rule is moot. Any future
        # `EXTENDS _cxxexception` source gets caught by the standard
        # unknown-base diagnostic.
        Pass(
            "no_foreign_type",
            lambda p, ctx: _validate_no_foreign_type(p, ctx.module_name, src=_src(p)),
        ),
        # Inline FOREIGN { } is removed everywhere (kernel included) — native
        # code goes through FOREIGN BIND. Universal (no module/allows_foreign arg).
        Pass(
            "foreign_block_removed",
            lambda p, ctx: diagnose_foreign_blocks(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        # I.N(h.ix): a C result is bound to a local before it is returned (E3052).
        Pass(
            "foreign_result_returned",
            lambda p, ctx: diagnose_foreign_results_returned(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        # ── check · performance ───────────────────────────────────────────────────────────────────
        # HOTLOOP (I.H): prove each hot loop's array accesses hoistable and mark
        # the AST (IndexExpr.unchecked + ForStmt.hoist_plan) for build_ir; what it
        # cannot prove keeps its checks, silently: HOTLOOP is a suggestion, not an
        # error. Structural — no expr_types dependency.
        Pass(
            "hotloop",
            lambda p, ctx: diagnose_hotloops(p, src=_src(p), index=ctx.node_index),
            requires=T_INDEX,
        ),
        # ── check · style ─────────────────────────────────────────────────────────────────────────
        # SNAPSHOT / STACKTRACE inside a method body.
        Pass("style_proofs", prove_style, requires=T_INDEX | frozenset({"verdict_ledger"})),
        # Run 2 gates nothing: run 1 is resolution-only,
        # so gating these dropped every style finding on authored code. They check
        # every instance in full; CES reports once per place.
        Pass(
            "usage_scan_diagnostics",
            lambda p, ctx: diagnose_usage_scans(p, index=ctx.node_index),
            requires=T_INDEX,
        ),
        Pass(
            "style_diagnostics",
            lambda p, ctx: diagnose_style(p, index=ctx.node_index),
            requires=T_INDEX,
        ),
        # ══ OPTIMIZE — code-generation decisions, made once every check has run. ══════════════════
        # Automatic check elision (I.F.ii(a.iii), I.H) — the same class of proof as
        # HOTLOOP above, but applied everywhere and NEVER rejecting: it stamps what it
        # can prove and leaves every other check standing. Runs AFTER hotloop
        # (declared, `after=`) so an explicit HOTLOOP is proven first and this pass can
        # skip those loops rather than double-proving them — all but an unproven
        # HOTLOOP, which this pass treats as unannotated. Needs T_EXPR — unlike
        # hotloop, overflow reasoning is typed (the result width decides the bound).
        # LIVE and ON by default; `EV_LOOP_ELISION=0` forces every check back on
        # (see the analyze/loop_elision.py header for its rules).
        Pass(
            "loop_elision",
            lambda p, ctx: elide_loops(p, src=_src(p), index=ctx.node_index),
            requires=T_EXPR | T_INDEX,
            after=frozenset({"hotloop"}),
        ),
        # ══ INSTRUMENT — measurement only: changes nothing, reports nothing. ══════════════════════
        # Universal call-site conformance: checks (a) name-existence and (b) arity, on
        # every build. A checker built on a signature FABRICATED from a call's own
        # arguments agrees with everything, so it rejects only what the census proves
        # resolvable. UNGATED — the measurement that earned this is recorded in the
        # pass header: zero fires over the kernel, twelve modules and every built
        # smoke, with the only hits in a parked file the build never touches.
        # `EV_CALLSITE_CENSUS` still prints the tallies; it no longer decides
        # whether the pass runs.
        Pass(
            "callsite_conformance",
            lambda p, ctx: census_call_sites(p, ctx),
            requires=T_EXPR | T_CALLEE,
        ),
        # EV_INDEX_VERIFY=1: rebuild the index and refuse a difference — the proof
        # that nothing after the `node_index` prepare reshaped the tree.
        # An expression typed with a name that resolves to
        # nothing is a defect on a LEGAL program — raised here, once every check has
        # had its chance to report the error an illegal program owes.
        Pass(
            "expression_type_refusals",
            lambda p, ctx: check_expression_type_refusals(
                p, ces._ces.error_count if ces._ces is not None else 0
            ),
            requires=frozenset({"expr_resolved_types"}),
        ),
        Pass(
            "node_index_verify",
            _verify_node_index,
            requires=frozenset({"node_index"}),
            gate=lambda ctx: bool(os.environ.get("EV_INDEX_VERIFY")),
        ),
        # EV_ACCEPTANCE_CENSUS=1: count what the verdict ledger still holds
        # outstanding, after every check has had its chance to discharge. Prints
        # only when asked; fails nothing (run_acceptance_census.sh adds it up over
        # the corpus).
        # IF_CHAIN_PROVEN, derived from its clauses: last of the proofs, so a clause
        # condition settled anywhere — a boolean (control_flow_proofs) or a pipe
        # producer (pipe_caller) — is counted.
        Pass("if_chain_proofs", prove_if_chains, requires=T_INDEX | frozenset({"verdict_ledger"})),
        # FIELDS_INITIALIZED, derived per INIT from its class's two field claims and
        # the move analysis (E3026), which has run by now.
        Pass(
            "fields_initialized_proofs",
            prove_fields_initialized,
            requires=T_INDEX | frozenset({"verdict_ledger", "moves"}),
        ),
        Pass(
            "interface_signature_proofs",
            prove_interface_signatures,
            requires=T_INDEX | frozenset({"verdict_ledger"}),
        ),
        Pass(
            "super_call_proofs", prove_super_calls, requires=T_INDEX | frozenset({"verdict_ledger"})
        ),
        # A generic body's operators and copies, from its qualifier.
        Pass(
            "generic_licence_proofs",
            prove_licensed_generics,
            requires=T_INDEX | frozenset({"verdict_ledger"}),
        ),
        # A field path's receiver, from the IS VALID test that still covers it.
        Pass(
            "path_validity_proofs",
            prove_path_validity,
            requires=T_INDEX | frozenset({"verdict_ledger"}),
        ),
        Pass("acceptance_census", record_acceptance_census, requires=frozenset({"verdict_ledger"})),
        # ══ HAND-OFF — packages what the analyzer decided for build_ir; reads everything above. ════
        # Terminal write of AnalysisFacts: attaches `program.facts`
        # (analyze/facts.py) from the attributes set by the passes above +
        # AST-rebuilt emitter maps.
        Pass(
            "attach_analysis_facts",
            lambda p, ctx: analysis_facts.attach(p, ctx.dep_programs, ctx.node_index),
            requires=frozenset(
                {
                    "node_index",
                    "blittable_types",
                    "ref_returning_methods",
                    "ref_returning_by_class",
                    "handle_guarantors",
                    "shared_eligible_types",
                    "moves",
                }
            ),
        ),
    ]

    passes = _with_stage_and_family(passes)
    _require_group_order(passes)

    # ── Lint-only advisory detectors ──────────────────────────────────────────
    # Run ONLY under `envzn lint`; a normal build never reaches here, so it
    # stays errors-only. Each one runs at the end of its own group (stage, then
    # family), like any other check.
    if lint:
        from compiler.analyze.empty_block_diagnostics import diagnose_empty_blocks
        from compiler.analyze.const_condition_diagnostics import diagnose_const_condition
        from compiler.analyze.match_chain_diagnostics import diagnose_match_chain
        from compiler.analyze.param_mutation_diagnostics import diagnose_param_mutation
        from compiler.analyze.unused_dependency_diagnostics import diagnose_unused_dependency

        lint_passes = []
        lint_passes.append(
            Pass(
                "empty_block",
                lambda p, ctx: diagnose_empty_blocks(p, src=_src(p), index=ctx.node_index),
                requires=T_INDEX,
            )
        )
        lint_passes.append(
            Pass(
                "const_condition",
                lambda p, ctx: diagnose_const_condition(p, src=_src(p), index=ctx.node_index),
                requires=T_INDEX,
            )
        )
        lint_passes.append(
            Pass(
                "match_chain",
                lambda p, ctx: diagnose_match_chain(p, src=_src(p), index=ctx.node_index),
                requires=T_INDEX,
            )
        )
        lint_passes.append(
            Pass(
                "param_mutation",
                lambda p, ctx: diagnose_param_mutation(p, src=_src(p), index=ctx.node_index),
                requires=T_INDEX,
            )
        )
        lint_passes.append(
            Pass(
                "unused_dependency",
                lambda p, ctx: diagnose_unused_dependency(
                    p, ctx.module_name, ctx.dep_programs, src=_src(p)
                ),
            )
        )
        passes = sorted(passes + _with_stage_and_family(lint_passes), key=_group_of)
    return passes


# Every pass's stage and construct family (pass_registry.PASS_STAGES /
# PASS_FAMILIES), in pipeline order. The pipeline runs in GROUP order — stage
# first, then family among the checks — and `_require_group_order` refuses a
# list written in any other. A pass's place WITHIN its group is the list's order above.
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
_PASS_STAGE_AND_FAMILY: dict[str, tuple[str, str]] = {
    "reclassify_fixed_array":            ("prepare",    "arrays-collections"),
    # DEAD-CANDIDATE 2026-12-12 — the pass left the pipeline (analyze/driver.py runs it once).
    # "foreign_marshal":                   ("prepare",    "foreign"),
    "group_closure":                     ("prepare",    "generics-groups"),
    "blittability":                      ("prepare",    "arrays-collections"),
    "param_ownership":                   ("prepare",    "references-ownership"),
    "expr_typing":                       ("prepare",    "types-expressions"),
    "callee_index":                      ("prepare",    "types-expressions"),
    "octet_literal_adoption":            ("prepare",    "types-expressions"),
    "collect_ref_returning_methods":     ("prepare",    "references-ownership"),
    "collect_ref_returning_by_class":    ("prepare",    "references-ownership"),
    "shared_eligibility":                ("prepare",    "references-ownership"),
    "node_index":                        ("prepare",    "module"),
    "verdict_ledger":                    ("prepare",    "module"),
    "type_universe":                     ("prepare",    "module"),
    "call_resolutions":                  ("prepare",    "types-expressions"),
    "operator_plans":                    ("prepare",    "types-expressions"),
    "expression_type_proofs":            ("check",      "types-expressions"),
    "conversion_proofs":                 ("check",      "types-expressions"),
    "operator_proofs":                   ("check",      "types-expressions"),
    "object_shape_proofs":               ("check",      "object-oriented"),
    "access_proofs":                     ("check",      "object-oriented"),
    "ownership_proofs":                  ("check",      "references-ownership"),
    "call_ownership_proofs":             ("check",      "references-ownership"),
    "field_ownership_proofs":            ("check",      "references-ownership"),
    "operator_fit_proofs":               ("check",      "references-ownership"),
    "handle_mode_proofs":                ("check",      "references-ownership"),
    "unmovable_name_proofs":             ("check",      "references-ownership"),
    "control_flow_proofs":               ("check",      "control-flow"),
    "if_chain_proofs":                   ("instrument", "control-flow"),   # a derivation: last
    "fields_initialized_proofs":         ("instrument", "references-ownership"),
    "interface_signature_proofs":        ("instrument", "object-oriented"),
    "super_call_proofs":                 ("instrument", "object-oriented"),
    "generic_licence_proofs":            ("instrument", "types-expressions"),
    "path_validity_proofs":              ("instrument", "object-oriented"),
    "array_proofs":                      ("check",      "arrays-collections"),
    "foreign_proofs":                    ("check",      "foreign"),
    "return_proofs":                     ("check",      "returns"),
    "primitive_proofs":                  ("check",      "primitives"),
    "literal_fit":                       ("check",      "primitives"),
    "module_proofs":                     ("check",      "module"),
    "generic_proofs":                    ("check",      "generics-groups"),
    "conjunction_proofs":                ("check",      "generics-groups"),
    "instance_qualifier_proofs":         ("check",      "generics-groups"),
    "concurrency_proofs":                ("check",      "concurrency"),
    "style_proofs":                      ("check",      "style"),
    "serde_proofs":                      ("check",      "serde"),
    "resolve_names":                     ("prepare",    "module"),
    "resolve_expression_types":          ("prepare",    "types-expressions"),
    # Name resolution: every type name in a declaration position must resolve.
    # A module-level question (which modules and namespaces are in scope), and
    # the AUTHORITATIVE E2103 that `analyze_module` defers to.
    "undefined_type":                    ("check",      "module"),
    "union_kernel_only":                 ("check",      "module"),
    "element_facts_kernel_only":         ("check",      "module"),
    "union_arms":                        ("check",      "module"),
    "union_arm_writes":                  ("check",      "module"),
    "union_arm_reads":                   ("check",      "module"),
    "analyze_module":                    ("check",      "module"),
    "entry_checks":                      ("check",      "module"),
    "unused_dependency":                 ("check",      "module"),  # `envzn lint` only
    "singleton":                         ("check",      "object-oriented"),
    "value_class":                       ("check",      "object-oriented"),
    "namespace":                         ("check",      "object-oriented"),
    "hidden_class_definitions":          ("check",      "object-oriented"),
    "hidden_class_usage":                ("check",      "object-oriented"),
    "recursive_value_type":              ("check",      "object-oriented"),
    "value_class_copyability":           ("check",      "object-oriented"),
    "oop_diagnostics":                   ("check",      "object-oriented"),
    "method_sig_diagnostics":            ("check",      "object-oriented"),
    "internal_access_receiver":          ("check",      "object-oriented"),
    "method_existence":                  ("check",      "object-oriented"),
    "field_existence":                   ("check",      "object-oriented"),
    "cloneable_inheritance":             ("check",      "object-oriented"),
    "init_field_assignment":             ("check",      "object-oriented"),
    "field_validity":                    ("check",      "object-oriented"),
    "self_method_calls":                 ("check",      "object-oriented"),
    "internal_access_xmodule":           ("check",      "object-oriented"),
    "opaque_method_calls":               ("check",      "object-oriented"),
    "cleanup_self_reference":            ("check",      "object-oriented"),
    "clone_validation":                  ("check",      "object-oriented"),
    "modify_contract":                   ("check",      "object-oriented"),
    "shift_diagnostics":                 ("check",      "primitives"),
    "octet_diagnostics":                 ("check",      "primitives"),
    "foreign_scalar_diagnostics":        ("check",      "primitives"),
    "ndarray":                           ("check",      "arrays-collections"),
    "fixed_array_diagnostics":           ("check",      "arrays-collections"),
    "ndarray_call_arg":                  ("check",      "arrays-collections"),
    "dict_keys":                         ("check",      "arrays-collections"),
    "array_bool":                        ("check",      "arrays-collections"),
    "array_allocations":                 ("check",      "arrays-collections"),
    "conversion_coherence":              ("check",      "types-expressions"),
    "format_argument_handles":           ("check",      "types-expressions"),
    "format_argument_confinement":       ("check",      "types-expressions"),
    "expr_diagnostics":                  ("check",      "types-expressions"),
    "identity_diagnostics":              ("check",      "types-expressions"),
    "class_identities":                  ("check",      "types-expressions"),
    "is_valid_applicability":            ("check",      "types-expressions"),
    "status_test_applicability":          ("check",      "types-expressions"),
    "call_type_args":                    ("check",      "types-expressions"),
    "arg_coercion":                      ("check",      "types-expressions"),
    "group_slot_use":                    ("check",      "generics-groups"),
    "template_qualifier_definitions":    ("check",      "generics-groups"),
    "template_body_licence":             ("check",      "generics-groups"),
    "immutable_classes":                 ("check",      "object-oriented"),
    "element_receivers":                 ("check",      "object-oriented"),
    "entry_options_given":               ("check",      "object-oriented"),
    "template_forwarded_constraints":    ("check",      "generics-groups"),
    "template_qualifier_instantiations": ("check",      "generics-groups"),
    "template_expansion":                ("check",      "generics-groups"),
    "internal_type_visibility":          ("check",      "module"),
    "definite_return":                   ("check",      "control-flow"),
    "unreachable":                       ("check",      "control-flow"),
    "recovery":                          ("check",      "control-flow"),
    "loop_index":                        ("check",      "control-flow"),
    "labels":                            ("check",      "control-flow"),
    "recover_catch_type":                ("check",      "control-flow"),
    "status_exhaustiveness":             ("check",      "control-flow"),
    "status_literal_places":             ("check",      "control-flow"),
    "match_exhaustive":                  ("check",      "control-flow"),
    "iterators":                         ("check",      "control-flow"),
    "const_condition":                   ("check",      "control-flow"),  # `envzn lint` only
    "match_chain":                       ("check",      "control-flow"),  # `envzn lint` only
    "shared_class_diagnostics":          ("check",      "references-ownership"),
    "temporary_borrow":                  ("check",      "references-ownership"),
    "move_rhs":                          ("check",      "references-ownership"),
    "check_references":                  ("check",      "references-ownership"),
    "arg_ownership":                     ("check",      "references-ownership"),
    "readonly_ref_mutation":             ("check",      "references-ownership"),
    "readonly_array_write":              ("check",      "references-ownership"),
    "readonly_field_write":              ("check",      "references-ownership"),
    "lifetimes":                         ("check",      "references-ownership"),
    "reference_init":                    ("check",      "references-ownership"),
    "rebind_sources":                    ("check",      "references-ownership"),
    "reference_op":                      ("check",      "references-ownership"),
    "shared_bind_outside_init":          ("check",      "references-ownership"),
    "acyclicity":                        ("check",      "references-ownership"),
    "shared_layout":                     ("check",      "references-ownership"),
    "over_retention":                    ("check",      "references-ownership"),
    "reference_fields":                  ("check",      "references-ownership"),
    "local_handles":                     ("check",      "references-ownership"),
    "moves_cfg":                         ("check",      "references-ownership"),
    "reject_rebind_non_reference":       ("check",      "references-ownership"),
    "param_mutation":                    ("check",      "references-ownership"),  # `envzn lint` only
    "pipe_returns":                      ("check",      "returns"),
    "pipe_caller":                       ("check",      "returns"),
    "return_slot_validity":              ("check",      "returns"),
    "return_slots":                      ("check",      "returns"),
    "reference_returns":                 ("check",      "returns"),
    "multi_return_homogeneity":          ("check",      "returns"),
    "multi_assign_operator":             ("check",      "returns"),
    "concurrency_migration":             ("check",      "concurrency"),
    "concurrent_scopes":                 ("check",      "concurrency"),
    "current_task_uses":                 ("check",      "concurrency"),
    "mutex_data_access":                 ("check",      "concurrency"),
    "synchronized_subjects":             ("check",      "concurrency"),
    "unsafe_access":                     ("check",      "concurrency"),
    "cxx_wrapper":                       ("check",      "foreign"),
    "cxx_reserved_use":                  ("check",      "foreign"),
    "no_foreign_type":                   ("check",      "foreign"),
    "foreign_block_removed":             ("check",      "foreign"),
    "foreign_result_returned":           ("check",      "foreign"),
    "hotloop":                           ("check",      "performance"),
    "usage_scan_diagnostics":            ("check",      "style"),
    "style_diagnostics":                 ("check",      "style"),
    "empty_block":                       ("check",      "style"),  # `envzn lint` only
    "loop_elision":                      ("optimize",   "performance"),
    "callsite_conformance":              ("instrument", "types-expressions"),
    "expression_type_refusals":          ("instrument", "types-expressions"),
    "node_index_verify":                 ("instrument", "module"),
    "acceptance_census":                 ("instrument", "module"),
    "attach_analysis_facts":             ("hand-off",   "module"),
}
# fmt: on


def _group_of(analysis_pass: "Pass") -> "tuple[int, int]":
    """Does:    ranks a pass's group: its stage's rank, then, for a check, its family's rank.
             Prepare, optimize, instrument and hand-off passes are not grouped by family: they
             run in the order the facts they build depend on each other.
    When:    _require_group_order; build_pipeline, sorting the lint passes in; tests.
    Expects: analysis_pass: a tagged Pass.
    Returns: (stage rank, family rank), the family rank 0 for a non-check.
    Mutates: nothing.
    Fails:   never.
    Errors:  ValueError from list.index for a stage or family the registry lacks.
    """
    from compiler.analyze.pass_registry import PASS_STAGES, PASS_FAMILIES

    stage_rank = PASS_STAGES.index(analysis_pass.stage)
    if analysis_pass.stage != "check":
        return stage_rank, 0
    return stage_rank, PASS_FAMILIES.index(analysis_pass.family)


def _require_group_order(passes: "list[Pass]") -> None:
    """Does:    refuses a pass list that is not in group order. The list in `build_pipeline` IS
             the order the pipeline runs in, so a pass added in the wrong group fails the build
             here rather than quietly running out of place.
    When:    build_pipeline; tests/test_pass_tags.py.
    Expects: passes: the tagged passes, in order.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  CompilerInvariantError naming the first pair out of order.
    """
    for earlier, later in zip(passes, passes[1:]):
        if _group_of(later) < _group_of(earlier):
            raise CompilerInvariantError(
                f"analyzer pass `{later.name}` ({later.stage}/{later.family}) is listed "
                f"after `{earlier.name}` ({earlier.stage}/{earlier.family}); "
                f"build_pipeline lists passes stage first, then family among the "
                f"checks (pass_registry.PASS_STAGES / PASS_FAMILIES)"
            )


def _with_stage_and_family(passes: "list[Pass]") -> "list[Pass]":
    """Does:    sets each pass's `stage` and `family` from _PASS_STAGE_AND_FAMILY.
    When:    build_pipeline, for the main list and the lint passes.
    Expects: passes: the Pass list.
    Returns: the same list.
    Mutates: each pass's stage and family.
    Fails:   never quietly.
    Errors:  CompilerInvariantError for a pass with no entry, or with a value outside
             PASS_STAGES / PASS_FAMILIES: a compiler bug, so it fails the build rather than
             leaving the index incomplete.
    """
    from compiler.analyze.pass_registry import PASS_STAGES, PASS_FAMILIES

    for analysis_pass in passes:
        stage, family = _PASS_STAGE_AND_FAMILY.get(analysis_pass.name, ("", ""))
        # Untagged, or tagged with a value the registry does not define.
        if stage not in PASS_STAGES or family not in PASS_FAMILIES:
            raise CompilerInvariantError(
                f"analyzer pass `{analysis_pass.name}` has no valid stage/family tag: add it "
                f"to _PASS_STAGE_AND_FAMILY in analyze/pipeline_definition.py"
            )
        analysis_pass.stage = stage
        analysis_pass.family = family
    return passes
