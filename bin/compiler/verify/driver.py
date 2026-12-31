# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/driver.py — the verify-phase entry point.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# The whole-program memory-safety walk, run POST-build_ir / PRE-emit (the last
# memory-safety diagnostic after the IR is built, before emit). Wired from
# driver/lowering_sequence.py right after lower_program, before any emitter — the same
# post-build_ir seam the sanctioned E9039 catch-all already reports from, so a
# reported diagnostic propagates and stops the build before any C++ is written
# (emit is gated behind a clean verify).
#
# Layering: the structural fast-path stays in analyze/ (pre-build_ir) and guards
# build_ir's precondition; this phase hosts ONLY the deep escalation walk over the
# escape-site residue. The flow passes walk evir.root; dependency bodies are
# reached through the whole-program call graph, the reference walk and the loan
# walk's `evir.deps`.
# ─────────────────────────────────────────────────────────────────────────────
"""verify phase driver — the memory-safety walk over a constructed EvIR."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .whole_program import build as build_whole_program
from .ownership_flow import analyze_module_moves
from .escape_flow import analyze_module_escapes
from .loan_flow import diagnose_module_full
from .recovery_flow import diagnose_module_recovery

if TYPE_CHECKING:
    from ..evir.module import EvIR


def _fire_escape(code: int, span, detail: str | None = None) -> None:
    """Does:    reports a hard memory-safety error through CES when a session is live, and
             raises regardless.
    When:    run_verify, for E3040, E3046 and E3048 and for reference_flow's E3045/E3046;
             refwalk_shadow.fire_refusals, handed it as the reporter for the reference
             walk's refusals.
    Expects: code: the error number without its E. span: the IR Span of the construct, with
             `file`, `line` and `col`. detail: the per-site context line, or None.
    Returns: nothing; it never returns.
    Mutates: nothing of its own; CES counts and prints the error.
    Fails:   never.
    Errors:  E<code>, fatal, so the build fails: report_fatal raises RecoverableError, which
             the E9039 catch-all (driver/stage_guard) re-raises untouched (never masked), so
             the located diagnostic reaches the user instead of a raw traceback or a generic
             E9039. ValueError naming the code when no CES session is active, so the pass-unit
             harness (ces._ces is None) captures it.

    Mirrors the dual-mode `_fire` helper in the analyze/*_diagnostics.py family (e.g.
    reference_field's E3034). `at=span` carries the END of the range, so
    the source frame underlines the whole construct.
    """
    from compiler.common import ces

    if ces._ces:
        # `at=span` carries the END of the range, so the
        # source frame underlines the whole construct instead of one column.
        ces._ces.report_fatal(code, span.file, span.line, span.col, detail=detail, at=span)
    raise ValueError(f"{span.file}:{span.line}: escaping-local reference (E{code})")


class ShapeMismatchError(Exception):
    """A shape-match invariant violation — an unbridgeable arg→param edge.
    Raised (not ces-fired) so the SINGLE catch-all in driver/stage_guard
    (E9039 `emit:unlowerable-construct`) locates + reports it: an unbridgeable shape
    IS an unlowerable construct, so it reuses that already-covered code rather than
    a dedicated one (which would grow the battery-coverage allowlist ratchet for a
    code UNREACHABLE from source). `node` gives the location; `detail` the shapes."""

    def __init__(self, node, detail: str):
        """Does:    records the IR node and the shape detail of an unbridgeable
                 argument-to-parameter edge.
        When:    _fire_shape, the only place it is raised.
        Expects: node: the IR call site, which gives the location. detail: the message naming
                 the producer and consumer shapes.
        Returns: nothing.
        Mutates: self: the exception message, `node` and `detail`.
        Fails:   never.
        Errors:  never.
        """
        super().__init__(detail)
        self.node = node
        self.detail = detail


def _fire_shape(node, detail: str) -> None:
    """Does:    raises the shape-match violation as a ShapeMismatchError.
    When:    run_verify, for each edge shape_flow.check_module_shapes finds unbridgeable in
             the root module.
    Expects: node: the IR call site. detail: the message naming the shapes.
    Returns: nothing; it never returns.
    Mutates: nothing.
    Fails:   never.
    Errors:  ShapeMismatchError, always. run_verify runs inside lowering_guard
             (driver/lowering_sequence.lower_and_verify), whose E9039 catch-all
             (driver/stage_guard) turns it into a located compiler-internal diagnostic before
             any C++ is written, so an unbridgeable edge never reaches clang.
    """
    raise ShapeMismatchError(node, detail)


from compiler.verify.recovery_flow import narrowing_key


def run_verify(evir: "EvIR") -> "EvIR":
    """Does:    runs the memory-safety walk over a constructed EvIR, reports every violation
             it proves or cannot decide, and stamps the recoveries left to run-time checks.
    When:    driver/lowering_sequence.lower_and_verify, right after lower_program and before
             the `.evir` sidecar and any emitter; tests (test_escape_flow, test_reference_flow,
             test_shared_ref_flow, test_verify_instruments, test_whole_program_wiring).
    Expects: evir: the EvIR from lower_program, still carrying its IrDrop markers.
    Returns: the EvIR; a copy whose root has the unproven recoveries stamped `checked` when
             there are any, else the same object.
    Mutates: appends rows to the `$EV_DROP_AUDIT` file when set (drop_audit.audit_module).
             Prints census lines under EV_SHAPE_VERIFY, EV_ESCAPE_DUMP, EV_REFFLOW,
             EV_RETAIN_DUMP and the REPORT_ONLY hatches.
    Fails:   under EV_REFWALK_REPORT_ONLY, EV_RESIDENCE_REPORT_ONLY or EV_LOANFLOW_REPORT_ONLY
             the matching refusals print as `*_WOULD_FIRE` lines instead of firing, and the
             build has proven nothing. With no CES session E6048, E6087 and E2126 are not
             reported at all.
    Errors:  E3040, E3045, E3046 and E3048, fatal, so the build fails (through _fire_escape).
             E6048 and E6087 through report_error, which stops the build (stop_compilation is
             on by default). E2126, fatal, so the build fails. ShapeMismatchError, reported as
             E9039 by the stage guard. ValueError from _fire_escape when no CES session is
             active. A refwalk WalkLost is caught and reported as E3046.

    Layer 2 runs here:
      • the move/consume lattice — INERT in V2 (clang's RAII handles drops); computing it on
        every real build also proves ownership_flow survives the whole corpus (kernel + every
        module), which the pass-unit tests cannot;
      • the borrow/loan shared-XOR-mutable check — fires E6048 additively on the self-field /
        indexed mutation-while-borrowed shapes reference_checker's Rule 3 misses (no
        double-fire — disjoint LHS shapes).

    Layer 3 (the strong-DAG leak proof) is not built yet. The flow passes walk `evir.root`;
    dependency bodies are reached through the whole-program call graph, the reference walk and
    the loan walk's `evir.deps`.
    """
    from compiler.common import ces
    from .ir_cfg import build_module_ir_cfgs

    # Build the per-method CFG cache ONCE and thread it into every flow pass, rather
    # than each pass rebuilding `{(class,method): IrCfg}` itself (moves / escapes /
    # loans / recovery = 3-4× the same construction per module); one shared cache is
    # the SOLE substrate for all present + future flow diagnostics. Pure structure
    # (no diagnostics, no mutation — the passes only READ it).
    cfgs = build_module_ir_cfgs(evir.root)

    # THE WHOLE-PROGRAM VIEW. Root bodies plus whatever dependency bodies the walk
    # actually follows, and the escape summaries recomputed FROM those bodies. This
    # is the line that makes `facts.contracts` a cache rather than an authority: the
    # summaries are derived here, from code, and the cached contract is a fast path
    # checked against them rather than a substitute for them.
    #
    # Lazy: `DepCfgs` builds a dependency CFG only when an edge reaches it.
    _graph, _summaries = build_whole_program(evir, cfgs)

    # Drop-placement audit — env-gated (`EV_DROP_AUDIT`), records only, never
    # raises. The C++ emitter renders each IrDrop as a comment and leans on clang's
    # RAII, so a drop defect leaves the build green; this ledger is the one place
    # that sees one.
    from .drop_audit import audit_module

    audit_module(evir.root)

    # The reference walk — ALWAYS ON ("if it cannot be proven to be safe, reject and
    # fail the build"). Runs HERE because this is the point
    # the whole-program view exists: `cfgs` for the root and `_graph` over whatever
    # dependency bodies the overlay has made visible. It is DECIDED here and FIRED
    # below, after the holder walk (`reference_flow`): both walks can refuse the same
    # reference, and the holder walk's report — the older, narrower one — is the one
    # a developer should meet. A walk that falls over is captured, not swallowed: it
    # fires as E3046 at the same point ("lost mid-walk").
    from .refwalk import WalkLost as _WalkLost
    from .refwalk_shadow import fire_refusals as _fire_refwalk, run_walk as _refwalk

    _refwalk_lost = None
    try:
        _refwalk_rep = _refwalk(evir, cfgs, _graph)
    except _WalkLost as _lost:
        _refwalk_rep, _refwalk_lost = None, _lost

    _moves = analyze_module_moves(evir.root, cfgs)  # noqa: F841 — inert (V3/whole-prog consumer)

    # Escape / outlives classification (field-store `.field =@ src`), OFA Layer 2.
    # REJECT: a field-store whose source is a METHOD_LOCAL — a reference
    # to a local that is NOT moved into self — is a definite intra-method dangle
    # (the local is freed at method exit, the field outlives it). Fire E3040. This
    # is the flow fact the structural prover cannot decide (it permissively accepts
    # the bare-local field-store via the splice relaxation, assuming a move into
    # self this walk proves absent). Additive: fires only on the residue structural
    # downgrades to W10086/runtime, never revokes a structural accept. The census found
    # 0 METHOD_LOCAL across the whole corpus, so this fires 0 times on clean code
    # (golden stays byte-identical). PARAM (inter-procedural) / UNKNOWN (unresolved)
    # are undecidable first-party → NOT rejected (left to the structural verdict).
    from .escape_flow import METHOD_LOCAL, UNKNOWN

    # `evir` passed so the classifier can ask whether a CALLEE returns a
    # reference — answered from this module's own contracts for a first-party
    # call and from the dependency's `.evir` contract for a cross-module one.
    _escapes = analyze_module_escapes(evir.root, cfgs, evir=evir)

    # Env-gated observation dump (measurement-only; mirrors the EV_*_ASSERT
    # instruments). EV_ESCAPE_DUMP shows would-dangle / unresolved sites; _ALL
    # widens to every class. Never alters emit.
    import os

    _dump = os.environ.get("EV_ESCAPE_DUMP")

    # SHAPE-MATCH invariant — RECORD-ONLY first (EV_SHAPE_VERIFY), the
    # same de-risking discipline as the EV_*_ASSERT instruments: observe the
    # producer→consumer distribution over the whole corpus + list any unbridgeable
    # edge, WITHOUT firing, to validate the bridge relation before enforcement.
    if os.environ.get("EV_SHAPE_VERIFY"):
        from .shape_flow import iter_shape_edges, check_module_shapes
        from collections import Counter

        _pairs: Counter = Counter()
        # EV_SHAPE_DEPS re-runs the census WITH dependency modules indexed, which
        # is the measurement that must precede the fix: `driver.py` justifies
        # enforcing E9039 on a corpus validated over ROOT-ONLY edges, so the ~499
        # edges deps would newly check were never in the validated set.
        _deps = tuple(getattr(evir, "deps", ()) or ()) if os.environ.get("EV_SHAPE_DEPS") else ()
        for _site, _arg, _i, _prod, _cons, _br in iter_shape_edges(evir.root, evir.types, _deps):
            _pairs[(_prod.name, _cons.name, _br)] += 1
        for (_p, _c, _b), _n in sorted(_pairs.items()):
            print(f"SHAPE_EDGE {_p}->{_c} bridged={_b} n={_n}", flush=True)
        for _site, _arg, _i, _prod, _cons in check_module_shapes(evir.root, evir.types, _deps):
            _sp = _site.span
            print(
                f"SHAPE_UNBRIDGED {_prod.name}->{_cons.name} arg#{_i} "
                f"{_site.callee.name} @ {_sp.file}:{_sp.line}",
                flush=True,
            )

    # ENFORCE the shape-match invariant. Additive + golden-neutral: the
    # bridge relation was validated 0-unbridgeable over the whole corpus, so this
    # fires 0× on clean code; it stops the build (E9039, located) only if a future
    # regression makes an arg→param edge unbridgeable — instead of emitting C++ that
    # clang then rejects.
    # DEPS ARE INDEXED HERE TOO. Without them an unresolved cross-module callee
    # made `resolve_params` return None and the edge was SKIPPED — never checked —
    # so the shape-match invariant was effectively inert for anything calling into
    # a dependency. Measured over 10 modules: 250 -> 830 edges checked (3.3x),
    # with `cloneCensusSmoke` going 1 -> 203 and `pathSmoke` 0 -> 115, because
    # nearly every call a smoke makes is into the kernel.
    #
    # SAFE TO ENFORCE, measured before enabling: UNBRIDGED stayed 0 -> 0 across
    # all 10. That matters because the justification for firing E9039 at all —
    # "the bridge relation was validated 0-unbridgeable over the whole corpus" —
    # had been established on ROOT-ONLY edges, so the ~580 newly-checked ones
    # were never in the validated set. Now they are.
    from .shape_flow import check_module_shapes as _check_shapes

    # ENFORCEMENT STAYS ROOT-ONLY. Indexing deps newly CHECKS ~580 edges (250 ->
    # 830 over 10 modules; cloneCensusSmoke 1 -> 203), and across that sample
    # nothing was unbridgeable — but the golden corpus is 315 modules, and three
    # of them (codecSmoke, memCompareSmoke, a1_I_J_i_e_valueArrayEquals) DO
    # produce unbridged VALUE->BORROW edges. A ten-module sample did not settle a
    # 315-module corpus, and enforcing on it would have failed builds that
    # compile correctly today: the emitted C++ for the codecSmoke case is right
    # (`HexCodec::toHex(static_cast<binary>(0xAB))` reaches the binary overload),
    # because clang resolves the overload from the ARGUMENT while the recorded
    # `callee.params` names the ByteBuffer one.
    #
    # So the residue is a real disagreement worth chasing — either a
    # mis-resolution the checker just made visible, or a `_bridgeable` relation
    # that is incomplete for cross-module edges — and it is TRACKED, not silently
    # passed. Run the census with `EV_SHAPE_VERIFY=1 EV_SHAPE_DEPS=1` to see it.
    _vdeps = ()
    for _site, _arg, _i, _prod, _cons in _check_shapes(evir.root, evir.types, _vdeps):
        _fire_shape(
            _site,
            detail=f"argument #{_i} to `{_site.callee.name}` has representation shape "
            f"{_prod.name} which cannot be lowered into the parameter's "
            f"required {_cons.name} shape",
        )

    # `_escapes` inherits the cfg map's key, now a `MethodId`.
    for _mid, group in _escapes.items():
        cid, mname = _mid.owner, _mid.name
        for s in group:
            if _dump and (
                os.environ.get("EV_ESCAPE_DUMP_ALL") or s.lifetime in (METHOD_LOCAL, UNKNOWN)
            ):
                sp = s.node.span
                print(
                    f"ESCAPE {s.lifetime.upper()} {cid.name}.{mname} "
                    f"{s.field_path} =@ (src={s.source_key}) "
                    f"@ {sp.file}:{sp.line}",
                    flush=True,
                )
            if s.lifetime == METHOD_LOCAL:
                sp = s.node.span
                # FIELD STORES ONLY, for now. `analyze_module_escapes` also yields
                # reference-RETURN sites (`field_path == "<return>"`), and they
                # reach this same loop. None classifies METHOD_LOCAL today, so
                # nothing fires — but that is luck, not design, and the message
                # below would have told a developer "the field outlives it" about a
                # site that has no field.
                #
                # The return case is a REAL dangle and will fire, under its own
                # message, once the lifetime comparison (H4 of the reference-walk
                # design) exists. Until then it is recorded, not reported: firing a
                # correct verdict with a wrong explanation is its own defect.
                if s.field_path == "<return>":
                    continue
                _fire_escape(
                    3040,
                    sp,
                    detail=f"reference `{s.field_path} =@ {s.source_key}`"
                    f" — the local `{s.source_key}` is freed at "
                    f"method exit while the field outlives it",
                )

    # E3048 — a SHARED MUTABLE REFERENCE is a raw pointer, and it must not outlive
    # what it points at (I.I.vi(c)). Decided at each construction site, where the
    # holder and the owner are both visible; an unprovable site is UNSAFE. No ARC
    # fallback exists any more — the retired design promoted exactly these.
    from .shared_ref_flow import check_module as _check_shared_refs, UNSAFE as _SR_UNSAFE

    for _v in _check_shared_refs(evir, cfgs):
        if _v.verdict == _SR_UNSAFE:
            _fire_escape(
                3048,
                _v.span,
                detail=f"`{_v.holder_class}` holds a SHARED MUTABLE REFERENCE "
                f"(`{_v.field}`): {_v.reason}",
            )
    # Hazard 1 — a REFERENCE field's source must outlive its holder. Same walk as
    # E3048, every other reference field. A proven dangle is E3040; a site the walk
    # cannot decide is E3045 / E3046 — a refusal, never reported as a proof.
    # `EV_REFFLOW` also prints every verdict (the census).
    from .reference_flow import (
        record as _record_reference_flow,
        check_module as _check_refs,
        UNSAFE as _RF_UNSAFE,
        CANNOT_DECIDE as _RF_CANNOT,
    )

    _record_reference_flow(evir, cfgs)
    _rf_fired: set = set()
    for _v in _check_refs(evir, cfgs):
        if _v.verdict in (_RF_UNSAFE, _RF_CANNOT):
            _rf_fired.add(
                (
                    getattr(_v.span, "file", None),
                    getattr(_v.span, "line", None),
                    getattr(_v.span, "col", None),
                )
            )
            _fire_escape(
                (_v.code or 3040) if _v.verdict == _RF_UNSAFE else _v.code,
                _v.span,
                detail=f"`{_v.holder_class}` holds a reference (`{_v.field}`): {_v.reason}",
            )

    # The reference walk's refusals (decided above) — same reporter, same codes
    # (UNSAFE -> E3040; CANNOT_DECIDE -> E3045 callee / E3046 owner), and never
    # a second report at a location the holder walk already refused. Under
    # `EV_REFWALK_REPORT_ONLY` (census only) each prints as a `REFWALK_WOULD_FIRE`
    # line instead of stopping the build.
    _fire_refwalk(
        evir.root, _refwalk_rep, _fire_escape, lost=_refwalk_lost, already=frozenset(_rf_fired)
    )

    # The marked-holder walk (`residence`): a value carrying a borrow that is stored in
    # a holder — a collection, a field — must leave the holder before the storage it
    # borrows dies.
    # Proven or not proven, a refusal is E3040; the message says which, and names the
    # referent, the holder and the referer. Never a second report where the holder
    # walk already refused. `EV_RESIDENCE_REPORT_ONLY` is the census hatch (the
    # `EV_REFWALK_REPORT_ONLY` rule: nothing else may set it, and a build with it set
    # has proven nothing): each refusal prints as
    #
    #     RESIDENCE_WOULD_FIRE 3040 <file>:<line>:<col> <Class>.<member> <message>
    #
    # and the build goes on.
    from .residence import check_module as _check_residence
    import sys as _rs_sys

    _rs_report_only = bool(os.environ.get("EV_RESIDENCE_REPORT_ONLY"))
    for _f in _check_residence(evir, cfgs):
        _sp = _f.span
        _rs_at = (getattr(_sp, "file", None), getattr(_sp, "line", None), getattr(_sp, "col", None))
        if _rs_at in _rf_fired:
            continue
        if _rs_report_only:
            print(
                f"RESIDENCE_WOULD_FIRE 3040 {_rs_at[0]}:{_rs_at[1]}:{_rs_at[2]} "
                f"{_f.site_class}.{_f.member} {_f.message}",
                file=_rs_sys.stderr,
                flush=True,
            )
            continue
        _fire_escape(3040, _sp, detail=_f.message)

    # RETAINED-BORROW provenance. Records the call sites that hand a
    # NAMED place into a parameter the callee stores into a field — the borrow a
    # `=@` statement never creates, because an ARGUMENT creates it. The
    # observation fires nothing (`EV_RETAIN_DUMP` prints it); the summary feeds
    # diagnose_module_full below, whose retained verdicts fire as E6087.
    from .retention_flow import module_retaining_summary, observe_module_retention

    observe_module_retention(evir.root)  # EV_RETAIN_DUMP observation
    # The reference walk's summary adds what reaches a REFERENCE field through SUPER, a
    # held holder, a chained `=@`, and every dependency: the loan a holder keeps lasts as
    # long as the holder, whichever route kept it.
    from .reference_flow import reference_summary as _reference_summary
    from .retention_flow import RetentionSummary

    _entries = dict(module_retaining_summary(evir.root))
    _through: set = set()
    for (_c, _m), _got in _reference_summary(evir).items():
        _entries[(_c, _m)] = frozenset(_entries.get((_c, _m), frozenset())) | frozenset(_got)
        _callee = f"{_c}.INIT" if _m.startswith("INIT") else f"{_c}.{_m}"
        _through.update((_callee, _i) for _i in _got)
    _retaining = RetentionSummary(_entries, _through)

    # `diagnose_module_full` is `diagnose_module_all` plus the two call verdict kinds (a
    # borrow through a call / a mutation by a call, and a `=@` that cannot be followed
    # to its owner). The first two lists are diagnose_module_all's. `evir.deps` is
    # passed so a dependency's MODIFY methods (the kernel's `Array.clear`) are mutators
    # and its callees have summaries.
    _loans, _retained, _calls, _untraced = diagnose_module_full(
        evir.root, cfgs, _retaining, tuple(getattr(evir, "deps", ()) or ())
    )
    for _cid, _mname, node, _key in _loans:
        span = node.span
        if ces._ces is not None:
            ces._ces.report_error(
                6048,
                span.file,
                span.line,
                span.col,
                detail="a self-field or indexed element is mutated while it is "
                "borrowed by a live REFERENCE",
            )

    # `EV_LOANFLOW_REPORT_ONLY=1` — THE CENSUS ESCAPE HATCH for the Stage-3
    # verdicts, and nothing else may set it (the `EV_REFWALK_REPORT_ONLY` rule):
    # each would-be diagnostic prints as one line on stderr,
    #
    #     LOANFLOW_WOULD_FIRE <code> <file>:<line>:<col> <reason>
    #
    # and nothing fires, so one pass over a corpus measures every new verdict
    # instead of stopping at the first. A build with it set has proven nothing.
    import sys as _sys

    _lf_report_only = bool(os.environ.get("EV_LOANFLOW_REPORT_ONLY"))
    _lf_seen: set = set()
    for _cid, _mname, node, _key, _why in _calls:
        span = node.span
        _k = (6048, span.file, span.line, span.col)
        if _k in _lf_seen:
            continue
        _lf_seen.add(_k)
        _detail = (
            f"a REFERENCE is live across a call or statement that may "
            f"free what it points at: {_why}"
        )
        if _lf_report_only:
            print(
                f"LOANFLOW_WOULD_FIRE E6048 {span.file}:{span.line}:{span.col} "
                f"{getattr(_cid, 'name', _cid)}.{_mname} {_detail}",
                file=_sys.stderr,
                flush=True,
            )
            continue
        if ces._ces is not None:
            ces._ces.report_error(6048, span.file, span.line, span.col, detail=_detail, at=node)
    for _cid, _mname, node, _why in _untraced:
        span = node.span
        _k = (3046, span.file, span.line, span.col)
        if _k in _lf_seen:
            continue
        _lf_seen.add(_k)
        if _lf_report_only:
            print(
                f"LOANFLOW_WOULD_FIRE E3046 {span.file}:{span.line}:{span.col} "
                f"{getattr(_cid, 'name', _cid)}.{_mname} {_why}",
                file=_sys.stderr,
                flush=True,
            )
            continue
        # THE RULING: a borrow nothing can trace is refused, never passed. Same
        # reporter and code the reference walk uses for "owner not named".
        _fire_escape(3046, span, detail=_why)

    # E6087. The borrow the mutation invalidates was created by an
    # ARGUMENT, not by a `=@` statement, so nothing at the mutation site names it.
    # The detail therefore has to: it carries the HOLDER, which is the only thing
    # the reader can act on (narrow it, drop it, or hand it a copy).
    for _cid, _mname, node, _key, _holder in _retained:
        span = node.span
        if ces._ces is not None:
            # `at=node` so `ces.span_of` derives the RANGE from the node's own
            # Span — it reads `.span.end_line`/`.end_col`, which the IR
            # carries, so the mutation is underlined rather than pointed at.
            # Both ends come from the SAME node: taking the start from one and
            # the end from another inverts the range, and a backwards range
            # degrades silently to the bare point it was meant to replace.
            ces._ces.report_error(
                6087,
                span.file,
                span.line,
                span.col,
                detail=f"`{_key.split(':', 1)[-1]}` is borrowed by `{_holder}`, "
                f"which is still live here",
                at=node,
            )

    # E6087, rule A (I.I.vi(e), gh #737 / gh #735): a reference field bound into a
    # place reached through SELF's own owning fields locks that place and every place
    # above it against replacement, a move out and a MUTABLE REFERENCE hand-off, in
    # every member of the class and of its subclasses (an INIT before the bind
    # excepted). A class property, not a flow fact, so it is decided per class here
    # rather than in the loan walk. Never a second report where the loan walk already
    # refused the statement.
    from .sibling_lock import check_module as _check_sibling_locks, detail_of as _sl_detail

    _lf_6087 = {(n.span.file, n.span.line, n.span.col) for _c, _m, n, _k, _h in _retained}
    for _s in _check_sibling_locks(evir.root, _retaining, evir):
        span = _s.node.span
        if (span.file, span.line, span.col) in _lf_6087:
            continue
        _lf_6087.add((span.file, span.line, span.col))
        if ces._ces is not None:
            ces._ces.report_error(
                6087, span.file, span.line, span.col, detail=_sl_detail(_s), at=_s.node
            )

    # Flow-sensitive concrete-type recovery (the "identity" model). The analyze
    # straight-line fast-path fires the locally-provable-wrong recovery (E2126); this
    # decides the residue it deferred — a control-flow join, a reassignment, an opaque
    # source — with proper branch joins. E2126 (flow proves a non-subtype) is a hard
    # error: report_fatal stops the build before emit, so the `static_cast` build_ir
    # marked on a recovery IrLet is only emitted for a recovery proven sound here. 0
    # recovery sites in the corpus → 0 fires → golden byte-identical.
    # Checked narrowing: an unproven recovery is not E2127. It is legal and checked at
    # run time, and this is the one stage that knows which recoveries flow left
    # unproven, so it stamps them (`checked`) on the EvIR it returns; a proven recovery
    # stays free.
    checked: set = set()
    for _cid, _mname, node, code, target, proven in diagnose_module_recovery(evir, cfgs):
        sp = node.span
        if code == 0:
            checked.add(narrowing_key(node))
            continue
        if ces._ces is not None:
            if code == 2126:
                detail = (
                    f"the proven concrete type `{proven.name}` is not a "
                    f"`{target.name}` on every path to this recovery"
                )
            else:
                detail = (
                    f"the concrete type of `{node.name}`'s source is not "
                    f"statically known here — narrow with `WHEN … IS "
                    f"{target.name}`"
                )
            ces._ces.report_fatal(code, sp.file, sp.line, sp.col, detail=detail)
    if checked:
        import dataclasses as _dc
        from compiler.verify.recovery_flow import stamp_checked  # noqa: F811

        evir = _dc.replace(evir, root=stamp_checked(evir.root, checked))
    return evir
