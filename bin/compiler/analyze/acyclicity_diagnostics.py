# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/acyclicity_diagnostics.py — ARC acyclicity / no-leak theorem
# (V1 ARC, 2026-05-29)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Refcounting's only leak source is a cycle of strong references: two (or
#   more) objects that keep each other alive never reach a last-strong-drop,
#   so their `_ev_shared` refcounts never hit zero. This pass makes "no leaks"
#   a COMPILE-TIME theorem (ENVZN_CONSTITUTION.md §9.1 / §9.5) by rejecting
#   such a cycle outright:
#
#       E3033  memory:strong-ref-cycle
#
#   Model. Two edge kinds keep a referent alive:
#     • owning edges     — C owns an instance of X via a `_ev_unique<X>`: a
#                          plain class field, or a *non-SHARED* class element of
#                          an owned collection field.
#     • strong edges     — C holds a `_ev_shared<X>` strong reference. Two
#                          surface forms produce one: (a) a `SHARED MUTABLE
#                          REFERENCE X` field whose referent X is SHARED-lowered;
#                          and (b) a *SHARED-lowered* element X owned through a
#                          collection field (`Array[X]`, `{X}`, …) —
#                          type_lowering's `_owning_handle` lowers such an element
#                          to `_ev_shared<X>`, so the collection holds a
#                          refcounted, cycle-capable edge, NOT unique ownership.
#   "SHARED-lowered" is the UNIFIED predicate `shared_lowered` — exactly the
#   emitter's `TypeUniverse.is_shared_eligible`: shared-eligible (Phase 2's
#   `shared_eligible_types`, the SMR-referenced subset) OR carrying the per-class
#   `is_shared` marker (any `SHARED CLASS`, SMR-referenced or not). Keying the
#   seed on this — not the SMR-only subset — is the Bug #275 fix (below).
#   Plain `REFERENCE` / borrow fields keep nothing alive and are NOT edges.
#
#   A cycle in the combined (owning ∪ strong) graph is a leak ONLY when it
#   contains a strong edge: a pure-owning cycle is *owning recursion*
#   (LinkedListNode.next owning the next node, Box[T], a `Node[] kids` tree …)
#   which is acyclic at the object level — unique ownership cannot close a
#   runtime cycle. So the check starts only from strong edges: for each strong
#   edge A → B, if B can reach A again through any keep-alive edge, that strong
#   edge closes a cycle → E3033. Owning recursion over non-eligible types,
#   never being a strong-edge source, is exempt by construction (the spike's
#   `owns_star` self-loop test). NOTE the SHARED carve-out: a collection of a
#   `SHARED CLASS` monitor (`Array[Channel]`, `OwnedList[NodeH]`) is a strong
#   edge (b) — whether or not the monitor is SMR-referenced — so a cycle through
#   it IS caught: the runtime stores `_ev_shared` there, and a `_ev_shared` cycle
#   is precisely what leaks. (Soundness-first, per the P0 phasing: this seeds a
#   strong edge for every SHARED-lowered owner, so a self-referential SHARED tree
#   that is acyclic at the INSTANCE level is conservatively rejected too — the
#   E5 false-positive that only the P2 instance-level strong-DAG resolves.)
# ─────────────────────────────────────────────────────────────────────────────
"""ARC acyclicity pass — strong-reference-cycle detection (E3033)."""

from __future__ import annotations

from collections import defaultdict
from compiler.common import template_names
from typing import TYPE_CHECKING, Optional

from compiler.common import ces

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _base_name(name: str) -> str:
    """Does:    strips a type name's namespace and generic tail: `a::Box[T]` -> `Box`.
    When:    matching field types and class names against the class universe.
    Expects: name: a type name as written, possibly "".
    Returns: the bare name; "" for ""; a template instance's generated name unchanged,
             since an instance keeps its whole name (M1, §6.3.1 — declaration_key).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if template_names.is_instance_name(name):
        return name  # M1 (§6.3.1): an instance keeps its whole name — declaration_key
    if not name:
        return ""
    if "::" in name:
        name = name.rsplit("::", 1)[1]
    for sep in ("[", "<"):
        if sep in name:
            name = name.split(sep, 1)[0]
    return name.strip()


def _fire(code: int, src: str, line: int, msg: str, at=None) -> None:
    """Does:    reports a fatal diagnostic and ends the pass.
    When:    diagnose_acyclicity, on the first strong-reference cycle.
    Expects: code: the diagnostic number. src, line: its location. msg: the message used
             when no CES engine is active. at: the node to span, or None.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E<code> through the CES engine, which never returns: RecoverableError below the
             --max-errors cap, so later errors are still collected, and SystemExit at it.
             With no engine, a ValueError carrying msg and the code.
    """
    if ces._ces:
        ces._ces.report_fatal(code, src, line, at=at)
    raise ValueError(f"line {line}: {msg} (E{code})")


def _class_types_in(tref, universe: set) -> set:
    """Does:    lists the classes a field of type `tref` keeps alive: the type's own base
             name and, recursively, every type parameter's.
    When:    diagnose_acyclicity, building each owning field's keep-alive edges.
    Expects: tref: the field's TypeRef, or None. universe: the known class names.
    Returns: the names found in `universe`, so `Foo`, `Foo[]`, `{Foo}`, `{K:V}` and
             `Array[Foo]` all yield their classes while type parameters and primitives
             drop out; empty for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: set = set()
    if tref is None:
        return out
    base = _base_name(getattr(tref, "name", "") or "")
    if base in universe:
        out.add(base)
    for p in getattr(tref, "params", None) or ():
        out |= _class_types_in(p, universe)
    return out


def _reaches(start: str, target: str, edges: dict) -> bool:
    """Does:    tests whether `target` is reachable from `start` along one or more edges.
    When:    diagnose_acyclicity, checking whether a strong edge's far end leads back to
             its source.
    Expects: start, target: class names. edges: each class -> the classes it keeps alive.
    Returns: True when such a path exists; `start` reaches itself only by a path that
             returns to it.
    Mutates: nothing; reading `edges` never adds a key.
    Fails:   never.
    Errors:  never.
    """
    seen: set = set()
    frontier = list(edges.get(start, ()))
    while frontier:
        n = frontier.pop()
        if n == target:
            return True
        if n in seen:
            continue
        seen.add(n)
        frontier.extend(edges.get(n, ()))
    return False


def diagnose_acyclicity(program: "Program", dep_programs: Optional[dict] = None) -> None:
    """Does:    rejects a strong-reference cycle, the one leak refcounting can never reclaim
             (ENVZN_CONSTITUTION.md §9.1, §9.5).
    When:    the analyzer pipeline's acyclicity pass (pipeline_definition._acyclicity).
    Expects: program: the analyzed Program, carrying Phase 2's shared_eligible_types.
             dep_programs: the dependencies' Programs by name, or None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no strong edge exists, the common case: the kernel has none.
    Errors:  E3033 for the first strong edge A -> B where B keeps A alive again; it is fatal,
             so the build fails.
    """
    shared_eligible = getattr(program, "shared_eligible_types", None) or frozenset()

    # Class universe: this program's classes plus dependencies', so owning
    # edges into imported classes resolve. Names are base (un-parameterized).
    universe = {c.name for c in program.classes}
    if dep_programs:
        for dep in dep_programs.values():
            universe |= {c.name for c in getattr(dep, "classes", None) or ()}

    # Unified strong-edge predicate (Bug #275 — the "walk, don't infer" P0 seam
    # closure). The emitter lowers ANY `SHARED CLASS` owned/collected as a value
    # to a refcounted `_ev_shared<T>` (type_lowering `_owning_handle` →
    # TypeUniverse.is_shared_eligible, which is `shared_eligible ∪ {is_shared}`),
    # NOT only the SMR-referenced subset that Phase 2's `shared_eligible_types`
    # holds. Seeding strong edges from the SMR-only set left a leak seam: a
    # `SHARED CLASS` with no `SHARED MUTABLE REFERENCE` anywhere still emits an
    # `_ev_shared` cycle yet was never rejected (NodeG <-> NodeH). Seed from the
    # SAME predicate the emitter refcounts on — eligibility OR the per-class
    # `is_shared` marker — so the leak cycle is caught at compile time. (A dep's
    # imported `SHARED CLASS` carries `is_shared` too, matching is_shared_eligible's
    # dep fallback.)
    shared_lowered: set = set(shared_eligible)
    shared_lowered |= {c.name for c in program.classes if getattr(c, "is_shared", False)}
    if dep_programs:
        for dep in dep_programs.values():
            shared_lowered |= {
                c.name
                for c in getattr(dep, "classes", None) or ()
                if getattr(c, "is_shared", False)
            }

    keepalive: dict = defaultdict(set)  # C -> classes it keeps alive
    strong: dict = defaultdict(set)  # C -> classes it strong-refs
    lines: dict = {}  # (A, B) strong edge -> source line

    for c in program.classes:
        for f in getattr(c, "fields", None) or ():
            if getattr(f, "foreign_cpp_type", None):
                continue
            tref = getattr(f, "type", None)
            if getattr(f, "is_mutable_reference", False):
                # SHARED MUTABLE REFERENCE — a strong edge iff the referent is
                # SHARED-lowered (escaping, post force-borrow). An SMR to a
                # non-shared type cannot exist (E2117).
                t = _base_name(getattr(tref, "name", "") or "")
                if t in shared_lowered:
                    strong[c.name].add(t)
                    keepalive[c.name].add(t)
                    lines[(c.name, t)] = getattr(f, "line", getattr(c, "line", 0))
            elif getattr(f, "is_reference", False):
                continue  # plain REFERENCE borrow — keeps nothing alive
            else:
                # Owning field (plain class or owned collection of classes).
                owned = _class_types_in(tref, universe)
                keepalive[c.name] |= owned
                # A *SHARED-lowered* element owned through a collection lowers
                # to a strong `_ev_shared<E>` handle (type_lowering `_owning_handle`:
                # `Array[Channel]` -> `_ObjectArray<_ev_shared<Channel>>`), so it is
                # a refcounted edge that CAN close a leak cycle — not the unique
                # ownership the no-leak premise assumes. Seed it as a strong edge
                # (a cycle source), exactly like a SHARED MUTABLE REFERENCE. This
                # now uses the unified predicate (`shared_lowered`), so a no-SMR
                # `SHARED CLASS` element (NodeH in an `OwnedList[NodeH]`) — which
                # the emitter still refcounts — is a strong edge too, not silently
                # skipped (Bug #275). A non-shared owned element (plain class /
                # owning recursion such as `Node[] kids`) lowers to `_ev_unique`
                # and stays keepalive-only — unique ownership cannot cycle, so it
                # is exempt by construction.
                for e in owned & shared_lowered:
                    strong[c.name].add(e)
                    lines.setdefault((c.name, e), getattr(f, "line", getattr(c, "line", 0)))

    # A strong edge A -> B closes a cycle iff B reaches A again.
    for a, targets in strong.items():
        for b in targets:
            if _reaches(b, a, keepalive):
                src = getattr(program, "source_file", "") or ""
                _fire(
                    3033,
                    src,
                    lines.get((a, b), 0),
                    f"strong reference '{a}' -> '{b}' closes an ownership "
                    f"cycle ('{b}' reaches '{a}' again through owning/strong "
                    f"edges) — refcounting can never reclaim it; break the "
                    f"cycle by making one edge a plain REFERENCE borrow",
                )
