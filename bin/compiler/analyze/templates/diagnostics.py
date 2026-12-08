# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/diagnostics.py — the monomorphization checks (#76 §8).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.diagnostics
#
# DETECTORS NOW, CODES LATER — DELIBERATELY. §8 names three codes, and each one
# costs, per `docs/adding-a-diagnostic.md` §8b: a CONSTITUTION RULE FIRST, a
# catalog entry with `situations` <= 10 words, a remedy, a resolving constitution
# ref, a detector, a mandatory `at=`, a battery case, and the DEV-then-PROD
# DOUBLE ledger regeneration — with 13 validator tests and four gates policing it.
#
# Two reasons this file computes findings instead of reporting them:
#
#   1. v1 is SHADOW. The locked v1 mode is "assert + record; emit unchanged;
#      run_golden.sh stays byte-identical". A pass that FIRES a new error in
#      shadow mode is not shadowing — it can fail a build that compiles today.
#   2. The rule comes first. A code minted before its Constitution rule is a
#      diagnostic with nothing to resolve to, and `run_diagnostic_protocol.sh`
#      check D exists to catch exactly that shape.
#
# So each finding carries its INTENDED code slot and everything a report needs
# (`at`, the instantiation, the requiring site). Wiring them to real codes is one
# small change once the rules land — and until then a finding is visible in the
# shadow record rather than silently absent, which is the direction that matters:
# under-reporting is what lets a bad instantiation through.
#
# `E9###` cross-module-unavailable is NOT here. It belongs to §7's EvIR path
# (Phase 4), which does not exist yet, and a detector for a path with no producer
# would be a guard that can only ever pass.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses

from compiler.common import ast_nodes as ast


@dataclasses.dataclass(frozen=True)
class Finding:
    """One monomorphization problem, with everything a report would need.

    `at` is mandatory by the diagnostic protocol even in shadow: a finding that
    cannot say WHERE is not actionable, and recording it without a location now
    would mean discovering later that the location was never captured.
    """

    slot: str  # the intended code slot, e.g. "expansive-template"
    message: str
    at: str  # file:line:col of the offending declaration/site
    instantiation: str = ""  # the instantiation that surfaced it
    required_from: str = ""  # the site that required that instantiation
    node: object = dataclasses.field(default=None, compare=False)  # the node `at` names

    @property
    def code(self) -> int:
        """The code this finding reports under (Constitution I.K.ix (h), (i))."""
        return _CODES[self.slot]

    def render(self) -> str:
        """`E2156 file:line:col — message`, the shadow record's form."""
        return f"E{self.code} {self.at} — {self.message}"


# Each finding's slot and the code that reports it (Brian approved 2026-10-14).
_CODES = {"expansive-template": 2155, "unresolved-after-substitution": 2156}


def _at(node) -> str:
    f = getattr(node, "source_file", None) or "<unknown>"
    return f"{f}:{getattr(node, 'line', 0)}:{getattr(node, 'col', 0)}"


# ── expansive templates (§8) ─────────────────────────────────────────────────
def _template_refs(decl, template_names: set):
    """Every (referenced template name, TypeRef) this declaration mentions."""

    def walk(node, depth=0):
        if node is None or isinstance(node, (str, bytes, int, float, bool)) or depth > 80:
            return
        if isinstance(node, ast.TypeRef):
            if node.name in template_names:
                yield node.name, node
            for p in node.params or ():
                yield from walk(p, depth + 1)
            return
        if isinstance(node, (list, tuple)):
            for x in node:
                yield from walk(x, depth + 1)
            return
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            for f in dataclasses.fields(node):
                yield from walk(getattr(node, f.name, None), depth + 1)

    yield from walk(decl)


def build_reference_graph(decls, template_names: set) -> dict:
    """template -> the set of templates its body references. Edges only."""
    g: dict = {}
    for d in decls:
        nm = getattr(d, "name", None)
        if nm not in template_names:
            continue
        g.setdefault(nm, set()).update(r for r, _ref in _template_refs(d, template_names))
    return g


def _reaches(graph: dict, start: str, target: str) -> bool:
    """Can `start` reach `target` by template references? (transitive)"""
    seen, stack = set(), [start]
    while stack:
        cur = stack.pop()
        if cur == target and cur in seen:
            return True
        if cur in seen:
            continue
        seen.add(cur)
        for nxt in graph.get(cur, ()):
            if nxt == target:
                return True
            stack.append(nxt)
    return False


def check_expansive(decl, template_names: set, type_params: set, graph: dict | None = None) -> list:
    """THE EXPANSIVENESS RULE — declaration-time and structural (§8).

    An argument in a SELF-INSTANTIATING position must be a BARE FORMAL (`T`) or a
    GROUND type — never a CONSTRUCTED type (`Grow[Array[T]]`).

    "SELF-INSTANTIATING" MEANS ON A CYCLE, AND OMITTING THAT OVER-FIRES. §8 says
    "a template's body instantiates ITSELF (transitively)". The first cut of this
    check tested only "references some template with a constructed argument", and
    the kernel answered with 2 findings where §8 predicts zero:
    `MessageBroker[T]` naming `OwnedList[Channel[T]]`. That is not expansive —
    substituting `T:=int32` gives `OwnedList[Channel[int32]]` and the closure
    ENDS, because `OwnedList` does not reference `MessageBroker` back. Divergence needs
    the reference to return to the declaring template, so each round re-enters it
    one nesting level deeper. `Grow` naming `Grow[Array[T]]` is a self-loop and
    does diverge.

    Without the cycle condition the rule would reject ordinary generic
    composition — one template holding another parameterised by its own formal —
    which is most of what the kernel's containers do.

    Measured: `LENS_LOWERING_DESIGN.md` §2.3.1 records every edge argument in the
    corpus as already a bare formal or a ground type, so this finds ZERO on
    today's code and 1 on `probes/mono/m11expansive` — the fixture whose closure
    diverges at +3 items per round. Zero is only meaningful because the fixture
    is non-zero.
    """
    out: list = []
    name = getattr(decl, "name", None)
    if not name:
        return out  # an unnamed declaration has no cycle to be on
    for ref_name, ref in _template_refs(decl, template_names):
        if not (ref.params or ()):
            continue
        # the edge must return to THIS template, directly or transitively
        if ref_name != name and not (graph and _reaches(graph, ref_name, name)):
            continue
        for arg in ref.params:
            # §8's rule has exactly two permitted shapes: a BARE FORMAL (`T`) or a
            # GROUND type. Anything that mentions a formal without BEING one is
            # constructed, and re-enters the template one level deeper each round.
            #
            # Testing "has params" is not enough, and the pass test caught it:
            # `Grow[T[]]` is a TypeRef named `T` carrying `is_array` and NO
            # params, so a params-only test skipped it — while it diverges
            # exactly as `Grow[Array[T]]` does. Nesting can come from a SHAPE as
            # readily as from a type argument.
            bare_formal = (
                getattr(arg, "name", None) in type_params
                and not (getattr(arg, "params", None) or ())
                and not _has_shape(arg)
            )
            if bare_formal:
                continue
            if not _mentions(arg, type_params):
                continue  # a ground type is closed; it ends
            out.append(
                Finding(
                    slot="expansive-template",
                    message=(
                        f"template '{name}' instantiates '{ref_name}' with the "
                        f"constructed argument '{_render(arg)}', which mentions a "
                        f"type parameter — the closure grows by nesting depth "
                        f"every round and never converges"
                    ),
                    at=_at(ref),
                    node=ref,
                )
            )
    return out


def _has_shape(t) -> bool:
    """Does this TypeRef carry a shape? A shape is nesting just as an argument is."""
    return bool(
        getattr(t, "is_array", False)
        or getattr(t, "fixed_dims", None)
        or getattr(t, "is_ndarray", False)
        or getattr(t, "is_sso", False)
    )


def _mentions(t, names: set) -> bool:
    if getattr(t, "name", None) in names:
        return True
    return any(_mentions(p, names) for p in (getattr(t, "params", None) or ()))


def _render(t) -> str:
    base = getattr(t, "name", "?")
    if getattr(t, "params", None):
        base += "[" + ",".join(_render(p) for p in t.params) + "]"
    return base


# ── unresolved after substitution (§8) ───────────────────────────────────────
def check_unresolved(subst_result, known_names: set) -> list:
    """A symbol that fails to resolve in the SUBSTITUTED body.

    The substituted class is about to be handed to run 2 and then to `build_ir`,
    which stamps the ownership facts the memory-safety walk reads. A name that
    does not resolve there is not a late error to be discovered downstream — it
    means the body about to be stamped is not the body anyone wrote.

    `substitute` already records what IT could not decide (an unresolvable WHEN
    arm, an uncomposable shape); those are carried through here rather than
    re-derived, so there is one account of what went wrong with an instantiation.
    """
    out: list = []
    for u in getattr(subst_result, "undecided", ()) or ():
        out.append(
            Finding(
                slot="unresolved-after-substitution",
                message=f"in {subst_result.name}: {u}",
                at=_at(subst_result.decl),
                instantiation=subst_result.name,
            )
        )

    refs: list = []
    _collect_named(subst_result.decl, refs)
    for r in refs:
        nm = getattr(r, "name", None)
        if nm and known_names and nm not in known_names:
            out.append(
                Finding(
                    slot="unresolved-after-substitution",
                    message=(f"in {subst_result.name}: '{nm}' does not resolve after substitution"),
                    at=_at(r),
                    instantiation=subst_result.name,
                )
            )
    return out


def _collect_named(node, out: list, depth: int = 0) -> None:
    if node is None or isinstance(node, (str, bytes, int, float, bool)) or depth > 80:
        return
    if isinstance(node, ast.TypeRef):
        out.append(node)
        for p in node.params or ():
            _collect_named(p, out, depth + 1)
        return
    if isinstance(node, (list, tuple)):
        for x in node:
            _collect_named(x, out, depth + 1)
        return
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        for f in dataclasses.fields(node):
            _collect_named(getattr(node, f.name, None), out, depth + 1)


def render_report(f: "Finding") -> str:
    """The §8 dedup shape: anchored at the template, naming the instantiation
    that surfaced it and the site that required it."""
    lines = [f"  {f.message}", f"    at                 {f.at}"]
    if f.instantiation:
        lines.append(f"    in instantiation of  {f.instantiation}")
    if f.required_from:
        lines.append(f"    required from        {f.required_from}")
    return "\n".join(lines)
