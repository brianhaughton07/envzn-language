# compiler/analyze/acceptance/verdict_ledger.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The verdict ledger: one entry per AST node, recording what it has proven.

Every node the node index reaches gets an entry when the ledger opens. The
entry starts UNPROVEN, owing every obligation its kind declares
(`obligations.obligations_for`). A rule that has shown a property of the node
calls `discharge` from its positive branch; the node is proven once nothing is
outstanding.

The ledger is keyed by the node's `nid`, which every AST node carries (Phase 7
of 11, step 17), so an entry follows the node itself rather than an equal-looking
copy, and no lookup depends on object identity.

Step 18 opens the ledger and reports nothing. The acceptance census (step 19)
counts what is outstanding over the corpus; Phase 10 of 11 makes an outstanding
obligation a located error. Each entry therefore carries the source file and
span such an error will name (`span_of`, the one reader of a node's position).

A misuse of the ledger is a defect in the compiler, never in the program being
compiled, so it raises `CompilerInvariantError`: discharging an obligation the
node does not owe, discharging a node the ledger never opened, discharging
`UNDECLARED_KIND`, or opening one node twice.

TEMPLATES (step 20). The full analysis judges a template's generic declaration
and every instance of it as ordinary classes. All of them are copies of the
template as parsed, so every copy of one template node shares an ORIGIN
(`ast_nodes.origin_nid`). A report reads `findings()`, which applies two rules
by origin (experiment E19):

- the generic's obligation is credited when EVERY instance proved it; one
  instance proving it is not enough, and a template with no instance stands on
  its own proofs;
- an obligation still outstanding in any copy is ONE finding, reported at the
  template's line, however many instances share it.

So a template body is judged once per place, never once per instance.

CONCRETE CODE ONLY (Brian, 2026-11-24). Obligations are owed by concrete code:
an ordinary declaration, and every instance of a template. A generic body (a
class or interface with type parameters, or a generic method, that is not an
instance) owes nothing to the count: its T places cannot be proven where T is
unknown, and each instance is judged exactly like any other class. The generic
body is still checked by the analyzer's detectors (and its use of T by its
qualifier, gh #551), and its entries stay open, so a rule may still vouch them;
they are simply not counted. So a template no build instantiates owes nothing.
A generic STRUCT is not monomorphized, so no instance would ever judge it: it
stays owed as written.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

from compiler.analyze.acceptance.obligations import UNDECLARED_KIND, Obligation, obligations_for
from compiler.common.ast_node_index import IndexedNode, NodeIndex
from compiler.common.ast_nodes import ClassDecl, InterfaceDecl, MethodDecl, origin_nid
from compiler.common.ces import CompilerInvariantError, span_of


@dataclass
class VerdictEntry:
    """The ledger's record of one node: what it still owes, and who proved the rest.

    `outstanding` maps each obligation not yet proven, by name, to its
    declaration, in report order. `discharged_by` maps each proven obligation's
    name to the rule that proved it.
    """

    node: Any  # any AST node — every kind gets an entry
    kind: str  # the node's AST class name
    source_file: str  # the file the node was written in, from the node index
    outstanding: dict[str, Obligation]
    discharged_by: dict[str, str] = field(default_factory=dict)
    # The nid of the parsed node this one copies (its own, when it is no copy):
    # shared by a template node's generic copy and every instance of it.
    origin: int = 0
    # True when the node sits inside a template instance (a class or a generic
    # method instantiated over concrete types), where a finding is the template's.
    inside_instance: bool = False
    # True when the node sits inside a generic body that is not an instance: it
    # owes nothing to a report or the census (concrete code only, 2026-11-24).
    inside_generic: bool = False

    @property
    def is_proven(self) -> bool:
        """True once every obligation the node owes has been discharged."""
        return not self.outstanding

    @property
    def span(self) -> tuple[int, int, int, int]:
        """`(line, column, end_line, end_column)` of the node, for a located report."""
        return span_of(self.node)

    def owes(self, obligation_name: str) -> bool:
        """True when the node owes the named obligation, proven yet or not."""
        return obligation_name in self.outstanding or obligation_name in self.discharged_by


@dataclass(frozen=True)
class Finding:
    """One place that has not proven itself: the entry it is reported at, and the
    names of the obligations still outstanding there, in report order."""

    entry: VerdictEntry
    obligation_names: tuple[str, ...]


def _inside_instance(indexed_node: IndexedNode) -> bool:
    """True when the node, or a declaration enclosing it, is a template instance.

    A class or interface instance carries the template it came from
    (`template_id`, set by SUBSTITUTE); a generic-method instance carries the types
    it was instantiated over (`instance_args`). (An interface instance was missed
    until 2026-11-18: each one's copied qualifier counted as authored code.)"""
    for declaration in (*indexed_node.declaration_chain, indexed_node.node):
        if (
            isinstance(declaration, (ClassDecl, InterfaceDecl))
            and declaration.template_id is not None
        ):
            return True
        if isinstance(declaration, MethodDecl) and declaration.instance_args:
            return True
    return False


def _inside_generic(indexed_node: IndexedNode) -> bool:
    """True when the node, or a declaration enclosing it, is a generic body: a
    class, interface or method that has type parameters.

    The same test the template collector (`templates/collect.py`) and the emitter
    (`cxx_emit/instances.py`, which emits no C++ for a generic, §10.3) use to set
    generics apart: an instance has none, because SUBSTITUTE and the method round
    clear them. A generic method inside an instance class keeps its own, so its
    body is generic too."""
    for declaration in (*indexed_node.declaration_chain, indexed_node.node):
        if (
            isinstance(declaration, (ClassDecl, InterfaceDecl, MethodDecl))
            and declaration.type_params
        ):
            return True
    return False


class VerdictLedger:
    """Every node's verdict, in the order the node index recorded the nodes."""

    def __init__(self) -> None:
        # nid -> entry. A dict keeps insertion order, which is source order
        # when the entries are opened from the node index.
        self._entries_by_nid: dict[int, VerdictEntry] = {}

    def __len__(self) -> int:
        return len(self._entries_by_nid)

    def open_entry(self, indexed_node: IndexedNode) -> VerdictEntry:
        """Open the entry for one indexed node, owing everything its kind declares.

        A node is judged once: opening it a second time would let two verdicts
        disagree about it, so it is refused."""
        node = indexed_node.node
        # The index deduplicates by identity, so a second open means two walks
        # (or two pipeline runs) are writing to one ledger.
        if node.nid in self._entries_by_nid:
            raise CompilerInvariantError(
                f"verdict ledger: {indexed_node.kind} at {_location(indexed_node.source_file, node)} "
                f"was opened twice; every node gets exactly one verdict entry"
            )
        # The file comes from the index, which inherits it from the nearest
        # declaration that names one — many nodes carry no file of their own.
        entry = VerdictEntry(
            node=node,
            kind=indexed_node.kind,
            source_file=indexed_node.source_file,
            outstanding={
                obligation.name: obligation for obligation in obligations_for(indexed_node)
            },
            origin=origin_nid(node),
            inside_instance=_inside_instance(indexed_node),
            inside_generic=_inside_generic(indexed_node),
        )
        self._entries_by_nid[node.nid] = entry
        return entry

    def has_entry(self, node: Any) -> bool:
        """Whether the ledger opened an entry for `node`. A rule whose walk also
        reaches nodes outside the index (a dependency's, a synthesized copy) asks
        this before vouching: such a node owes nothing here, and its indexed
        original, if any, stays owed until a walk reaches it."""
        return getattr(node, "nid", None) in self._entries_by_nid

    def entry_of(self, node: Any) -> VerdictEntry:
        """The entry opened for `node`; refused when the ledger never opened one."""
        entry = self._entries_by_nid.get(node.nid)
        # A node outside the index is a copy or a node built after it: a rule
        # vouching for it would leave the indexed original unproven.
        if entry is None:
            raise CompilerInvariantError(
                f"verdict ledger: {type(node).__name__} at {_location('', node)} was never "
                f"opened; only nodes the node index reached have verdict entries"
            )
        return entry

    def discharge(self, node: Any, obligation: Obligation, rule: str) -> None:
        """Record that `rule` proved `obligation` for `node`.

        Called only from a rule's positive branch. When two rules prove the
        same obligation, the first one is kept: the verdict names the rule that
        proved it first, and a later proof changes nothing."""
        entry = self.entry_of(node)
        # No rule may vouch for a kind that never said what it must prove.
        if obligation.name == UNDECLARED_KIND.name:
            raise CompilerInvariantError(
                f"verdict ledger: rule `{rule}` tried to discharge UNDECLARED_KIND for "
                f"{entry.kind}; a kind that declares no obligations can never be accepted — "
                f"declare its obligations in analyze/acceptance/obligations.py"
            )
        # A proof of something the node does not owe is a rule aimed at the wrong node.
        if not entry.owes(obligation.name):
            raise CompilerInvariantError(
                f"verdict ledger: rule `{rule}` discharged {obligation.name} for "
                f"{entry.kind} at {_location(entry.source_file, node)}, which does not owe it"
            )
        # Already proven: the first rule's verdict stands.
        if obligation.name in entry.discharged_by:
            return
        # Move the obligation from owed to proven, naming the rule that proved it.
        del entry.outstanding[obligation.name]
        entry.discharged_by[obligation.name] = rule

    def entries(self) -> Iterator[VerdictEntry]:
        """Every entry, in source order."""
        return iter(self._entries_by_nid.values())

    def nodes_with_outstanding_obligations(self) -> list[VerdictEntry]:
        """The concrete entries that still owe something, in source order — the
        nodes a located error will name once the build is gated on the ledger."""
        return [
            entry
            for entry in self._entries_by_nid.values()
            if not entry.is_proven and not entry.inside_generic
        ]

    def is_fully_discharged(self) -> bool:
        """True when no place has a finding: every node proved what it owes, a
        template's generic through all of its instances."""
        return not self.findings()

    def places(self, include_generic: bool = False) -> dict[int, list[VerdictEntry]]:
        """The entries grouped by origin, in source order of each group's first
        entry: one group per place in the source, however many copies judged it.

        Only concrete copies are grouped, so a place written only in a generic
        body with no instance is no place at all. `include_generic` groups the
        generic copies too, for a test that reads what a generic body proved."""
        groups: dict[int, list[VerdictEntry]] = {}
        for entry in self._entries_by_nid.values():
            if entry.inside_generic and not include_generic:
                continue
            groups.setdefault(entry.origin, []).append(entry)
        return groups

    def findings(self, include_generic: bool = False) -> list[Finding]:
        """Every concrete place still owing something, once each, with the template
        rules applied: what a report reads, and what the acceptance census counts.
        `include_generic` also judges generic bodies on their own proofs, credited
        by their instances, as the ledger did before 2026-11-24 (tests only)."""
        findings = []
        for copies in self.places(include_generic).values():
            finding = _finding_for_place(copies)
            if finding is not None:
                findings.append(finding)
        return findings


def open_verdict_ledger(node_index: NodeIndex) -> VerdictLedger:
    """A ledger with one entry, owing everything, for every node the index reached."""
    ledger = VerdictLedger()
    # The index lists nodes in source order, so the ledger, and any report read
    # from it, does too.
    for indexed_node in node_index.entries:
        ledger.open_entry(indexed_node)
    return ledger


def _finding_for_place(copies: list[VerdictEntry]) -> Finding | None:
    """The finding for one place, from every entry that judged a copy of it.

    The place is reported at the copy that is not an instance — the template's
    generic, or the only node of an ordinary place — and at the first instance
    when the template belongs to another module and has no generic here. Every
    copy sits on the template's line, since a copy keeps its node's position."""
    instances = [entry for entry in copies if entry.inside_instance]
    authored = [entry for entry in copies if not entry.inside_instance]
    reported_at = authored[0] if authored else copies[0]
    # A dict keeps the first-seen order: the generic's obligations, then any an
    # instance alone still owes.
    outstanding_names: dict[str, None] = {}
    for entry in authored:
        for name in entry.outstanding:
            # Credited: every instance of the template proved what the generic did not.
            if instances and all(name in instance.discharged_by for instance in instances):
                continue
            outstanding_names[name] = None
    # An instance analyzed over a real type can fail where the generic held.
    for instance in instances:
        for name in instance.outstanding:
            outstanding_names[name] = None
    if not outstanding_names:
        return None
    return Finding(reported_at, tuple(outstanding_names))


def _location(source_file: str, node: Any) -> str:
    """`file:line:column` of a node, for an invariant message."""
    line, column, _end_line, _end_column = span_of(node)
    return f"{source_file or '<unknown file>'}:{line}:{column}"
