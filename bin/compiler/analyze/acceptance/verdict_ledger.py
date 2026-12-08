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

The ledger is keyed by the node's `nid`, which every AST node carries, so an
entry follows the node itself rather than an equal-looking copy, and no lookup
depends on object identity.

The ledger reports nothing itself. The acceptance census counts what is
outstanding over the corpus, and an outstanding obligation is meant to become a
located error, so each entry carries the source file and span such an error
will name (`span_of`, the one reader of a node's position).

A misuse of the ledger is a defect in the compiler, never in the program being
compiled, so it raises `CompilerInvariantError`: discharging an obligation the
node does not owe, discharging a node the ledger never opened, discharging
`UNDECLARED_KIND`, or opening one node twice.

TEMPLATES. The full analysis judges a template's generic declaration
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

CONCRETE CODE ONLY. Obligations are owed by concrete code:
an ordinary declaration, and every instance of a template. A generic body (a
class or interface with type parameters, or a generic method, that is not an
instance) owes nothing to the count: its T places cannot be proven where T is
unknown, and each instance is judged exactly like any other class. The generic
body is still checked by the analyzer's detectors (and its use of T by its
qualifier), and its entries stay open, so a rule may still vouch them;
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
    # owes nothing to a report or the census (concrete code only).
    inside_generic: bool = False

    @property
    def is_proven(self) -> bool:
        """Does:    tells whether the node has discharged every obligation it owes.
        When:    VerdictLedger.nodes_with_outstanding_obligations; tests.
        Expects: nothing.
        Returns: True once `outstanding` is empty.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return not self.outstanding

    @property
    def span(self) -> tuple[int, int, int, int]:
        """Does:    reads the node's position, for a located report.
        When:    tests; the located error an outstanding node is meant to raise.
        Expects: nothing.
        Returns: `(line, column, end_line, end_column)` from ces.span_of.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return span_of(self.node)

    def owes(self, obligation_name: str) -> bool:
        """Does:    tells whether the node owes the named obligation, proven yet or not.
        When:    VerdictLedger.discharge, before recording a proof; proof.vouch_module_rule; rules
                 that vouch only an owed claim (move_rhs, reference_init, oop, union,
                 module_checks).
        Expects: obligation_name: an obligation's name, e.g. "UNION_ARMS_HOLDABLE".
        Returns: True when the name is outstanding or already discharged; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return obligation_name in self.outstanding or obligation_name in self.discharged_by


@dataclass(frozen=True)
class Finding:
    """One place that has not proven itself: the entry it is reported at, and the
    names of the obligations still outstanding there, in report order."""

    entry: VerdictEntry
    obligation_names: tuple[str, ...]


def _inside_instance(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether the node, or a declaration enclosing it, is a template instance.
    When:    VerdictLedger.open_entry, setting `inside_instance`; foreign_return_diagnostics, which
             skips an instance's copy.
    Expects: indexed_node: a node index entry, carrying its declaration chain.
    Returns: True when a class or interface on the chain carries `template_id` (set by SUBSTITUTE),
             or a method on it carries `instance_args`; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    An interface instance counts the same way: its copied qualifier is not authored code.
    """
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
    """Does:    tells whether the node, or a declaration enclosing it, is a generic body: a class,
             interface or method that has type parameters.
    When:    VerdictLedger.open_entry, setting `inside_generic`.
    Expects: indexed_node: a node index entry, carrying its declaration chain.
    Returns: True when any declaration on the chain, or the node itself, has type_params.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The same test the template collector (`templates/collect.py`) and the emitter
    (`cxx_emit/instances.py`, which emits no C++ for a generic) use to set generics apart: an
    instance has none, because SUBSTITUTE and the method round clear them. A generic method inside
    an instance class keeps its own, so its body is generic too.
    """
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
        """Does:    creates an empty ledger.
        When:    open_verdict_ledger; tests.
        Expects: nothing.
        Returns: nothing.
        Mutates: self: an empty nid -> entry map.
        Fails:   never.
        Errors:  never.
        """
        self._entries_by_nid: dict[int, VerdictEntry] = {}

    def __len__(self) -> int:
        """Does:    counts the entries the ledger opened.
        When:    `len(ledger)`, in tests that check one entry per indexed node.
        Expects: nothing.
        Returns: the number of entries, generic ones included.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return len(self._entries_by_nid)

    def open_entry(self, indexed_node: IndexedNode) -> VerdictEntry:
        """Does:    opens the entry for one indexed node, owing everything its kind declares.
        When:    open_verdict_ledger, once per node the index reached; tests.
        Expects: indexed_node: a node index entry whose node carries a `nid`.
        Returns: the new VerdictEntry, with its file, origin and instance/generic flags set.
        Mutates: self: adds the entry under the node's nid.
        Fails:   never.
        Errors:  CompilerInvariantError when the node was already opened: a compiler bug (two walks
                 or two pipeline runs writing to one ledger), never a user error.

        A node is judged once: opening it a second time would let two verdicts disagree about it, so
        it is refused.
        """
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
        """Does:    tells whether the ledger opened an entry for `node`.
        When:    a rule whose walk also reaches nodes outside the index (a dependency's, a
                 synthesized copy) asks before vouching: cxx_restriction, union, move_rhs,
                 method_sig, module_checks; proof.vouch_module_rule.
        Expects: node: any object; one without a `nid` is simply not found.
        Returns: True when an entry is keyed by the node's nid.
        Mutates: nothing.
        Fails:   returns False for a node outside the index: it owes nothing here, and its indexed
                 original, if any, stays owed until a walk reaches it.
        Errors:  never.
        """
        return getattr(node, "nid", None) in self._entries_by_nid

    def entry_of(self, node: Any) -> VerdictEntry:
        """Does:    looks up the entry opened for `node`.
        When:    discharge; rules that read what a node still owes (union, move_rhs, oop,
                 reference_init, module_checks, cxx_restriction, method_sig); tests.
        Expects: node: an AST node carrying a `nid`.
        Returns: its VerdictEntry.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError when the ledger never opened the node: a compiler bug (a
                 rule vouching for a copy would leave the indexed original unproven), never a user
                 error.
        """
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
        """Does:    records that `rule` proved `obligation` for `node`.
        When:    proof.vouch, from a rule's positive branch; tests.
        Expects: node: a node the ledger opened. obligation: an Obligation the node owes. rule: the
                 proving rule's name.
        Returns: nothing.
        Mutates: the node's entry: moves the obligation from `outstanding` to `discharged_by`.
        Fails:   does nothing when the obligation is already proven: the first rule's verdict
                 stands.
        Errors:  CompilerInvariantError, a compiler bug and never a user error, when the node was
                 never opened, when the obligation is UNDECLARED_KIND, or when the node does not owe
                 it.
        """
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
        """Does:    iterates every entry.
        When:    tests and tests/no_duplication.py.
        Expects: nothing.
        Returns: an iterator over the entries in source order, generic ones included.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return iter(self._entries_by_nid.values())

    def nodes_with_outstanding_obligations(self) -> list[VerdictEntry]:
        """Does:    lists the concrete entries that still owe something.
        When:    tests today; the nodes a located error will name once the build is gated on the
                 ledger.
        Expects: nothing.
        Returns: the unproven entries outside a generic body, in source order; empty when none.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return [
            entry
            for entry in self._entries_by_nid.values()
            if not entry.is_proven and not entry.inside_generic
        ]

    def is_fully_discharged(self) -> bool:
        """Does:    tells whether no place has a finding.
        When:    tests.
        Expects: nothing.
        Returns: True when every node proved what it owes, a template's generic through all of its
                 instances.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return not self.findings()

    def places(self, include_generic: bool = False) -> dict[int, list[VerdictEntry]]:
        """Does:    groups the entries by origin: one group per place in the source, however many
                 copies judged it.
        When:    findings; census.census_lines, counting places.
        Expects: include_generic: True to group generic copies too, for a test that reads what a
                 generic body proved.
        Returns: origin nid -> its entries, in source order of each group's first entry; a place
                 written only in a generic body with no instance is no place by default.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        groups: dict[int, list[VerdictEntry]] = {}
        for entry in self._entries_by_nid.values():
            if entry.inside_generic and not include_generic:
                continue
            groups.setdefault(entry.origin, []).append(entry)
        return groups

    def findings(self, include_generic: bool = False) -> list[Finding]:
        """Does:    lists every concrete place still owing something, once each, with the template
                 rules applied.
        When:    census.census_lines and is_fully_discharged; tests.
        Expects: include_generic: True to also judge generic bodies on their own proofs, credited by
                 their instances (tests only).
        Returns: one Finding per place still owing something; empty when all are proven.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        findings = []
        for copies in self.places(include_generic).values():
            finding = _finding_for_place(copies)
            if finding is not None:
                findings.append(finding)
        return findings


def open_verdict_ledger(node_index: NodeIndex) -> VerdictLedger:
    """Does:    builds a ledger with one entry, owing everything, for every node the index reached.
    When:    the pipeline's `verdict_ledger` prepare (pipeline_definition._open_verdict_ledger);
             tests.
    Expects: node_index: the program's NodeIndex.
    Returns: the new VerdictLedger, its entries in the index's source order.
    Mutates: nothing outside the new ledger.
    Fails:   never.
    Errors:  none of its own; open_entry's CompilerInvariantError propagates if the index lists a
             node twice.
    """
    ledger = VerdictLedger()
    # The index lists nodes in source order, so the ledger, and any report read
    # from it, does too.
    for indexed_node in node_index.entries:
        ledger.open_entry(indexed_node)
    return ledger


def _finding_for_place(copies: list[VerdictEntry]) -> Finding | None:
    """Does:    builds the finding for one place from every entry that judged a copy of it.
    When:    VerdictLedger.findings, once per place.
    Expects: copies: the place's entries, non-empty.
    Returns: a Finding naming the obligations still owed, the generic's first, then any an instance
             alone still owes; None when the place proved everything. A generic's obligation is
             credited when every instance proved it.
    Mutates: nothing.
    Fails:   returns None for a fully proven place.
    Errors:  never.

    The place is reported at the copy that is not an instance — the template's generic, or the only
    node of an ordinary place — and at the first instance when the template belongs to another
    module and has no generic here. Every copy sits on the template's line, since a copy keeps its
    node's position.
    """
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
    """Does:    formats a node's position as `file:line:column`.
    When:    the CompilerInvariantError messages of open_entry, entry_of and discharge.
    Expects: source_file: the file, or "". node: the AST node.
    Returns: the text; `<unknown file>` stands in for an empty file.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    line, column, _end_line, _end_column = span_of(node)
    return f"{source_file or '<unknown file>'}:{line}:{column}"
