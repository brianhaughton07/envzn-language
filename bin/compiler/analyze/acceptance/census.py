# compiler/analyze/acceptance/census.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The acceptance census: how far a program is from proving itself.

After every check has run, the census counts what the verdict ledger still holds
outstanding — per node kind and obligation — and how many nodes are proven. It
is an instrument (Phase 7 of 11, step 19): it changes nothing, reports no
diagnostic, and fails no build. Phase 9 of 11 drives the count over the corpus
to zero; Phase 10 of 11 makes a nonzero count a build failure.

It counts PLACES, not copies (step 20): a template's generic and every instance
of it are one place, judged by the ledger's `findings()`, so adding an instance
doubles no count.

It prints only under `EV_ACCEPTANCE_CENSUS=1`, so a normal build is unchanged.
Each line starts with `EV_ACCEPTANCE` and names the module, so a harness can
collect the lines from many builds and add them up
(`run_acceptance_census.sh`, `tests/acceptance_census_summary.py`):

    EV_ACCEPTANCE <module> nodes <places> proven <proven places>
    EV_ACCEPTANCE <module> outstanding <node kind> <obligation> <count>
"""

from __future__ import annotations

from collections import Counter
import os
from typing import Any

from compiler.analyze.acceptance.verdict_ledger import VerdictLedger

# The switch: set to any non-empty value to print the census at the end of
# every analyzer pipeline run.
CENSUS_ENVIRONMENT_VARIABLE = "EV_ACCEPTANCE_CENSUS"

# The prefix every census line carries, so a harness finds them among a build's
# other output with one match.
CENSUS_LINE_PREFIX = "EV_ACCEPTANCE"


def census_lines(ledger: VerdictLedger, module_name: str) -> list[str]:
    """Does:    renders the census of one ledger as printable lines, in a fixed order.
    When:    record_acceptance_census; tests/test_acceptance_census.py.
    Expects: ledger: the run's VerdictLedger. module_name: the module's name, or "" for an unnamed
             single file.
    Returns: first `EV_ACCEPTANCE <module> nodes <places> proven <proven>`, then one `outstanding
             <kind> <obligation> <count>` line per pair still owed, sorted; an empty module name
             prints as `-`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The first line counts the places the ledger judged (one per node of the source, however many
    copies of it were analyzed) and the proven ones. The rest are sorted, so two builds of the same
    program print the same text and a diff between two runs shows only what moved.
    """
    # A module name may be empty (an unnamed single file); a placeholder keeps
    # every line's fields in the same positions.
    module = module_name or "-"
    findings = ledger.findings()
    outstanding: Counter[tuple[str, str]] = Counter()
    for finding in findings:
        for obligation_name in finding.obligation_names:
            outstanding[(finding.entry.kind, obligation_name)] += 1
    places = len(ledger.places())
    # A place with no finding has proven everything it owes.
    proven_places = places - len(findings)
    lines = [f"{CENSUS_LINE_PREFIX} {module} nodes {places} proven {proven_places}"]
    for (kind, obligation_name), count in sorted(outstanding.items()):
        lines.append(f"{CENSUS_LINE_PREFIX} {module} outstanding {kind} {obligation_name} {count}")
    return lines


def record_acceptance_census(program: Any, analysis_context: Any) -> None:
    """Does:    prints the census when EV_ACCEPTANCE_CENSUS is set: the `acceptance_census`
             instrument.
    When:    the analyzer pipeline's `acceptance_census` pass (pipeline_definition), after every
             check; tests.
    Expects: program: unused; the program itself is not consulted. analysis_context: carrying the
             `verdict_ledger` the prepare opened for this run, and `module_name`.
    Returns: nothing.
    Mutates: stdout: one line per census entry.
    Fails:   does nothing when the switch is unset, the normal build.
    Errors:  never.
    """
    # Off by default: a normal build prints nothing and does no counting.
    if not os.environ.get(CENSUS_ENVIRONMENT_VARIABLE):
        return
    for line in census_lines(analysis_context.verdict_ledger, analysis_context.module_name):
        print(line)
