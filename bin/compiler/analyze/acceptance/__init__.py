# compiler/analyze/acceptance/__init__.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Acceptance: what a program must PROVE before the analyzer lets it through.

The pessimistic verdict model (decision D6 of the compiler stage restructure)
presumes every input defective. Each node owes the obligations its kind
declares (`obligations`), and the verdict ledger (`verdict_ledger`) records,
node by node, which of them a rule has proven. Phase 7 of 11 lays this down
report-only; Phase 10 makes an unproven node fail the build.
"""
