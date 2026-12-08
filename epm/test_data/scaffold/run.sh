#!/usr/bin/env bash
# What `epm new` and `epm init` scaffold: the standard module and nothing tool-specific. No
# CLAUDE.md: a developer may use no AI assistant at all (Brian, 2026-11-23; reverses
# epm-upgrade-design D12).
# Usage: run.sh <epm>   (from epm/)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="$(cd "$(dirname "${1:?usage: run.sh <epm>}")" && pwd)/$(basename "$1")"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
failures=0
check() { if [ "$2" = "$3" ]; then echo "  ok   $1"; else echo "  FAIL $1 (got '$2', want '$3')"; failures=$((failures + 1)); fi; }

echo "# epm new"
( cd "$scratch" && "$epm" new probe > /dev/null 2>&1 ); code=$?
check "exit 0" "$code" "0"
check "no CLAUDE.md, anywhere" "$(find "$scratch/probe" -iname 'CLAUDE.md' | wc -l | tr -d ' ')" "0"
check "the manifest and README are still there" "$( [ -f "$scratch/probe/probe.json" ] && [ -f "$scratch/probe/README.md" ] && echo yes || echo no)" "yes"

echo "# epm init"
mkdir -p "$scratch/here"
( cd "$scratch/here" && "$epm" init --library > /dev/null 2>&1 ); code=$?
check "exit 0" "$code" "0"
check "no CLAUDE.md, anywhere" "$(find "$scratch/here" -iname 'CLAUDE.md' | wc -l | tr -d ' ')" "0"
check "the README is still there" "$( [ -f "$scratch/here/README.md" ] && echo yes || echo no)" "yes"

if [ "$failures" -ne 0 ]; then echo "scaffold: $failures check(s) FAILED"; exit 1; fi
echo "scaffold: all checks passed"
