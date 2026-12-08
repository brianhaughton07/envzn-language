#!/usr/bin/env bash
# `epm selftest` explains itself: bare, or with an unknown check, it lists every check with the
# words it takes (exit 2); a known check called without its words prints its own usage (exit 2),
# never "unknown check". The two that take no words run.
# Usage: run.sh <epm>   (from epm/)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="${1:?usage: run.sh <epm>}"
failures=0
check() { if [ "$2" = "$3" ]; then echo "  ok   $1"; else echo "  FAIL $1 (got '$2', want '$3')"; failures=$((failures + 1)); fi; }
checks="semver build-words json manifest lockfile config fetcher download resolver graph external-deps tar package-toolchain link-command runtime-check sign receipt sbom package-block"

echo "# bare, and unknown: the list, with what each check takes"
out="$("$epm" selftest 2>&1)"; code=$?
check "bare: exit 2" "$code" "2"
check "bare: one usage line per check" "$(printf '%s\n' "$out" | grep -c '^  epm selftest ')" "19"
check "bare: says what tar takes" "$(printf '%s\n' "$out" | grep -c '^  epm selftest tar <dir> <out.tar.gz>$')" "1"
out="$("$epm" selftest nosuch 2>&1)"; code=$?
check "unknown: exit 2" "$code" "2"
check "unknown: names it" "$(printf '%s\n' "$out" | grep -c "unknown check 'nosuch'")" "1"
check "unknown: lists the checks too" "$(printf '%s\n' "$out" | grep -c '^  epm selftest ')" "19"

echo "# each check without its words: its own usage, never 'unknown check'"
for c in $checks; do
  [ "$c" = semver ] || [ "$c" = package-toolchain ] && continue
  out="$("$epm" selftest "$c" 2>&1)"; code=$?
  check "$c: exit 2, its usage" "$code:$(printf '%s\n' "$out" | grep -c "^epm selftest $c: usage: epm selftest $c ")" "2:1"
done

echo "# the two that take no words run"
"$epm" selftest semver > /dev/null 2>&1; check "semver: exit 0" "$?" "0"
"$epm" selftest package-toolchain > /dev/null 2>&1; check "package-toolchain: exit 0" "$?" "0"

if [ "$failures" -ne 0 ]; then echo "selftest: $failures check(s) FAILED"; exit 1; fi
echo "selftest: all checks passed"
