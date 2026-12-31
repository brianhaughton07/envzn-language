#!/usr/bin/env bash
# `epm selftest` explains itself: bare, it lists every check with the words it takes (exit 2,
# EPM0112); an unknown check is EPM0113, naming it (exit 2); a known check called without its
# words prints its own usage (exit 2, EPM0114), never "unknown check". The six that take no words run.
# Usage: run.sh <epm>   (from epm/)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="${1:?usage: run.sh <epm>}"
failures=0
check() { if [ "$2" = "$3" ]; then echo "  ok   $1"; else echo "  FAIL $1 (got '$2', want '$3')"; failures=$((failures + 1)); fi; }
checks="semver link-header update-check linked-libraries build-words json manifest lockfile config fetcher download resolver graph external-deps tar package-toolchain toolchain-load link-command runtime-check sign receipt sbom package-block catalog"

echo "# bare: the list, with what each check takes; unknown: named"
out="$("$epm" selftest 2>&1)"; code=$?
check "bare: exit 2" "$code" "2"
check "bare: one usage line per check" "$(printf '%s\n' "$out" | grep -c '^  epm selftest ')" "24"
check "bare: says what tar takes" "$(printf '%s\n' "$out" | grep -c '^  epm selftest tar <dir> <out.tar.gz>$')" "1"
out="$("$epm" selftest nosuch 2>&1)"; code=$?
check "unknown: exit 2" "$code" "2"
check "unknown: reports EPM0113" "$(printf '%s\n' "$out" | grep -c '^error \[EPM0113\]')" "1"
check "unknown: names it" "$(printf '%s\n' "$out" | grep -c "^  'nosuch'$")" "1"
# EPM0113 suggests the closest check instead of listing them (design Appendix B); bare `epm selftest` lists them.
check "unknown: does not list the checks" "$(printf '%s\n' "$out" | grep -c '^  epm selftest ')" "0"

echo "# each check without its words: its own usage, never 'unknown check'"
for c in $checks; do
  [ "$c" = semver ] || [ "$c" = link-header ] || [ "$c" = update-check ] || [ "$c" = linked-libraries ] || [ "$c" = package-toolchain ] || [ "$c" = toolchain-load ] && continue
  out="$("$epm" selftest "$c" 2>&1)"; code=$?
  check "$c: exit 2, EPM0114, its usage" "$code:$(printf '%s\n' "$out" | grep -c '^error \[EPM0114\]'):$(printf '%s\n' "$out" | grep -c "^  usage: epm selftest $c ")" "2:1:1"
done

echo "# the six that take no words run"
"$epm" selftest semver > /dev/null 2>&1; check "semver: exit 0" "$?" "0"
"$epm" selftest link-header > /dev/null 2>&1; check "link-header: exit 0" "$?" "0"
"$epm" selftest update-check > /dev/null 2>&1; check "update-check: exit 0" "$?" "0"
"$epm" selftest linked-libraries > /dev/null 2>&1; check "linked-libraries: exit 0" "$?" "0"
"$epm" selftest package-toolchain > /dev/null 2>&1; check "package-toolchain: exit 0" "$?" "0"
"$epm" selftest toolchain-load > /dev/null 2>&1; check "toolchain-load: exit 0" "$?" "0"

if [ "$failures" -ne 0 ]; then echo "selftest: $failures check(s) FAILED"; exit 1; fi
echo "selftest: all checks passed"
