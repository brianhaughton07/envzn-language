#!/usr/bin/env bash
# WS1 command-line checks (design §20.2, §22.7): exit codes and first lines for
# the workspace word, the ambiguity refusal and the removed options.
# Usage, from epm/:  test_data/build_words/cli.sh <epm>
# Builds nothing that is not already current, except under --live (below).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
fx="$(cd "$(dirname "$0")" && pwd)"
# A pre-WS1 epm reads `clean all` as "every member of envzn-workspace.json",
# found by walking UP from this fixture, and would clean the real workspace.
# Refuse any binary that lacks the WS1 selftest.
if ! "$epm" selftest build-words "$fx" x >/dev/null 2>&1; then
  echo "cli.sh: $epm predates WS1 (no 'selftest build-words'); refusing to run"; exit 2
fi
fails=0
# check <label> <want-exit> <grep-pattern-or-empty> <dir> <args…>
check() {
  local label="$1" want="$2" pat="$3" dir="$4"; shift 4
  local out code
  out="$(cd "$dir" && "$epm" "$@" 2>&1)"; code=$?
  if [ "$code" != "$want" ]; then
    echo "FAIL $label: exit $code, want $want"; echo "$out" | head -5 | sed 's/^/    /'; fails=$((fails+1)); return
  fi
  if [ -n "$pat" ] && ! grep -qE -- "$pat" <<<"$out"; then
    echo "FAIL $label: output lacks /$pat/"; echo "$out" | head -5 | sed 's/^/    /'; fails=$((fails+1)); return
  fi
  echo "ok   $label"
}
# check_absent <label> <pattern> <dir> <args…>: the pattern must NOT appear
check_absent() {
  local label="$1" pat="$2" dir="$3"; shift 3
  if (cd "$dir" && "$epm" "$@" 2>&1) | grep -qE -- "$pat"; then
    echo "FAIL $label: output has /$pat/"; fails=$((fails+1))
  else echo "ok   $label"; fi
}

# The removed options are unknown to the generated parser: exit 2.
check "build --all is unknown"          2 "unknown option '--all'"        "$fx" build --all
check "build --workspace is unknown"    2 "unknown option '--workspace'"  "$fx" build --workspace finance
check "clean --workspace is unknown"    2 "unknown option '--workspace'"  "$fx" clean beta --workspace beta
# Rule 3: a folder and a workspace of one name are refused before anything runs.
check "build alpha is ambiguous"        2 "^  'alpha' is the folder \./alpha and the workspace alpha-workspace\.json$" "$fx" build alpha
check_absent "ambiguity prints no [tool]" '\[tool' "$fx" build alpha
check "clean alpha is ambiguous"        2 "^  'alpha' is the folder \./alpha and the workspace alpha-workspace\.json$" "$fx" clean alpha
# ...while the folder spelling still reaches the module (rule 1).
check "clean ./alpha is the folder"     0 "\[clean  \] \./alpha: 0 artifact"  "$fx" clean ./alpha
# Rule 4: a workspace word cleans every member.
check "clean beta cleans its members"   0 "\[clean  \] one: 0 artifact"  "$fx" clean beta
# From inside a member, the walk up finds the workspace file.
check "clean beta from below"           0 "\[clean  \] one: 0 artifact"  "$fx/one" clean beta
# `clean all` is no longer a subject: no all-workspace.json and no ./all folder.
check "clean all is gone"               1 "^  'all' is not a folder$"   "$fx" clean all
# Rule 5 unchanged: a module word with no manifest is refused.
check "build nosuch is refused"         1 "nosuch"                       "$fx" build nosuch

if [ "${2:-}" = "--live" ]; then
  # Real workspaces; quick when the tree is current. Run from the repo root.
  root="$(cd "$fx/../../.." && pwd)"
  check "build envzn"                   0 "workspace envzn built — 7 modules" "$root" build envzn
  check "build envzn --jobs 4"          0 "workspace envzn built — 7 modules" "$root" build envzn --jobs 4
  check "build envzn from Json/"        0 "workspace envzn built — 7 modules" "$root/Json" build envzn
  check "build envzn Json: Json once"   0 "workspace envzn built — 7 modules" "$root" build envzn Json
  check "build Json still a module"     0 "\[current\] Json"             "$root" build Json
fi
[ "$fails" = 0 ] && echo "cli: all checks passed" || { echo "cli: $fails FAILED"; exit 1; }
