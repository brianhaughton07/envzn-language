#!/usr/bin/env bash
# The receipt (P1b step 1b.8, design §4, §17.1, §19, R3): what `epm package` writes beside each
# artifact and `epm publish` will read. `epm selftest receipt <in> <out>` reads one and writes it
# back, so a byte-equal round trip of the canonical fixture proves the writer and the reader.
# Usage: run.sh <epm>   (from epm/)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="${1:?usage: run.sh <epm>}"
here="test_data/receipt"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
failures=0
check() { if [ "$2" = "$3" ]; then echo "  ok   $1"; else echo "  FAIL $1 (got '$2', want '$3')"; failures=$((failures + 1)); fi; }

echo "# a receipt survives a read and a write unchanged"
"$epm" selftest receipt "$here/hello.receipt.json" "$scratch/out.json" > /dev/null 2>&1; code=$?
check "exit 0" "$code" "0"
check "byte-equal" "$(cmp -s "$here/hello.receipt.json" "$scratch/out.json" && echo yes || echo no)" "yes"
check "it is JSON, with the types publish reads" "$(python3 -I -c '
import json, sys
r = json.load(open(sys.argv[1]))
ok = (r["schema"] == 1 and r["dirty"] is False and isinstance(r["sourceDateEpoch"], int)
      and r["artifacts"][0]["size"] == 4182311 and r["runtime"]["glibc"] is None
      and r["binaries"][1] == "bin/he\"llo\\x" and r["signing"]["identity"] is None)
print("yes" if ok else "no")' "$scratch/out.json" 2>&1)" "yes"

echo "# what is not a receipt is refused, exit 1"
refuse() {
  printf '%s' "$2" > "$scratch/bad.json"
  out="$("$epm" selftest receipt "$scratch/bad.json" "$scratch/never.json" 2>&1)"; code=$?
  check "$1: exit 1" "$code" "1"
  check "$1: reports EPM0725" "$(printf '%s' "$out" | grep -c "^error \[EPM0725\]")" "1"
  check "$1: says '$3'" "$(printf '%s' "$out" | grep -c "$3")" "1"
  check "$1: writes nothing" "$([ -e "$scratch/never.json" ] && echo wrote || echo nothing)" "nothing"
}
refuse "another schema" '{ "schema": 2, "name": "h", "version": "1", "target": "t" }' "^  schema 2, not 1$"
refuse "no target" '{ "schema": 1, "name": "h", "version": "1" }' '^  "target" is missing$'
refuse "not an object" '[1, 2]' "^  not a JSON object$"

if [ "$failures" -ne 0 ]; then echo "receipt: $failures check(s) FAILED"; exit 1; fi
echo "receipt: all checks passed"
