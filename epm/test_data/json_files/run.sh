#!/usr/bin/env bash
# epm reads and writes JSON through the Json module (json-codec design §3, §8, Phase 3b; gh #701).
# Reading: a decimal, é as a literal and as é, a surrogate pair and \b / \f read correctly;
# a raw control byte in a string, a trailing comma and an unclosed document are refused, naming the
# line and column. Writing: a pretty manifest, lock file, receipt and SBOM each come back byte for
# byte, and a manifest write keeps a member epm does not know, in its place.
# The transcript of `epm selftest json` is diffed against expected.txt; the rest are checks.
# Usage: run.sh <epm>   (from epm/)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="$(cd "$(dirname "${1:?usage: run.sh <epm>}")" && pwd)/$(basename "$1")"
here="test_data/json_files"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
failures=0
check() { if [ "$2" = "$3" ]; then echo "  ok   $1"; else echo "  FAIL $1 (got '$2', want '$3')"; failures=$((failures + 1)); fi; }

# A raw control byte (U+0001) inside a string: made here, so no committed file holds one.
printf '{\n  "bell": "a\001b"\n}\n' > "$scratch/raw_control.json"

echo "# what epm selftest json reads, and what it refuses"
{
  for f in decimal accent surrogate controls trailing_comma unclosed; do
    echo "## $f.json"
    "$epm" selftest json "$here/$f.json" 2>&1; echo "exit=$?"
  done
  # Read from inside the scratch folder: the message names the file as given, and the
  # temporary folder's name changes every run.
  echo "## raw_control.json"
  (cd "$scratch" && "$epm" selftest json raw_control.json 2>&1); echo "exit=$?"
} > "$scratch/transcript.txt"
if diff -u "$here/expected.txt" "$scratch/transcript.txt"; then echo "  ok   the transcript is expected.txt"
else echo "  FAIL the transcript is not expected.txt"; failures=$((failures + 1)); fi

same() { cmp -s "$1" "$2" && echo yes || echo no; }

echo "# each pretty file reads and writes back byte for byte"
for f in "$here/manifest_written.json" "$here/epm.lock" test_data/receipt/hello.receipt.json test_data/sbom/expected.cdx.json; do
  "$epm" selftest json "$f" > "$scratch/out.json" 2>&1
  check "selftest json: $f" "$(same "$f" "$scratch/out.json")" "yes"
done
"$epm" selftest manifest "$here/manifest_written.json" "$scratch/m.json" > /dev/null 2>&1
check "selftest manifest: the manifest" "$(same "$here/manifest_written.json" "$scratch/m.json")" "yes"
"$epm" selftest lockfile "$here/epm.lock" "$scratch/l.lock" > /dev/null 2>&1
check "selftest lockfile: the lock file" "$(same "$here/epm.lock" "$scratch/l.lock")" "yes"
"$epm" selftest receipt test_data/receipt/hello.receipt.json "$scratch/r.json" > /dev/null 2>&1
check "selftest receipt: the receipt" "$(same test_data/receipt/hello.receipt.json "$scratch/r.json")" "yes"

echo "# a manifest write (the epm add / epm remove path) keeps what epm does not know"
"$epm" selftest manifest "$here/manifest.json" "$scratch/w.json" > /dev/null 2>&1; code=$?
check "exit 0" "$code" "0"
check "x-custom kept in place; only dependencies rewritten (a git dependency loses its path)" \
  "$(same "$here/manifest_written.json" "$scratch/w.json")" "yes"
check "every member but dependencies is the same value, in the same order" "$(python3 -I -c '
import json, sys
a = json.load(open(sys.argv[1]), object_pairs_hook=list)
b = json.load(open(sys.argv[2]), object_pairs_hook=list)
keys = lambda d: [k for k, _ in d]
rest = lambda d: json.dumps([(k, v) for k, v in d if k != "dependencies"])
print("yes" if keys(a) == keys(b) and rest(a) == rest(b) else "no")' "$here/manifest.json" "$scratch/w.json" 2>&1)" "yes"
"$epm" selftest manifest "$here/nodeps.json" "$scratch/n.json" > /dev/null 2>&1
check "no dependencies member: one is appended at the end" "$(same "$here/nodeps_written.json" "$scratch/n.json")" "yes"

echo "# a malformed manifest or lock file is refused, naming the line and column, and nothing is written"
"$epm" selftest manifest "$here/unclosed.json" "$scratch/never.json" > "$scratch/err.txt" 2>&1; code=$?
check "manifest: exit 1" "$code" "1"
check "manifest: says where" "$(grep -c 'in .*unclosed.json, line 4, column 1' "$scratch/err.txt")" "1"
check "manifest: writes nothing" "$([ -e "$scratch/never.json" ] && echo wrote || echo nothing)" "nothing"
"$epm" selftest lockfile "$here/trailing_comma.json" "$scratch/never.lock" > "$scratch/err.txt" 2>&1; code=$?
check "lock file: exit 1" "$code" "1"
check "lock file: says where" "$(grep -c 'in .*trailing_comma.json, line 5, column 3' "$scratch/err.txt")" "1"
check "lock file: writes nothing" "$([ -e "$scratch/never.lock" ] && echo wrote || echo nothing)" "nothing"

if [ "$failures" -ne 0 ]; then echo "json_files: $failures check(s) FAILED"; exit 1; fi
echo "json_files: all checks passed"
