#!/usr/bin/env bash
# A write epm cannot make is reported, never dropped: `.epmrc`, `epm.lock` and the manifest each
# come back as a failure naming the file (exit 1), and `epm install` fails when it cannot write
# epm.lock. A write that can be made still succeeds (exit 0), so the check can fail both ways.
# Usage: run.sh <epm>   (from epm/)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="${1:?usage: run.sh <epm>}"
scratch="$(mktemp -d)"
trap 'chmod -R u+rwx "$scratch" 2>/dev/null; rm -rf "$scratch"' EXIT
failures=0
check() { if [ "$2" = "$3" ]; then echo "  ok   $1"; else echo "  FAIL $1 (got '$2', want '$3')"; failures=$((failures + 1)); fi; }

cat > "$scratch/in.lock" <<'LOCK'
{
  "version": 1,
  "packages": [
    { "name": "widget", "version": "1.2.0", "source": { "path": "lib/widget" }, "approvedFlags": [] }
  ]
}
LOCK
missing="$scratch/no-such-folder"

# write <check> <input>: the check writes to a folder that does not exist, then to one that does.
write() {
  out="$("$epm" selftest "$1" "$2" "$missing/out" 2>&1)"; code=$?
  check "$1: unwritable: exit 1" "$code" "1"
  check "$1: unwritable: reports EPM0207" "$(printf '%s' "$out" | grep -c "^error \[EPM0207\]")" "1"
  check "$1: unwritable: names the file" "$(printf '%s' "$out" | grep -c "^  in .*/no-such-folder/out$")" "1"
  "$epm" selftest "$1" "$2" "$scratch/$1.out" > /dev/null 2>&1; code=$?
  check "$1: writable: exit 0, file written" "$code:$([ -s "$scratch/$1.out" ] && echo yes)" "0:yes"
}

echo "# each writer returns its status"
write lockfile "$scratch/in.lock"
write config test_data/sample_config.epmrc
write manifest test_data/sample_deps.json

echo "# install fails when epm.lock cannot be written"
mkdir -p "$scratch/mod"
printf '{ "name": "mod", "version": "0.1.0", "target": "executable", "dependencies": [] }\n' > "$scratch/mod/mod.json"
chmod 0555 "$scratch/mod"
out="$("$epm" install "$scratch/mod" 2>&1)"; code=$?
check "read-only folder: exit 1" "$code" "1"
check "read-only folder: reports EPM0207" "$(printf '%s' "$out" | grep -c "^error \[EPM0207\]")" "1"
check "read-only folder: names epm.lock" "$(printf '%s' "$out" | grep -c "^  in .*/mod/epm.lock$")" "1"
chmod 0755 "$scratch/mod"
"$epm" install "$scratch/mod" > /dev/null 2>&1; code=$?
check "writable folder: exit 0, epm.lock written" "$code:$([ -s "$scratch/mod/epm.lock" ] && echo yes)" "0:yes"

if [ "$failures" -ne 0 ]; then echo "writes: $failures check(s) FAILED"; exit 1; fi
echo "writes: all checks passed"
