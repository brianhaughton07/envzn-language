#!/usr/bin/env bash
# A removal that fails is reported, never counted: `epm clean` on a module whose build/ is
# read-only counts nothing it could not remove, names the file on stderr and exits 1, and the
# same clean succeeds once the folder is writable; `epm clean --cache` on a cache it cannot
# remove exits 1, naming it, and never prints it as removed. `epm init` refuses a bad module name (exit 2) before it
# creates anything, so no folder is left behind; a good name still makes one.
# Usage: run.sh <epm>   (from epm/)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="$(cd "$(dirname "${1:?usage: run.sh <epm>}")" && pwd)/$(basename "$1")"
s="$(cd "$(mktemp -d)" && pwd -P)"
trap 'chmod -R u+rwx "$s" 2>/dev/null; rm -rf "$s"' EXIT
failures=0
check() { if [ "$2" = "$3" ]; then echo "  ok   $1"; else echo "  FAIL $1 (got '$2', want '$3')"; failures=$((failures + 1)); fi; }

echo "# clean: a file it cannot remove is reported and not counted"
mkdir -p "$s/mod/build"
printf '{ "name": "mod", "version": "1.0.0", "target": "executable", "dependencies": [] }\n' > "$s/mod/mod.json"
touch "$s/mod/build/mod.o"
chmod a-w "$s/mod/build"
out="$("$epm" clean "$s/mod" 2>&1)"; code=$?
check "read-only: exit 1" "$code" "1"
check "read-only: counts nothing" "$(printf '%s\n' "$out" | grep -c ': 0 artifact(s)$')" "1"
check "read-only: reports EPM0415" "$(printf '%s\n' "$out" | grep -c '^error \[EPM0415\]')" "1"
check "read-only: names the file" "$(printf '%s\n' "$out" | grep -c "^  in $s/mod/build/mod.o$")" "1"
check "read-only: the file is still there" "$([ -e "$s/mod/build/mod.o" ] && echo yes)" "yes"
chmod u+w "$s/mod/build"
out="$("$epm" clean "$s/mod" 2>&1)"; code=$?
check "writable: exit 0" "$code" "0"
check "writable: counts the file" "$(printf '%s\n' "$out" | grep -c ': 1 artifact(s)$')" "1"
check "writable: the file is gone" "$([ -e "$s/mod/build/mod.o" ] && echo yes || echo no)" "no"

echo "# clean --cache: a cache it cannot remove is reported, never printed as removed (gh #679)"
mkdir -p "$s/proj/cache/pkg@v1.0.0"
touch "$s/proj/cache/pkg@v1.0.0/pkg.json"
printf 'cache_dir = ./cache\n' > "$s/proj/.epmrc"
chmod a-w "$s/proj/cache/pkg@v1.0.0"
out="$(cd "$s/proj" && "$epm" clean --cache 2>&1)"; code=$?
check "cache read-only: exit 1" "$code" "1"
check "cache read-only: not reported as removed" "$(printf '%s\n' "$out" | grep -c 'cache: ./cache$')" "0"
check "cache read-only: reports EPM0415" "$(printf '%s\n' "$out" | grep -c '^error \[EPM0415\]')" "1"
check "cache read-only: names the cache" "$(printf '%s\n' "$out" | grep -c "^  in cache$")" "1"
chmod u+w "$s/proj/cache/pkg@v1.0.0"
out="$(cd "$s/proj" && "$epm" clean --cache 2>&1)"; code=$?
check "cache writable: exit 0, removed" "$code:$([ -e "$s/proj/cache" ] && echo yes || echo no)" "0:no"

echo "# init: a bad name leaves nothing behind"
out="$(cd "$s" && "$epm" init bad-name 2>&1)"; code=$?
check "bad name: exit 2" "$code" "2"
check "bad name: reports EPM0116" "$(printf '%s\n' "$out" | grep -c '^error \[EPM0116\]')" "1"
check "bad name: says why" "$(printf '%s\n' "$out" | grep -c "^  'bad-name' — a module name starts with a letter and holds only letters, digits and _$")" "1"
check "bad name: no folder" "$([ -e "$s/bad-name" ] && echo yes || echo no)" "no"
(cd "$s" && "$epm" init good_name > /dev/null 2>&1); code=$?
check "good name: exit 0, manifest made" "$code:$([ -f "$s/good_name/good_name.json" ] && echo yes)" "0:yes"

if [ "$failures" -ne 0 ]; then echo "removals: $failures check(s) FAILED"; exit 1; fi
echo "removals: all checks passed"
