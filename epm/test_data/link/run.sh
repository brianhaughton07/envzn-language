#!/usr/bin/env bash
# One link command (P1b step 1b.5): `epm build`, `epm plan` and the package relink all take
# their link argv from Builder.linkCommand, so they can never disagree. And `--dist` is gone:
# `epm package` replaces it (1b.12).
# Usage: run.sh <epm>   (from epm/; Regex must have been built once, so its plan exists)
#
# Regex is the subject because it links an external library (pcre2), so the external-linker
# flags are part of the argv being compared.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="${1:?usage: run.sh <epm>}"
regex="../Regex"
failures=0
check() { if [ "$2" = "$3" ]; then echo "  ok   $1"; else echo "  FAIL $1"; echo "       got:  $2"; echo "       want: $3"; failures=$((failures + 1)); fi; }

echo "# epm plan and the shared link command agree"
planned="$("$epm" plan "$regex" 2>&1 | grep -A1 '\[link' | tail -1 | sed 's/^    //')"
shared="$("$epm" selftest link-command "$regex" 2>&1 | tail -1)"   # its last line is the argv
check "plan's link line is linkCommand's" "$shared" "$planned"

echo "# a relocatable link carries only the relative rpath"
relocatable="$("$epm" selftest link-command "$regex" relocatable 2>&1 | tail -1)"
# The ordinary argv with each -Wl,-rpath,… it carries removed, then the package rpath appended.
want="$(printf '%s\n' "$shared" | tr ' ' '\n' | grep -v '^-Wl,-rpath,' | tr '\n' ' ' | sed 's/ $//') -Wl,-rpath,@loader_path/../lib"
check "every rpath the plan carries is left out, then @loader_path/../lib" "$relocatable" "$want"
abs="$(printf '%s\n' "$relocatable" | tr ' ' '\n' | grep -c '^-Wl,-rpath,/')"
check "no absolute rpath remains" "$abs" "0"

echo "# epm build still links through it"
"$epm" build "$regex" --force > /dev/null 2>&1; code=$?
check "epm build Regex --force exits 0" "$code" "0"

echo "# --dist is gone"
out="$("$epm" build --dist "$regex" 2>&1)"; code=$?
check "epm build --dist exits 2" "$code" "2"
check "as an unknown option" "$(printf '%s' "$out" | grep -c "unknown option '--dist'")" "1"
check "build --help no longer offers it" "$("$epm" build --help 2>&1 | grep -c -- '--dist')" "0"

if [ "$failures" -ne 0 ]; then echo "link: $failures check(s) FAILED"; exit 1; fi
echo "link: all checks passed"
