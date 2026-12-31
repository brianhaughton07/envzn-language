#!/usr/bin/env bash
# RuntimeCheck (P1b step 1b.6, design §10.1, ruling R1): every library an image links is
# shipped (in lib/), system (/usr/lib, a framework) or declared (this target's Homebrew prefix,
# opt/<formula>, the formula a runtimePackages entry names) — or the package is refused.
# Usage: run.sh <epm>   (from epm/)
#
# The fixtures are `otool -L` output as text, so the rules are checked without building
# anything; one live case runs otool on epm itself. The formulas and the prefix come from
# `evbuild package-config` on this machine, so the declared cases assume an arm64 Mac.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="${1:?usage: run.sh <epm>}"
here="test_data/runtime"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
shipped="libENVZN.dylib,libNetworking.dylib,libmlearn.dylib"

{
  for case in hello framework anaconda cellar prefix formula unshipped; do
    echo "# $case"
    "$epm" selftest runtime-check "$here/$case.otool" "$shipped"
    echo "exit=$?"
  done
  # A target with no Homebrew prefix declares nothing: /opt/<x>/… is not formula <x>.
  printf 'import json\nprint(json.dumps({"brewPrefix": "", "runtimeFormulas": {"anaconda3": "conda"}}))\n' > "$scratch/evbuild.py"
  echo "# no Homebrew prefix"
  EV_EVBUILD="$scratch/evbuild.py" "$epm" selftest runtime-check "$here/anaconda.otool" "$shipped"
  echo "exit=$?"
  echo "# live: epm itself"
  otool -L ../bin/epm > "$scratch/epm.otool"
  "$epm" selftest runtime-check "$scratch/epm.otool" "$shipped" > "$scratch/live.txt"
  echo "exit=$?"
  echo "declared: $(grep -c '^declared ' "$scratch/live.txt")"
  echo "refused or unknown: $(grep -vc '^\(shipped\|system\|declared\) ' "$scratch/live.txt")"
} 2>&1 | diff -u "$here/expected.txt" - && echo "runtime-check: all checks passed"
