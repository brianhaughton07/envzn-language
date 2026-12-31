#!/usr/bin/env bash
# Cache lookup check: a remote dependency installed to cache/<name>@<tag> (the
# concrete tag its range resolved to) is found again by `epm selftest resolver`,
# by the tag epm.lock pins or, with no pin, the highest cached tag in range.
# Diffs against expected.txt. Usage: run.sh <epm>   (from epm/)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="${1:?usage: run.sh <epm>}"
here="test_data/resolver_cache"
env -u ENVZN_ROOT "$epm" selftest resolver "$here/deps.json" "$here/base" "$here/cache" \
  | diff -u "$here/expected.txt" - && echo "resolver-cache: all checks passed"
