#!/usr/bin/env bash
# WS1 word-resolution check (design §20.2): runs `epm selftest build-words` over
# this fixture and diffs against expected.txt. Usage: run.sh <epm>   (from epm/)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="${1:?usage: run.sh <epm>}"
here="test_data/build_words"
{
  echo "# epm selftest build-words $here ./alpha one/ ../x test tests alpha beta envzn one nosuch foo.ev"
  "$epm" selftest build-words "$here" ./alpha one/ ../x test tests alpha beta envzn one nosuch foo.ev
  echo "# epm selftest build-words $here/one alpha beta"
  "$epm" selftest build-words "$here/one" alpha beta
} | diff -u "$here/expected.txt" - && echo "build-words: all checks passed"
