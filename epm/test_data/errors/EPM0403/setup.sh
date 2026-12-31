#!/usr/bin/env bash
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# lib/ is gitignored, so the stand-in toolchain's staged files are made here.
mkdir -p tc/lib
touch tc/lib/libENVZN.dylib tc/lib/ENVZN.headers tc/lib/ENVZN.evir
printf 'ENVZN\nkdep\n' > tc/lib/toolchain.list
chmod +x tc/fakecc
touch -t 202001010000 tc/lib/libkdep.dylib
