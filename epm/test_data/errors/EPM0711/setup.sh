#!/usr/bin/env bash
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A path over ustar's 255 bytes: three 91-byte folders and a 99-byte file.
d=long
for i in 1 2 3; do d="$d/$(printf 'd%.0s' $(seq 1 90))$i"; done
mkdir -p "$d"
echo x > "$d/$(printf 'f%.0s' $(seq 1 99))"
