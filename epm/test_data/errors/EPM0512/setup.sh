#!/usr/bin/env bash
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A built program that links a library, which is then removed.
mkdir -p m0512/build m0512/lib
cc -dynamiclib m0512/gone.c -o "$CASE/m0512/lib/libgone.dylib" -install_name "$CASE/m0512/lib/libgone.dylib"
cc m0512/main.c -L m0512/lib -lgone -o m0512/build/m0512
printf '{ "schema": 1, "module": "m0512", "target": "executable", "output": "%s/m0512/build/m0512", "units": [] }\n' "$CASE" > m0512/build/module_plan.json
rm m0512/lib/libgone.dylib
