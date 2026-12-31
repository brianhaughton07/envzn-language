#!/usr/bin/env bash
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# The plan names absolute paths, so it is written here.
mkdir -p stepfail/build
printf 'this is not C++\n' > stepfail/build/stepfail.cpp
b="$CASE/stepfail/build"
printf '{ "schema": 1, "module": "stepfail", "target": "executable", "output": "%s/stepfail",\n  "units": [ { "src": "%s/stepfail.cpp", "lang": "cxx", "obj": "%s/stepfail.o" } ] }\n' "$b" "$b" "$b" > stepfail/build/module_plan.json
