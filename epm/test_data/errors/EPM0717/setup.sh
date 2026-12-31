#!/usr/bin/env bash
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# c_catalog.py must sit beside evbuild.py; the broken tool needs its mode.
ln -s "$ROOT/epm/tools/c_catalog.py" tools/c_catalog.py
chmod +x tools/broken-tool
ln -s broken-tool tools/strip
