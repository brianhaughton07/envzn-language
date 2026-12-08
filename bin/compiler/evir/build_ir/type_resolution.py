# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/type_resolution.py — MOVED to compiler/common/type_resolution.py
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# DEAD-CANDIDATE 2026-10-26 — Phase 8 of 11, step 1 moved the resolver to `common/`
# so the analyzer can resolve without importing a later stage. Every importer in
# `build_ir` now reads it from there (tests/test_type_resolution_home.py); this module
# only re-exports the same objects for any reader outside the tree. Remove after a
# clean full-suite run.
#
from __future__ import annotations

from compiler.common.type_resolution import *  # noqa: F401,F403
from compiler.common.type_resolution import (  # noqa: F401
    _build_type_universe,
    _iterator_interfaces,
    _bare_type_name,
    _instance_parents,
    resolve_typeref,
    sidecar_class_infos,
)
