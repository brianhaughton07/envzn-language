# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/type_resolution.py — MOVED to compiler/common/type_resolution.py
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# DEAD-CANDIDATE 2026-12-03 — the whole module: the resolver lives in common/type_resolution.py,
# and nothing imports this re-export any more (the tests read common/). Remove after a clean
# full run:
# from __future__ import annotations
#
# from compiler.common.type_resolution import *  # noqa: F401,F403
# from compiler.common.type_resolution import (  # noqa: F401
#     _build_type_universe,
#     _iterator_interfaces,
#     _bare_type_name,
#     _instance_parents,
#     resolve_typeref,
#     sidecar_class_infos,
# )
