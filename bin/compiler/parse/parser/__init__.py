# ────────────────────────────────────────────────────────────────────────────
# compiler/parse/parser/__init__.py — the parser package's public surface
#
# Exports `Parser`, `parse` and `_file_rule`. parse/driver, driver/single_file
# and driver/mono_oracle import `parse`; driver/kernel_paths imports `Parser`.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ────────────────────────────────────────────────────────────────────────────
from .shell import Parser, parse
from .support import _file_rule  # noqa: F401

__all__ = ["Parser", "parse", "_file_rule"]
