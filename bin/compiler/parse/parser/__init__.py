# ────────────────────────────────────────────────────────────────────────────
# compiler.parse.parser — the Parser, split into a package (was a single
# 7,603-line module). Public surface unchanged: `Parser`, `parse` and
# `_file_rule` (parse/driver.py imports `parse`; kernel_glue imports `Parser`).
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from .shell import Parser, parse
from .support import _file_rule  # noqa: F401

__all__ = ["Parser", "parse", "_file_rule"]
