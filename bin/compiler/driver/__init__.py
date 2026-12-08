# compiler/driver/__init__.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The top-level compiler driver: runs the stages in order and owns what no
single stage owns (the E9039 catch-all, the `.evir` sidecar write)."""
