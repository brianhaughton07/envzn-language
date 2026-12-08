# compiler/cxx_emit/emit_entry.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""No emit entry points remain here: no production caller is left. Entry paths lower
through `driver/lowering_sequence.lower_and_verify` and render through
`cxx_emit/driver.emit_module`.

The generic catch-all this file once held — any exception escaping IR construction or
emit becomes the located diagnostic **E9039**, never a raw Python traceback — lives in
`driver/stage_guard.py`. A genuine CES diagnostic (RecoverableError) raised upstream passes
through untouched.
"""
