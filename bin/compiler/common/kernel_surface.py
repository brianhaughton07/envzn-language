# compiler/common/kernel_surface.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""`KernelSurface` — what the staged kernel declares, as the analyzer asks for it.

The namespace checks need four facts about the kernel: every name it declares,
its namespace names, each namespace's members, and its top-level types. Reading
them means finding and parsing the staged `ENVZN.headers`, which is the driver's
job (`driver/kernel_paths.py`); the analyzer only asks the questions. So the
driver hands the analyzer this value, and the analyzer imports no driver code
(compiler stage restructure, Phase 6 of 11 — the one-way rule).

Each field is a FUNCTION returning a set the driver has already computed: the one
parse of `ENVZN.headers` (`driver/kernel_paths.staged_kernel`) derives all of them
at load, before analysis can touch the parsed Program. The fields stayed callables
when the six separate lazy parses behind them were replaced by that one (2026-11-17),
so no analyzer code had to change; a kernel that is not staged now reports E9024
when the build loads it, not at the first question."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class KernelSurface:
    """Five questions about the staged kernel, each answered from the one parse."""

    # Every type name the kernel declares (its symbol table, bare names).
    symbols: Callable[[], "frozenset[str]"]
    # The kernel's namespace names.
    namespace_names: Callable[[], "frozenset[str]"]
    # `{namespace: member names}` for each kernel namespace.
    namespace_members: Callable[[], "dict[str, frozenset[str]]"]
    # The kernel's top-level (namespace-free) type names.
    toplevel_types: Callable[[], "frozenset[str]"]
    # The kernel's STRUCT names: a module's FOREIGN BIND may take one by REFERENCE,
    # as it crosses as the C struct itself (`EvArr`; native-array-primitive 6a′).
    structs: Callable[[], "frozenset[str]"] = lambda: frozenset()
