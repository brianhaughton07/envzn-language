# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/call_resolution.py — what the analyzer decided a call names.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Phase 8 of 11, step 17: the analyzer records, per call node, the overload it
# chose, the class that declares that overload (an ancestor, for an inherited
# member) and a static call's owner, so build_ir reads the decision instead of
# making it a second time (step 18). Published on the program as
# `program.call_resolutions` (call nid -> CallResolution) by
# `analyze/call_resolutions.record_call_resolutions`. A call the analyzer could
# not resolve has no entry: nothing is guessed.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.common.call_resolution — the per-call record the analyzer publishes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from compiler.common.resolved_type import TypeId


@dataclass(frozen=True)
class CallResolution:
    """One call's resolution.

    `decl` — the MethodDecl the call resolves to (the chosen overload), or None
    for a static call whose owner is known but whose method the callee index
    could not judge. `declaring_owner` — the class or interface that DECLARES
    `decl`: the receiver's own type, or the ancestor it inherits the member from.
    `static_owner` — for a call whose receiver is a singleton or namespace by
    name (`Json::Codec.parse(x)`), that owner's id; None for a call on a value.
    `callee_kind` — what `decl` is: a class or interface "method" (a MethodDecl,
    which build_ir reads as the overload), a "foreign" bind (a ForeignDecl), or a
    "lambda" parameter of the enclosing method (a ParamDecl) — Phase 9 of 11, the
    call-site coverage that leaves no call without a record."""

    decl: Any = None
    declaring_owner: TypeId | None = None
    static_owner: TypeId | None = None
    callee_kind: str = "method"
