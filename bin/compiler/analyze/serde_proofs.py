# compiler/analyze/serde_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Serialization shape, proven where nothing is synthesized (Phase 9 of 11, step 4,
serde).

Since serde plan Phase 11 the shape rule is the AUTO-declaration check
(`auto_codec.synthesize`): a field that cannot travel is reported at a class's AUTO
`serialize` / `reconstruct`, and nowhere else. So a class that declares neither has
no shape to get wrong. A class that does stays owed: synthesize runs before the
ledger opens, and has no recorded fact of success yet.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import vouch

_RULE = "serde_proofs"
_CODEC_METHODS = frozenset({"serialize", "reconstruct"})


def prove_serde(program, context) -> None:
    """Vouch for every class that declares no AUTO codec method."""
    for entry in context.node_index.nodes_of_kind("ClassDecl"):
        if not any(m.is_auto and m.name in _CODEC_METHODS for m in entry.node.methods):
            vouch(program, entry.node, owed.SERIALIZABLE_SHAPE, _RULE)
