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
    """Does:    vouches SERIALIZABLE_SHAPE for every class that declares no AUTO `serialize` or
             `reconstruct`.
    When:    the analyzer pipeline's serde_proofs pass (pipeline_definition), once the verdict
             ledger is open; tests/test_serde_proofs.py.
    Expects: program: the analyzed Program, carrying its verdict ledger. context: the analysis
             context, whose node_index lists every ClassDecl.
    Returns: nothing.
    Mutates: the program's verdict ledger: each such class's SERIALIZABLE_SHAPE claim is discharged.
    Fails:   does nothing when no ledger is open; a class with an AUTO codec method stays owed,
             since auto_codec.synthesize judged it before the ledger opened and recorded no fact of
             success.
    Errors:  never.
    """
    for entry in context.node_index.nodes_of_kind("ClassDecl"):
        if not any(m.is_auto and m.name in _CODEC_METHODS for m in entry.node.methods):
            vouch(program, entry.node, owed.SERIALIZABLE_SHAPE, _RULE)
