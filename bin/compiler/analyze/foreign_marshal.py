# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/foreign_marshal.py — the class a FOREIGN Dictionary return is
# marshalled into, decided here (gh #438).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.foreign_marshal
#
# `FOREIGN BIND f(…) RETURNS Dictionary[String, String, H]` hands back a NULL-
# terminated `const char**` of alternating keys and values, which the emitter
# decodes into a concrete dictionary. Which class is the analyzer's decision, not
# the emitter's: as a TypeRef on the declaration it is a template use like any
# other, so COLLECT instantiates it and RETARGET names the instance.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import copy

from compiler.common.ast_nodes import TypeRef, restamp_nids

_MARSHAL_CLASS = "ChainedHashDictionary"


def _is_string(t) -> bool:
    return (
        t is not None
        and getattr(t, "name", None) == "String"
        and not getattr(t, "params", None)
        and getattr(t, "namespace", None) in (None, "ENVZN")
    )


def stamp_foreign_marshals(program) -> None:
    """Stamp `marshal_impl` on every FOREIGN declaration returning a
    `Dictionary[String, String, H]` — the only dictionary shape the boundary
    admits (a String key and value decoded from the C strings)."""
    for fd in getattr(program, "foreigns", None) or ():
        rt = getattr(fd, "return_type", None)
        if rt is None or getattr(rt, "name", None) != "Dictionary":
            continue
        params = list(getattr(rt, "params", None) or ())
        if len(params) != 3 or not (_is_string(params[0]) and _is_string(params[1])):
            continue
        # Copies of their own, re-stamped: a copied node keeping its original's nid
        # collides with it in every nid-keyed table ("re-stamp, never inherit").
        fd.marshal_impl = restamp_nids(
            TypeRef(name=_MARSHAL_CLASS, params=[copy.deepcopy(p) for p in params])
        )
