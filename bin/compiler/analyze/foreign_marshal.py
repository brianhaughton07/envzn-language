# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/foreign_marshal.py — the class a FOREIGN Dictionary return is
# marshalled into, decided here.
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
    """Does:    tests whether a type is the plain kernel `String`.
    When:    stamp_foreign_marshals, on a Dictionary return's key and value types.
    Expects: t: a TypeRef, or None.
    Returns: True for a type named `String` with no type parameters and no namespace
             or the `ENVZN` one; False otherwise, None included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        t is not None
        and getattr(t, "name", None) == "String"
        and not getattr(t, "params", None)
        and getattr(t, "namespace", None) in (None, "ENVZN")
    )


def stamp_foreign_marshals(program) -> None:
    """Does:    stamps `marshal_impl` on every FOREIGN declaration returning a
             `Dictionary[String, String, H]`, the only dictionary shape the boundary
             admits (a String key and value decoded from the C strings).
    When:    the analyzer pipeline's `foreign_marshal` prepare pass (pipeline_definition),
             in run 1's resolution prefix so COLLECT sees the template use;
             tests/test_templates_collect.py.
    Expects: program: the Program; its `foreigns` may be missing or empty.
    Returns: nothing.
    Mutates: each matching declaration's `marshal_impl`: a new TypeRef
             `ChainedHashDictionary[K, V, H]` over deep copies of the three type
             parameters, re-stamped with fresh nids. The emitter decodes the
             returned NULL-terminated `const char**` into that class.
    Fails:   a declaration with no return type, a return not named `Dictionary`, or one
             without exactly three parameters whose first two are String is skipped and
             left unchanged.
    Errors:  never.
    """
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
