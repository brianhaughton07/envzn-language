# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/value_slots.py — E1159: an array slot of a value class needs
# a default.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A slot of an array is default-constructed (I.J.i): the gap a growing write
# opens, every cell of an N-D array, every cell of a `T[N]`. For a value class
# that default is its zero-argument INIT, or, with no INIT at all, its fields'
# own defaults. A value class whose every INIT takes arguments has no default,
# so it cannot be an array element (Brian, 2026-11-10: zeroed bytes are not a
# value of it, and since value classes are tagged, not even the tag is right).
#
# Judged on the EvIR, where every template instance the module uses is a
# concrete class: `Array[Money]` arrives as a class with a `Money[]` field, so
# an element reached only through a container is seen as well as one written.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.common.method_symbol import type_owner_symbol, type_symbol
from compiler.common.resolved_type import TypeKind
from compiler.evir import nodes as ir
from compiler.evir.ir_walker import iter_nodes

_ARRAY_KINDS = frozenset(
    {
        TypeKind.ARRAY,
        TypeKind.FIXED_ARRAY,
        TypeKind.SSO_ARRAY,
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
    }
)


def _symbol(c) -> str:
    """Does:    names a class by its symbol, the key array element types are matched on.
    When:    find_defaultless_slots, indexing the value classes with no default.
    Expects: c: an IrClass.
    Returns: its `symbol`, else the owner symbol built from its id.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return getattr(c, "symbol", None) or type_owner_symbol(c.id)


def has_default(c) -> bool:
    """Does:    tests whether a value class has a default: a zero-argument INIT, or no INIT
             at all.
    When:    find_defaultless_slots, over every value class of the root and its deps.
    Expects: c: an IrClass, with `init` and `extra_inits`.
    Returns: True when it has no INIT or any INIT takes no parameters.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    inits = ([c.init] if c.init is not None else []) + list(c.extra_inits or ())
    return not inits or any(not i.params for i in inits)


def _types_in(rt):
    """Does:    yields `rt` and every type nested in it, arguments and elements included.
    When:    find_defaultless_slots, over each type a class writes.
    Expects: rt: a ResolvedType, or None.
    Returns: a generator, `rt` first, then its `args` depth-first; nothing for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if rt is None:
        return
    yield rt
    for a in getattr(rt, "args", None) or ():
        yield from _types_in(a)


def _sites(c):
    """Does:    yields every type the class writes: fields, signatures, locals.
    When:    find_defaultless_slots, per root class.
    Expects: c: a non-template IrClass.
    Returns: a generator of `(type, span)`: each field type at the class span; each
             INIT/method parameter and return type (None when absent) at its body's span;
             each IrLet's type at its own span, else the body's.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    span = getattr(c, "span", None)
    for f in c.fields:
        yield f.type, span
    bodies = [c.init, *(c.extra_inits or ()), *c.methods]
    for b in bodies:
        if b is None:
            continue
        bspan = getattr(b, "span", None) or span
        for p in b.params:
            yield p.type, bspan
        yield getattr(b, "return_type", None), bspan
        for st in b.body:
            for n in iter_nodes(st):
                if isinstance(n, ir.IrLet):
                    yield n.type, getattr(n, "span", None) or bspan


def find_defaultless_slots(root, deps=()) -> list:
    """Does:    finds each array of a value class with no default that the root module's
             classes write.
    When:    check_value_slot_defaults.
    Expects: root: the root IrModule. deps: dependency IrModules, whose value classes count
             as elements too.
    Returns: a list of `(value-class IrClass, array type, span)`, once per value class, at
             its first site; empty when no value class lacks a default.
    Mutates: nothing.
    Fails:   template classes, on either side, are skipped; primitive value classes are
             never flagged.
    Errors:  never.
    """
    no_default = {
        _symbol(c): c
        for mod in (root, *deps)
        for c in mod.classes
        if c.is_value_class and not c.is_primitive and not c.type_params and not has_default(c)
    }
    if not no_default:
        return []
    out: dict = {}
    for c in root.classes:
        if c.type_params:
            continue
        for rt, span in _sites(c):
            for t in _types_in(rt):
                if t.kind not in _ARRAY_KINDS or not t.args:
                    continue
                elem = t.args[0]
                if elem.kind is not TypeKind.VALUE_CLASS:
                    continue
                sym = type_symbol(elem)
                if sym in no_default and sym not in out:
                    out[sym] = (no_default[sym], t, span)
    return list(out.values())


def check_value_slot_defaults(evir) -> None:
    """Does:    refuses an array of a value class that has no default, at the value class's
             declaration, whether the module writes it directly or through a container
             instance.
    When:    driver/lowering_sequence.lower_and_verify, right after run_verify.
    Expects: evir: the verified EvIR, with `root` and `deps`.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no such array is written.
    Errors:  E1159, fatal, so the build fails; only the first offending class is
             reported, since the report raises. A ValueError when no CES is live.
    """
    from compiler.common import ces

    for vc, t, _span in find_defaultless_slots(evir.root, evir.deps):
        name = getattr(vc, "display_fullname", None) or vc.id.name
        span = getattr(vc, "span", None)
        detail = (
            f"{name} is an array element ({type_symbol(t)}), and an array slot is "
            f"default-constructed, but every INIT of {name} takes arguments; "
            f"give it an INIT()"
        )
        if ces._ces:
            ces._ces.report_fatal(
                1159,
                getattr(span, "file", "") or "",
                getattr(span, "line", 0) or 0,
                getattr(span, "col", 0) or 0,
                detail=detail,
                at=span,
            )
        raise ValueError(f"E1159: {detail}")
