# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/dispatch_names.py — a lens DISPATCHER's name (LENS_LOWERING_DESIGN §2.7, §6.2).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.dispatch_names
#
# A dispatcher's name is a pure function of the owner's type symbol and the
# method's symbol (X19 withdrawn: names come from the Envzn mangling), so every
# module computes the same name alone. It lives in `common/` because every backend
# names it alike: an LLVM object calls the dispatcher a C++ executable defines, and
# the two link only if they agree. Moved verbatim from `cxx_emit/emitter/dispatch.py`
# (2026-11-12, LLVM_EMIT_WORKLIST B11), which re-exports it.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import re

from compiler.common.instance_names import instance_identifier, symbol_of_identifier
from compiler.common.method_symbol import (
    _FNV64_OFFSET,
    _FNV64_PRIME,
    method_symbol,
    type_owner_symbol,
)


def _fnv64(text: str) -> int:
    """Does:    hashes text with 64-bit FNV-1a over its UTF-8 bytes.
    When:    dispatcher_name below; cxx_emit/emitter/dispatch.function_name and
             super_helper_name, and cxx_emit/emitter/decl_init.init_helper_name.
    Expects: text: any str.
    Returns: the hash, an int in [0, 2**64).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    h = _FNV64_OFFSET
    for b in text.encode("utf-8"):
        h = ((h ^ b) * _FNV64_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


_IDENT_AT = re.compile(r"(?:[A-Za-z_][A-Za-z0-9_]*::)?(_EV_I[A-Za-z0-9_]*)")


def unrename(text: str) -> str:
    """Does:    decodes every §9.1 instance identifier embedded in `text` back to its §9 symbol,
             dropping the `Home::` a renamed unit may qualify it with.
    When:    owner_symbol and method_sym below; cxx_emit/emitter/dispatch.slot_key and
             cxx_emit/emitter/decl_init.init_helper_name.
    Expects: text: any str.
    Returns: `text` with each `_EV_I…` run replaced by the symbol of its LONGEST prefix that
             decodes; the rest of the run stays as written. `text` unchanged when nothing
             decodes.
    Mutates: nothing.
    Fails:   a run with no prefix that decodes is left as written, its qualifier included.
    Errors:  never; symbol_of_identifier's ValueError and IndexError are caught.

    The renamed view (`cxx_emit/instances.py`) rewrites every string it carries, symbols
    included; a dispatcher's NAME must come out the same in every module, renamed view or
    not, so names are always built from the symbols as written.
    """
    out, i = [], 0
    for m in _IDENT_AT.finditer(text):
        run = m.group(1)
        best = None
        for k in range(len(run), 5, -1):  # the LONGEST prefix that decodes
            try:
                best = (symbol_of_identifier(run[:k]), k)
                break
            except (ValueError, IndexError):
                continue
        if best is None:
            continue
        out.append(text[i : m.start()])
        out.append(best[0])
        i = m.start(1) + best[1]
    out.append(text[i:])
    return "".join(out)


def owner_symbol(node) -> str:
    """Does:    finds the §9 type symbol of a class or interface (`ENVZN:Array[ENVZN:String]`),
             decoded from the renamed view's identifier when it carries one.
    When:    cxx_emit/emitter: dispatch.emit_dispatch_definitions, call_free (_slot_callee,
             _call_by_name, _iface_call_on), decl_method.emit_method, and decl_init
             (cleanup_name, init_helper_name); translate/adapters/ir_view.dispatcher_tables.
    Expects: node: a class or interface node with an `id`, and perhaps a stamped `symbol`.
    Returns: the stamped symbol, unrenamed; else the node's name decoded, when it is an
             `_EV_I…` identifier; else type_owner_symbol of its `id`.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; symbol_of_identifier's ValueError or IndexError propagates for
             a malformed identifier.
    """
    sym = getattr(node, "symbol", None)
    if sym:
        return unrename(sym)
    name = node.id.name
    if looks_like_identifier(name):
        return symbol_of_identifier(name)
    return type_owner_symbol(node.id)


def looks_like_identifier(name: str) -> bool:
    """Does:    tells whether `name` is spelled as a type-instance identifier (`_EV_I…`).
    When:    owner_symbol above; re-exported by cxx_emit/emitter/dispatch.
    Expects: name: a str.
    Returns: True when `name` starts `_EV_I` (a member identifier, `_EV_IN…`, included);
             False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return name.startswith("_EV_I")


def method_sym(m, node) -> str:
    """Does:    finds a method's symbol (constitution II.D(c)), as stamped, else computed alike.
    When:    cxx_emit/emitter: dispatch.emit_dispatch_definitions, call_free (_slot_callee,
             _call_by_name, _iface_call_on), decl_method.emit_method and
             decl_interface_enum.emit_interface; translate/adapters/ir_view.dispatcher_tables.
    Expects: m: the method node. node: the class or interface that declares it.
    Returns: `m.symbol`, unrenamed, when stamped; else method_symbol over the owner's `id`,
             the method's name, its parameter types, and its return type followed by its
             extra returns' types.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(m, "symbol", None):
        return unrename(m.symbol)
    returns = [m.return_type] + [p.type for p in (m.extra_returns or ())]
    return method_symbol(node.id, m.name, [p.type for p in m.params], returns)


def dispatcher_name(osym: str, member: str, msym: str, form: "str | None" = None) -> str:
    """Does:    names a lens dispatcher: `_EV_D<owner>_<member>[_<form>]_<hash>`.
    When:    cxx_emit/emitter: dispatch.emit_dispatch_definitions, decl_method.emit_method,
             decl_interface_enum.emit_interface and call_free (_slot_callee, _call_by_name,
             _iface_call_on); translate/adapters/ir_view.dispatcher_tables.
    Expects: osym: the owner's §9 type symbol, module-qualified. member: the method's name.
             msym: the method's symbol (method_sym). form: a mirror form, `c` or `m`, or
             None.
    Returns: the owner's §9.1 encoding, the member, `_<form>` when a form is given, and 16
             hex digits of FNV-1a 64 over `msym#form`, which separates overloads.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; instance_identifier's ValueError propagates for an owner that
             is not a whole module-qualified type symbol.
    """
    ident = instance_identifier(osym)[len("_EV_I") :]
    tag = f"_{form}" if form else ""
    return f"_EV_D{ident}_{member}{tag}_{_fnv64(msym + '#' + (form or '')):016x}"
