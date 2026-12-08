# compiler/common/method_symbol.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The method SYMBOL — the one producer of the name a method, INIT or call
carries (constitution II.D(c); translate request method_symbol).

    symbol   := type-symbol "." member "(" params ")" "->" "(" returns ")"
    params   := "void" | param { "," param }
    param    := [ mark ] typearg
    mark     := "&"  REFERENCE          "*"  MUTABLE REFERENCE
                "~"  WEAK REFERENCE     "^"  SHARED MUTABLE REFERENCE
                (none: the parameter owns its argument)
    returns  := "void" | typearg { "," typearg } [ "|STATUS" ]

    ENVZN:StringView.contains(&ENVZN:NativeArray[char32],boolean)->(boolean)
    ENVZN:Error._init(&ENVZN:String)->(void)

The whole signature is in the name, so overloads (including two that differ
only in a parameter's mode) never share a symbol, adding an overload never
renames another, and changing a method's parameters or return type renames it
on purpose. Types render as the §9 type symbols of the template-monomorphization
design (`analyze/templates/names.py` names instances the same way): a declared
type `module:Name`, a primitive bare, a native array by its selector
`ENVZN:NativeArray[elem]`, an instantiation by its own symbol (its module is the
template's home).

Definitions and call sites both render from (owner, member, params, returns), so
a call names exactly the symbol of the overload it resolved to. A STATUS in the
final slot of a multi-slot return is the failure alternative of a pipe return and
is written `|STATUS`; the call side's `MethodId.returns` and the definition's
`return_type + extra_returns` agree on that shape where a pipe flag does not.
"""

from __future__ import annotations

from compiler.common.resolved_type import FOREIGN_MODULE, LANGUAGE_MODULE, RefShape, TypeKind

_MARKS = {RefShape.IMMUT: "&", RefShape.MUTABLE: "*", RefShape.WEAK: "~", RefShape.SHARED: "^"}
_ARRAY_SELECTOR = "ENVZN:EvArray"  # analyze/templates/names.ARRAY_SELECTOR


def type_owner_symbol(tid) -> str:
    """Does:    renders the §9 symbol of a declared type from its TypeId.
    When:    method_symbol and type_symbol here; and wherever a class or struct is named by
             symbol: verify/dispatch_plan, verify/value_slots, evir/flatten,
             common/dispatch_names, build_ir's stamp_symbols, cxx_emit's call_free and
             expr_index_create.
    Expects: tid: a TypeId, or anything with `name` and `module`; a missing name reads as "".
    Returns: an instantiation's name unchanged, since it already IS its symbol
             (`ENVZN:Array[ENVZN:String]`). Otherwise the name with any `<T>` list dropped, a
             nested declaration joined to its enclosing type with `$`, and `module:` in front
             unless the module is missing or the LANGUAGE module.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A template's own body names itself with its parameters (`Stack<T>`); its declaration is
    `Stack`, and the parameters appear in the signature instead.
    """
    name = getattr(tid, "name", "") or ""
    if ":" in name.split("[", 1)[0]:
        return name  # an instance symbol, as minted
    # A template's own body names itself with its parameters (`Stack<T>`); its
    # declaration is `Stack`, and the parameters appear in the signature instead.
    name = name.split("<", 1)[0]
    name = name.replace("::", "$").replace(".", "$")
    module = getattr(tid, "module", None)
    if not module or module == LANGUAGE_MODULE:
        return name
    return f"{module}:{name}"


def type_symbol(t) -> str:
    """Does:    renders one ResolvedType as its §9 typearg, with no mode mark.
    When:    param_symbol and returns_symbol here; and wherever a type is keyed or compared by
             symbol: verify (dispatch_plan, closure, value_slots), evir/flatten, build_ir's
             lower_expr, cxx_emit (type_lowering, dispatch, call_free, decl_init,
             expr_index_create) and common/resolved_type.
    Expects: t: a ResolvedType, or None.
    Returns: "void" for None or VOID; "STATUS"; a REFERENCE or OPTIONAL as its inner type; a
             runtime array as `ENVZN:NativeArray[elem]` (§19.2); a fixed array as
             `ENVZN:EvArray[elem;extents]`, each extent its value or its CONSTANT's name; a
             runtime `T[,]` as `ENVZN:NativeNdArray[elem]` whatever its rank; a fixed N-D array
             as `ENVZN:NdArray[elem;rank]`; a pipe or multi as its slots joined by commas; a
             LAMBDA as `LAMBDA[args]`; a primitive, type parameter or C++-reserved name bare; a
             FOREIGN type as `FOREIGN_MODULE:Name`; any other declared type as its owner symbol,
             with `[args]` added when it has arguments and its name carries none. A type with
             no decl renders as its kind's name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None:
        return "void"
    k = t.kind
    if k is TypeKind.VOID:
        return "void"
    if k is TypeKind.STATUS:
        return "STATUS"
    if k is TypeKind.REFERENCE:
        return type_symbol(t.args[0] if t.args else None)
    if k in (TypeKind.ARRAY, TypeKind.SSO_ARRAY):
        # DEAD-CANDIDATE 2026-11-04 — the native-array switch retired the gate (native-array-primitive §19.3); remove after a clean full run:
        #     the gate-off arm named the old selector: `_ARRAY_SELECTOR`
        return f"ENVZN:NativeArray[{type_symbol(t.args[0] if t.args else None)}]"  # §19.2
    if k is TypeKind.FIXED_ARRAY:
        extents = ",".join(
            str(d.value if d.value is not None else d.const_name) for d in (t.dims or ())
        )
        return f"{_ARRAY_SELECTOR}[{type_symbol(t.args[0] if t.args else None)};{extents}]"
    if k is TypeKind.NDARRAY:
        # a runtime-extent `T[,]` IS `NativeNdArray[elem]`, whatever its rank (§19.2)
        return f"ENVZN:NativeNdArray[{type_symbol(t.args[0] if t.args else None)}]"
    if k is TypeKind.FIXED_NDARRAY:
        return f"ENVZN:NdArray[{type_symbol(t.args[0] if t.args else None)};{len(t.dims or ())}]"
    if k is TypeKind.OPTIONAL:
        return type_symbol(t.args[0] if t.args else None)
    if k in (TypeKind.PIPE_XOR, TypeKind.MULTI):
        return ",".join(type_symbol(a) for a in (t.args or ()))
    if k is TypeKind.LAMBDA:
        return "LAMBDA[" + ",".join(type_symbol(a) for a in (t.args or ())) + "]"
    decl = getattr(t, "decl", None)
    if decl is None:
        return k.name
    if k in (TypeKind.PRIMITIVE, TypeKind.TYPE_PARAM, TypeKind.CXX_RESERVED):
        return decl.name
    if k in (TypeKind.FOREIGN_OPAQUE, TypeKind.FOREIGN_CONCRETE):
        return f"{FOREIGN_MODULE}:{decl.name}"
    head = type_owner_symbol(decl)
    if t.args and "[" not in head:
        head += "[" + ",".join(type_symbol(a) for a in t.args) + "]"
    return head


def param_symbol(t) -> str:
    """Does:    renders one parameter: its mode mark, then its type symbol.
    When:    method_symbol, once per parameter.
    Expects: t: the parameter's ResolvedType, or None.
    Returns: the mark (`&` REFERENCE, `*` MUTABLE REFERENCE, `~` WEAK REFERENCE, `^` SHARED
             MUTABLE REFERENCE; `&` for a REFERENCE whose shape is missing or unknown; none for
             an owning parameter) followed by type_symbol(t).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    mark = ""
    if t is not None and t.kind is TypeKind.REFERENCE:
        shape = getattr(t, "ref_shape", None)
        mark = _MARKS.get(shape, "&") if shape is not None else "&"
    return mark + type_symbol(t)


def returns_symbol(returns) -> str:
    """Does:    renders a method's return slots.
    When:    method_symbol.
    Expects: returns: a sequence of ResolvedTypes (None entries allowed), or None.
    Returns: "void" when no slot is left once None and VOID slots are dropped; with more than one
             slot and STATUS in the final one, the others joined by commas then `|STATUS`, the
             pipe's failure alternative; otherwise every slot joined by commas.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    slots = [r for r in (returns or ()) if r is not None and r.kind is not TypeKind.VOID]
    if not slots:
        return "void"
    if len(slots) > 1 and slots[-1].kind is TypeKind.STATUS:
        return ",".join(type_symbol(r) for r in slots[:-1]) + "|STATUS"
    return ",".join(type_symbol(r) for r in slots)


def method_symbol(owner, member: str, params, returns) -> str:
    """Does:    renders the symbol of one method, INIT or call target.
    When:    common/dispatch_names (a definition), build_ir's stamp_symbols (a call's MethodId),
             entry_main (the synthesized `start` and entry runner) and drop_insertion (a
             `_drop`).
    Expects: owner: the declaring type's TypeId. member: the method name; "INIT" is renamed
             `_init`, the synthesized member, wherever it is named. params, returns:
             ResolvedTypes; either may be None or empty.
    Returns: `owner.member(params)->(returns)`, with `void` for an empty parameter list.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if member == "INIT":
        member = "_init"  # an INIT is the synthesized-member `_init`, wherever it is named
    plist = ",".join(param_symbol(p) for p in (params or ())) or "void"
    return f"{type_owner_symbol(owner)}.{member}({plist})->({returns_symbol(returns)})"


_FNV64_OFFSET = 0xCBF29CE484222325
_FNV64_PRIME = 0x100000001B3


def type_name_hash(tid) -> int:
    """Does:    hashes a declared type's `module:Class` symbol with FNV-1a 64 over its UTF-8 bytes:
             the value a catch clause tests (translate request recover_pads).
    When:    build_ir's stamp_symbols (each class's `type_hash`) and drop_insertion (a catch
             clause's `name_hash`); tests/test_translate_requests_tier_b.py checks they agree.
    Expects: tid: a TypeId, as type_owner_symbol takes it.
    Returns: the hash, an unsigned 64-bit int.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    One producer: a wrong hash fails silently at run time as an uncaught PANIC.
    """
    h = _FNV64_OFFSET
    for b in type_owner_symbol(tid).encode("utf-8"):
        h = ((h ^ b) * _FNV64_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h
