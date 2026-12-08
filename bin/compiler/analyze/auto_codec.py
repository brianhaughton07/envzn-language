# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/auto_codec.py — the AUTO `serialize` / `reconstruct` bodies.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.auto_codec
#
# A type opts in to generated codecs with
#
#     AUTO METHOD serialize(MUTABLE REFERENCE Serializer s) RETURNS STATUS { }
#     AUTO MODIFY METHOD reconstruct(MUTABLE REFERENCE Reconstructor source, ParseMode mode) RETURNS STATUS { }
#
# and this module writes each body as ENVZN SOURCE — one line per field per direction,
# exactly what a developer could hand-write — which the analysis context's parser turns
# into the method's body BEFORE run 1. From there it is ordinary code: typed, checked,
# lowered and emitted like any method, so a generator slip is a located diagnostic, not
# a clang error. The rules live in the kernel's `NAMESPACE Fields`; the keys come from
# `IDENTITY(T).dataFields`, the one static instance.
#
# What a field's TYPE decides is the only knowledge here: which typed put / read, or
# which `Fields` helper. A field that cannot travel is E6101 at the AUTO declaration
# (GROUP fields are not supported yet; I.P).
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.common import ces
from compiler.common import primitives
from compiler.common.supertype_edges import parent_declaration

_SIGNED = {"int8": "int8", "int16": "int16", "int32": "int32", "int64": "int64"}
_UNSIGNED = {"uint8", "uint16", "uint32", "uint64", "char8"}
_FLOATS = {"float32", "float64"}
_TEXT_CELLS = {"char32", "decimal128"}
_KERNEL_CELLS = {
    "ByteBuffer": ("putBytes", "readBytes"),
    "DateTime": ("putDateTime", "readDateTime"),
    "TimeDuration": ("putDuration", "readDuration"),
}


class _CannotTravel(Exception):
    """A field type the generator has no line for, with the I.P code that names why —
    reported at the AUTO declaration: E6104 a REFERENCE field, E6102 an
    interface or abstract type, E6107 a collection other than `Array[E]` (a native
    `T[]`, an `Array` of `Array`, `Dictionary`, `Set`, …), E6103 a `Dictionary` key with
    no reversible text form (raised alongside its E6107), E6101 anything else."""

    def __init__(self, why: str, code: int = 6101, also=()):
        """Does:    records why a field type cannot travel and the I.P code that names it.
        When:    _kind and _put, on a type with no line; caught by source_for.
        Expects: why: the reason, used as the message. code: the diagnostic number, E6101 by
                 default. also: further (code, why) pairs for the same field (E6107 beside an
                 E6103).
        Returns: nothing.
        Mutates: self: `code` and `also`.
        Fails:   never.
        Errors:  never.
        """
        super().__init__(why)
        self.code = code
        self.also = tuple(also)  # further (code, why) for the same field


def _spell(t) -> str:
    """Does:    spells a TypeRef as Envzn source: namespace, name, bracketed arguments and a native
             `[]`.
    When:    _kind, for messages and the enum and class kinds; _store_field and _reconstruct_body,
             writing declarations and CREATEs.
    Expects: t: a TypeRef.
    Returns: the spelling, e.g. `geo::Point`, `Array[String]`, `int32[]`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ns = getattr(t, "namespace", None)
    params = getattr(t, "params", None) or []
    head = f"{ns}::{t.name}" if ns else t.name
    if params:
        head += "[" + ", ".join(_spell(p) for p in params) + "]"
    return head + ("[]" if getattr(t, "is_array", False) else "")


def _key(t):
    """Does:    turns a field type into the key the symbol tables' lookups take (the
             joined `ns::name` key is retired).
    When:    _kind, for every enum, group, struct, interface and class lookup.
    Expects: t: a TypeRef.
    Returns: (name, module) when it is qualified by a module other than the kernel; otherwise its
             bare name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ns = getattr(t, "namespace", None)
    return (t.name, ns) if ns and ns != "ENVZN" else t.name


def _kind(t, tables, in_array: bool = False) -> tuple:
    """Does:    classifies a field type for the generator: (kind, detail), where kind picks the
             typed put/read or the `Fields` helper.
    When:    source_for, to judge every field; _serialize_body and _reconstruct_body, per field;
             itself, for an Array's element.
    Expects: t: the field's TypeRef, or None. tables: the SymbolTables. in_array: True for an
             Array's element.
    Returns: one of
             ("signed"|"unsigned"|"float"|"bool"|"number"|"textcell"|"complex"|"string"|"cell", the
             type name), ("enum", (spelling, case names)), ("class", spelling) or ("array", the
             element's kind).
    Mutates: nothing.
    Fails:   never; every type with no line raises instead.
    Errors:  _CannotTravel with E6104 for a REFERENCE field, E6107 for a native array, an Array of
             Array or a collection other than Array[E], E6103 (with E6107 in `also`) for a
             Dictionary key with no reversible text form, E6102 for an interface or abstract class,
             and E6101 for anything else (no type, a primitive or STRUCT with no line yet, a GROUP,
             deferred, a generic non-Array, an unknown type).
    """
    from compiler.analyze.serde_diagnostics import (
        _KEYED_CONTAINERS,
        _TEXT_KEY_PRIMITIVES,
        _element_containers,
    )

    if t is None:
        raise _CannotTravel("no type")
    if getattr(t, "is_reference", False) or getattr(t, "is_mutable_reference", False):
        raise _CannotTravel("a REFERENCE field does not travel (I.P.f)", 6104)
    if getattr(t, "is_array", False) or list(getattr(t, "fixed_dims", None) or []):
        raise _CannotTravel(f"a native `{t.name}[]` has no codec in V1; use Array[{t.name}]", 6107)
    name = t.name
    params = getattr(t, "params", None) or []
    if name == "Array" and len(params) == 1:
        if in_array:
            raise _CannotTravel("an `Array` of `Array` has no codec in V1 (I.P.h)", 6107)
        return ("array", _kind(params[0], tables, in_array=True))
    if name in _KEYED_CONTAINERS and params:
        k = params[0]
        no_codec = f"`{_spell(t)}` has no codec in V1 — only Array[E] does (I.P.h)"
        if not (
            k.name in _TEXT_KEY_PRIMITIVES
            or k.name == "String"
            or tables.is_enum(_key(k))
            or tables.is_enum(k.name)
        ):
            # The key rule first: it is the more specific reason, and the first thing
            # that would still be wrong once Dictionary synthesis lands.
            raise _CannotTravel(
                f"Dictionary key `{_spell(k)}` has no canonical, reversible text form (I.P.g)",
                6103,
                ((6107, no_codec),),
            )
        raise _CannotTravel(no_codec, 6107)
    if name in _element_containers() and name != "Array":
        raise _CannotTravel(f"`{_spell(t)}` has no codec in V1 — use Array[T] (I.P.h)", 6107)
    if name in _SIGNED:
        return ("signed", name)
    if name in _UNSIGNED:
        return ("unsigned", name)
    if name in _FLOATS:
        return ("float", name)
    if name == "boolean":
        return ("bool", name)
    if name == "number":
        return ("number", name)
    if name in _TEXT_CELLS:
        return ("textcell", name)
    if name == "complex":
        return ("complex", name)
    if primitives.is_primitive(name):
        raise _CannotTravel(f"`{name}` has no AUTO line yet")
    ns = getattr(t, "namespace", None)
    if name == "String" and ns in (None, "ENVZN"):
        return ("string", name)
    if name in _KERNEL_CELLS and ns in (None, "ENVZN"):
        return ("cell", name)
    key = _key(t)
    if tables.is_enum(key) or tables.is_enum(name):
        decl = (
            tables.declaration("enums", key[0], key[1])
            if isinstance(key, tuple)
            else (tables.enums or {}).get(key)
        ) or (tables.enums or {}).get(name)
        cases = [getattr(c, "name", c) for c in (getattr(decl, "cases", None) or [])]
        return ("enum", (_spell(t), cases))
    if tables.is_group(key) or tables.is_group(name):
        raise _CannotTravel("a GROUP field is deferred (I.P)")
    if tables.is_struct(key) or tables.is_struct(name):
        raise _CannotTravel("a STRUCT field has no AUTO line yet")
    if tables.is_interface(key) or tables.is_interface(name):
        raise _CannotTravel(
            f"`{_spell(t)}` is an interface: open polymorphism does not travel in V1 (I.P.f)", 6102
        )
    abstract = tables.lookup_class(key) or tables.lookup_class(name)
    if abstract is not None and getattr(abstract, "is_abstract", False):
        raise _CannotTravel(
            f"`{_spell(t)}` is abstract: open polymorphism does not travel in V1 (I.P.f)", 6102
        )
    if params:
        raise _CannotTravel(f"`{_spell(t)}` has no AUTO line (only Array[T] does)")
    if tables.lookup_class(key) is not None or tables.lookup_class(name) is not None:
        return ("class", _spell(t))
    raise _CannotTravel(f"`{_spell(t)}` is not a known type")


def _wire_fields(decl, tables) -> list:
    """Does:    lists the fields that travel, in `IDENTITY(T).dataFields` order (ancestors first),
             neither DERIVED nor CONSTANT.
    When:    source_for.
    Expects: decl: the ClassDecl. tables: the SymbolTables, for the EXTENDS chain.
    Returns: the FieldDecls that travel; empty for none.
    Mutates: each returned field's `auto_data_index`: its slot in `IDENTITY(T).dataFields`, every
             field counted, so a key is named straight from the static facts and the codec never
             asks again per key.
    Fails:   stops the chain at a repeated class name: an EXTENDS cycle is refused upstream, but the
             walk never loops.
    Errors:  never.
    """
    chain = []
    seen: set = set()  # class NAMES: an EXTENDS cycle is refused upstream, but never loop
    d = decl
    while d is not None and d.name not in seen:
        seen.add(d.name)
        chain.append(d)
        d = parent_declaration(d, tables)
    out = []
    slot = 0
    for d in reversed(chain):
        for f in getattr(d, "fields", None) or []:
            here = slot
            slot += 1
            if getattr(f, "is_constant", False) or "DERIVED" in (
                getattr(f, "modifiers", None) or []
            ):
                continue
            f.auto_data_index = here
            out.append(f)
    return out


# ── the write side ───────────────────────────────────────────────────────────


def _put(kind, expr: str, s: str) -> list:
    """Does:    writes the Envzn statements that put one value to the serializer.
    When:    _serialize_body, per field; itself, for an Array's element.
    Expects: kind: a _kind result. expr: the value: a field read, or `autoElement` in a loop. s: the
             serializer parameter's name.
    Returns: the source lines, each STATUS call as `$? = ...`. A class value may be EMPTY and
             travels as JSON null; an enum becomes an IF chain over its cases.
    Mutates: nothing.
    Fails:   never.
    Errors:  _CannotTravel (E6107) for an Array of Array, and for a kind with no write line.
    """
    k, d = kind
    if k == "signed":
        v = expr if d == "int64" else f"{expr} INTO int64"
        return [f"$? = {s}->putInt64({v})"]
    if k == "unsigned":
        v = expr if d == "uint64" else f"{expr} INTO uint64"
        return [f"$? = {s}->putUint64({v})"]
    if k == "float":
        v = expr if d == "float64" else f"{expr} INTO float64"
        return [f"$? = {s}->putFloat64({v})"]
    if k == "bool":
        return [f"$? = {s}->putBool({expr})"]
    if k == "number":
        return [f"$? = {s}->putNumber({expr})"]
    if k == "string":
        return [f"$? = {s}->putString({expr})"]
    if k == "textcell":
        return [f"$? = {s}->putString({expr} INTO String)"]
    if k == "cell":
        return [f"$? = Fields.{_KERNEL_CELLS[d][0]}({s}, {expr})"]
    if k == "complex":
        return [f"$? = Fields.putComplex({s}, {expr})"]
    if k == "enum":
        spelled, cases = d
        lines = []
        for i, c in enumerate(cases):
            lead = "IF" if i == 0 else "ELSE IF"
            lines += [
                f"{lead} {expr} == {spelled}.{c} THEN {{",
                f'    $? = Fields.putEnumName({s}, IDENTITY({spelled}), "{c}")',
                "}",
            ]
        return lines
    if k == "class":
        # A class-typed value may be EMPTY: it travels as JSON null.
        if expr == "autoElement":
            return [f"$? = {expr}->serialize({s})"]
        return [
            f"IF {expr} IS VALID THEN {{",
            f"    $? = {expr}->serialize({s})",
            "}",
            "ELSE {",
            f"    $? = {s}->putNull()",
            "}",
        ]
    if k == "array":
        elem = d
        if elem[0] == "array":
            raise _CannotTravel("an `Array` of `Array` has no codec in V1 (I.P.h)", 6107)
        body = _put(elem, "autoElement", s)
        return (
            [f"$? = {s}->beginArray()", f"FOR autoElement IN {expr} {{"]
            + ["    " + ln for ln in body]
            + ["}", f"$? = {s}->endArray()"]
        )
    raise _CannotTravel(f"no write line for {k}")


def _serialize_body(tname: str, fields: list, tables, s: str) -> list:
    """Does:    writes the body of an AUTO `serialize`: read IDENTITY once, open an object, then a
             key and a value per field.
    When:    source_for.
    Expects: tname: the class's name. fields: the travelling fields, with `auto_data_index`. tables:
             the SymbolTables. s: the serializer parameter's name.
    Returns: the source lines, ending in RETURN of `endObject()`. Each key is the static IDENTITY
             fact itself: no scan, no per-key rule.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; _kind's and _put's _CannotTravel propagate (source_for has already
             judged every field).
    """
    # IDENTITY(T) is read once per object, not once per key.
    lines = [f"REFERENCE Identity autoType =@ IDENTITY({tname})", f"$? = {s}->beginObject()"]
    for f in fields:
        # The key is the static IDENTITY fact itself: no scan, no per-key rule.
        lines.append(f"$? = {s}->putKey(autoType.dataFields[{f.auto_data_index}].name)")
        lines += _put(_kind(f.type, tables), f".{f.name}", s)
    lines.append(f"RETURN ({s}->endObject())")
    return lines


# ── the read side ────────────────────────────────────────────────────────────


def _mismatch(tname: str, fname: str) -> str:
    """Does:    writes the RETURN of a type-mismatch failure for one field.
    When:    _read, for every value that does not read as its field's type.
    Expects: tname: the class's name. fname: the field's name.
    Returns: `RETURN (Fields.mismatch("<tname>", "<fname>"))`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return f'RETURN (Fields.mismatch("{tname}", "{fname}"))'


def _checked(expr: str) -> list:
    """Does:    writes a STATUS call whose FAILURE is returned, where `$?` would DISCARD it.
    When:    _expand, for each `$? = call` line.
    Expects: expr: the STATUS call's source.
    Returns: four lines: assign `autoStatus`, and RETURN it IF it IS FAILURE.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return [
        f"autoStatus = {expr}",
        "IF autoStatus IS FAILURE THEN {",
        "    RETURN (autoStatus)",
        "}",
    ]


def _expand(lines: list) -> list:
    """Does:    rewrites every generated `$? = call` line as a checked call, keeping its
             indentation.
    When:    source_for, over each generated body.
    Expects: lines: generated source lines.
    Returns: the expanded lines; other lines unchanged.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = []
    for ln in lines:
        stripped = ln.lstrip()
        if stripped.startswith("$? = "):
            pad = ln[: len(ln) - len(stripped)]
            out += [pad + x for x in _checked(stripped[5:])]
        else:
            out.append(ln)
    return out


def _if_else(cond: str, then: list, otherwise: list) -> list:
    """Does:    writes an `IF cond THEN { ... } ELSE { ... }` block.
    When:    _read and _reconstruct_body.
    Expects: cond: the condition's source. then, otherwise: the two arms' lines.
    Returns: the block's lines, each arm indented four spaces.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        [f"IF {cond} THEN {{"]
        + ["    " + ln for ln in then]
        + ["}", "ELSE {"]
        + ["    " + ln for ln in otherwise]
        + ["}"]
    )


def _read(kind, store, tname: str, fname: str, src: str, mode: str, depth: int = 0) -> list:
    """Does:    writes the statements that read one value of a kind from the reconstructor and hand
             it to `store`.
    When:    _reconstruct_body, per field; itself, for an Array's element.
    Expects: kind: a _kind result. store: a function from a value expression to the statements that
             keep it. tname, fname: the class and field, for a mismatch. src: the reconstructor
             parameter's name. mode: the ParseMode parameter's name. depth: the nesting depth, which
             names the temporaries (`autoWide0`, `autoChild1`, ...).
    Returns: the source lines. A narrower numeric reads at its family's widest and narrows with a
             checked AS (float32 through `number`: there is no float64 -> float32 conversion yet); a
             class reads JSON null as EMPTY at the top level but never inside an
             Array; an Array REPEATs until `nextElement` answers FALSE.
    Mutates: nothing.
    Fails:   never.
    Errors:  _CannotTravel for a kind with no read line.
    """
    k, d = kind
    bad = [_mismatch(tname, fname)]
    w = f"autoWide{depth}"
    if k in ("signed", "unsigned", "float"):
        reader = {"signed": "readInt64", "unsigned": "readUint64", "float": "readFloat64"}[k]
        widest = {"signed": "int64", "unsigned": "uint64", "float": "float64"}[k]
        if d == "float32":
            # No float64 → float32 conversion exists yet (the conversion matrix); a
            # `number` narrows to float32 with a checked AS.
            reader, widest = "readNumber", "number"
        if d == widest:
            return _if_else(f"{src}->{reader}()", store("$="), bad)
        inner = _if_else(f"({w} AS {d})", store("$="), bad)
        return _if_else(f"{src}->{reader}()", [f"{widest} {w} = $="] + inner, bad)
    if k == "bool":
        return _if_else(f"{src}->readBool()", store("$="), bad)
    if k == "number":
        return _if_else(f"{src}->readNumber()", store("$="), bad)
    if k == "string":
        return _if_else(f"{src}->readString()", store("$="), bad)
    if k == "textcell":
        if d == "char32":
            inner = _if_else(f"{w}->length() == 1", store(f"{w}[0]"), bad)
        else:
            inner = _if_else(f"({w} INTO {d})", store("$="), bad)
        return _if_else(f"{src}->readString()", [f"String {w} := $="] + inner, bad)
    if k == "cell":
        return _if_else(
            f"Fields.{_KERNEL_CELLS[d][1]}({src})", store("$="), ["RETURN (FAILURE($!))"]
        )
    if k == "complex":
        return _if_else(f"Fields.readComplex({src})", store("$="), ["RETURN (FAILURE($!))"])
    if k == "enum":
        spelled, cases = d
        chain: list = []
        for i, c in enumerate(cases):
            lead = "IF" if i == 0 else "ELSE IF"
            chain += (
                [f'{lead} {w}->equals("{c}") THEN {{']
                + ["    " + ln for ln in store(f"{spelled}.{c}")]
                + ["}"]
            )
        chain += ["ELSE {", "    " + bad[0], "}"]
        return _if_else(
            f"Fields.readEnumName({src}, IDENTITY({spelled}))",
            [f"String {w} := $="] + chain,
            ["RETURN (FAILURE($!))"],
        )
    if k == "class":
        child = f"autoChild{depth}"
        fill = [
            f"{d} {child} := CREATE {d}()",
            f"$? = {child}->reconstruct({src}, {mode})",
        ] + store(child)
        if depth > 0:
            return fill  # an Array element is never null here
        # JSON null is the field's EMPTY.
        return _if_else(f"{src}->readNull()", store("EMPTY", empty=True), fill)
    if k == "array":
        elem = d
        more = f"autoMore{depth}"
        loop = [f"boolean {more} = FALSE"] + _if_else(
            f"{src}->nextElement()", [f"{more} = $="], ["RETURN (FAILURE($!))"]
        )
        loop += [f"IF NOT {more} THEN {{", "    BREAK", "}"]
        loop += _read(elem, store, tname, fname, src, mode, depth + 1)
        return [f"$? = {src}->beginArray()", "REPEAT {"] + ["    " + ln for ln in loop] + ["}"]
    raise _CannotTravel(f"no read line for {k}")


def _store_field(f, kind):
    """Does:    builds how a read value lands in a field: assignment, or an append for an Array.
    When:    _reconstruct_body, per field.
    Expects: f: the FieldDecl. kind: its _kind result.
    Returns: a store function for _read: `append` for an Array, otherwise `assign`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    k, d = kind
    if k == "array":
        # `$=` is bound to a local before anything is done with it.
        elem = d

        def append(v):
            """Does:    writes an append of one element to the Array field; `$=` is bound to a local
                     first.
            When:    _read, as an Array field's store.
            Expects: v: the value expression.
            Returns: the lines; for `$=`, a declaration of `autoValue` (`:=` for a string, class or
                     kernel cell, `=` otherwise) and the append.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            if v != "$=":
                return [f"$? = .{f.name}->append({v})"]
            local = "autoValue"
            op = ":=" if elem[0] in ("string", "class", "cell") else "="
            return [
                f"{_spell(f.type.params[0])} {local} {op} $=",
                f"$? = .{f.name}->append({local})",
            ]

        return append
    op = ":=" if k in ("string", "class", "cell") else "="

    def assign(v, empty=False):
        """Does:    writes an assignment of a value to the field.
        When:    _read, as a non-Array field's store.
        Expects: v: the value expression. empty: True to write EMPTY instead.
        Returns: one line, `:=` for a string, class or kernel cell, `=` otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return [f".{f.name} = EMPTY"] if empty else [f".{f.name} {op} {v}"]

    return assign


def _reconstruct_body(
    tname: str, fields: list, tables, src: str, mode: str, has_restore: bool
) -> list:
    """Does:    writes the body of an AUTO `reconstruct`: empty each Array field INIT built, then
             loop over the stream's keys, reading each into its field and marking it seen, then
             check completeness.
    When:    source_for.
    Expects: tname: the class's name. fields: the travelling fields. tables: the SymbolTables. src,
             mode: the reconstructor and ParseMode parameters' names. has_restore: whether the class
             declares RESTORE.
    Returns: the source lines, ending in RETURN of RESTORE() or SUCCESS.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; _kind's and _read's _CannotTravel propagate.

    `nextField` answers the dataFields slot of the key the stream holds; a slot that does
    not travel (DERIVED / CONSTANT) has no arm and reaches `Fields.unknown`. The seen-set is
    indexed by slot, so it is an `int64[]` once the highest slot reaches 64.
    """
    lines = [f"REFERENCE Identity autoType =@ IDENTITY({tname})", f"$? = {src}->beginObject()"]
    for f in fields:
        k = _kind(f.type, tables)
        if k[0] == "array":
            # INIT already built the array: empty it rather than build a second one.
            lines += [
                f"IF .{f.name} IS VALID THEN {{",
                f"    .{f.name}->clear()",
                "}",
                "ELSE {",
                f"    .{f.name} := CREATE {_spell(f.type)}()",
                "}",
            ]
    # The seen-set is indexed by dataFields slot, so its width is the highest slot.
    seen_wide = bool(fields) and max(f.auto_data_index for f in fields) >= 64
    lines.append("int64[] autoSeen := CREATE()" if seen_wide else "int64 autoSeen = 0")
    loop = ["int32 autoIndex = 0"] + _if_else(
        f"{src}->nextField(autoType)", ["autoIndex = $="], ["RETURN (FAILURE($!))"]
    )
    loop += ["IF autoIndex == Fields.END_OF_OBJECT THEN {", "    BREAK", "}"]
    # nextField answers the dataFields slot of the key the stream holds; a slot that does
    # not travel (DERIVED / CONSTANT) has no arm and reaches Fields.unknown.
    for n, f in enumerate(fields):
        kind = _kind(f.type, tables)
        lead = "IF" if n == 0 else "ELSE IF"
        arm = _read(kind, _store_field(f, kind), tname, f.name, src, mode)
        loop += (
            [f"{lead} autoIndex == {f.auto_data_index} THEN {{"]
            + ["    " + ln for ln in arm]
            + ["}"]
        )
    if fields:
        loop += ["ELSE {", f"    $? = Fields.unknown({src}, {mode})", "}"]
    else:
        loop += [f"$? = Fields.unknown({src}, {mode})"]
    if seen_wide:
        loop.append("Fields.markWide(autoSeen, autoIndex)")
    else:
        loop.append("autoSeen = Fields.mark(autoSeen, autoIndex)")
    lines += ["REPEAT {"] + ["    " + ln for ln in loop] + ["}"]
    lines.append(
        f"$? = Fields.{'completeWide' if seen_wide else 'complete'}(autoSeen, autoType, {mode})"
    )
    lines.append("RETURN (RESTORE())" if has_restore else "RETURN (SUCCESS)")
    return lines


# ── the pass ─────────────────────────────────────────────────────────────────


def _param_names(m) -> list:
    """Does:    lists a method's parameter names.
    When:    source_for, so the generated method keeps the names the declaration wrote.
    Expects: m: a MethodDecl.
    Returns: the names; empty for none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return [getattr(p, "name", "") for p in (getattr(m, "params", None) or [])]


def _report(code: int, m, cls, detail: str) -> None:
    """Does:    reports one refusal at an AUTO method declaration and continues.
    When:    synthesize, for each failure source_for found.
    Expects: code: the diagnostic number. m: the AUTO method. cls: its class, for the file. detail:
             the message detail.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no CES engine is active.
    Errors:  E<code> as an error (stop_compilation=False); its RecoverableError is caught.
    """
    if ces._ces:
        try:
            ces._ces.report_error(
                code,
                getattr(cls, "source_file", "") or "",
                getattr(m, "line", 0) or 0,
                0,
                stop_compilation=False,
                detail=detail,
                at=m,
            )
        except ces.RecoverableError:
            pass


class _AutoRefused(Exception):
    """Every reason a class's AUTO codec cannot be generated: (code, method, detail)."""

    def __init__(self, failures):
        """Does:    carries every reason a class's AUTO codec cannot be generated.
        When:    source_for, when any field or the RESTORE check fails.
        Expects: failures: (code, method, detail) triples.
        Returns: nothing.
        Mutates: self: `failures`, and a message joining the details.
        Fails:   never.
        Errors:  never.
        """
        super().__init__("; ".join(d for (_c, _m, d) in failures))
        self.failures = failures


def source_for(cls, tables) -> "tuple[str, dict] | None":
    """Does:    writes the Envzn text of a class's AUTO codec methods.
    When:    synthesize, per class; tests/test_serde.py.
    Expects: cls: a ClassDecl. tables: the SymbolTables.
    Returns: (text, the AUTO methods it covers by name); None when the class declares no body-less
             AUTO `serialize` or `reconstruct`.
    Mutates: each travelling field's `auto_data_index` (through _wire_fields).
    Fails:   returns None for a class with no AUTO codec.
    Errors:  _AutoRefused, carrying every reason at once: a field with no line under its I.P code
             (E6101-E6104, E6107), and E6100 for an AUTO reconstruct on a CLASS that declares no
             RESTORE (I.P.c).
    """
    autos = {
        m.name: m
        for m in (getattr(cls, "methods", None) or [])
        if getattr(m, "is_auto", False)
        and m.name in ("serialize", "reconstruct")
        and not getattr(m, "body", None)
    }
    if not autos:
        return None
    fields = _wire_fields(cls, tables)
    # Every field must have a line, and every one that has none is reported — with
    # E6100 for an AUTO reconstruct on a CLASS that declares no RESTORE (I.P.c).
    failures = []
    if "reconstruct" in autos and not any(m.name == "RESTORE" for m in (cls.methods or [])):
        failures.append(
            (
                6100,
                autos["reconstruct"],
                f"{cls.name} has an AUTO reconstruct but declares no RESTORE (I.P.c)",
            )
        )
    for f in fields:
        try:
            _kind(f.type, tables)
        except _CannotTravel as why:
            at = next(iter(autos.values()))
            failures.append((why.code, at, f"{cls.name}.{f.name}: {why}"))
            for code, more in why.also:
                failures.append((code, at, f"{cls.name}.{f.name}: {more}"))
    if failures:
        raise _AutoRefused(failures)
    tname = cls.name
    out = []
    if "serialize" in autos:
        names = _param_names(autos["serialize"]) or ["s"]
        out.append(
            f"    METHOD serialize(MUTABLE REFERENCE Serializer {names[0]}) RETURNS STATUS {{"
        )
        body = ["STATUS autoStatus = SUCCESS"] + _expand(
            _serialize_body(tname, fields, tables, names[0])
        )
        out += ["        " + ln for ln in body]
        out.append("    }")
    if "reconstruct" in autos:
        names = _param_names(autos["reconstruct"]) + ["source", "mode"]
        has_restore = any(m.name == "RESTORE" for m in (cls.methods or []))
        out.append(
            "    MODIFY METHOD reconstruct(MUTABLE REFERENCE Reconstructor "
            f"{names[0]}, ParseMode {names[1]}) RETURNS STATUS {{"
        )
        body = ["STATUS autoStatus = SUCCESS"] + _expand(
            _reconstruct_body(tname, fields, tables, names[0], names[1], has_restore)
        )
        out += ["        " + ln for ln in body]
        out.append("    }")
    return "\n".join(out), autos


def synthesize(program, tables, parse_source) -> None:
    """Does:    fills every AUTO `serialize` / `reconstruct` body in the program from generated
             Envzn source, parsed into the method before run 1, so it is analyzed and lowered as
             ordinary code.
    When:    analyze/driver.analyze_program, before the resolution prefix.
    Expects: program: the module's Program. tables: its SymbolTables, or None. parse_source: the
             analysis context's parser, `(source, file name) -> Program`, or None.
    Returns: nothing.
    Mutates: each filled method: `body`, `is_auto` = False, `auto_synthesized` = True (IDENTITY
             still lists it as AUTO). Each refused method: `is_auto` = False and `auto_refused` =
             True, so the AUTO-clone check does not add a misleading E6066 after the real error.
    Fails:   does nothing without a parser or tables. A refused method keeps its empty body.
    Errors:  E6106, fatal, so the build fails, from serde_diagnostics._check_derived_declarations
             (DERIVED with nothing to compute it, I.P.d). E6100-E6104 and E6107 as errors, at the
             AUTO declaration, and the build continues. StopIteration if the parsed source lacks the
             class: a compiler bug.

    The generated lines keep their own numbering, under a file named for what they are: a
    diagnostic in one reads `<AUTO codecs of T>:12`. Stamping every node with the AUTO
    declaration's line instead made distinct statements look identical to a pass that keys
    on the line, and one of them was dropped.
    """
    if parse_source is None or tables is None:
        return
    # E6106 is a DECLARATION rule, true whether or not the type ever travels: DERIVED
    # on a STRUCT, or on a CLASS with no RESTORE, has nothing to compute it (I.P.d). It
    # is not part of the use-site pass, so it is called here.
    from compiler.analyze.serde_diagnostics import _check_derived_declarations

    _check_derived_declarations(program, getattr(program, "source_file", "") or "")
    module = getattr(program, "module_name", "") or "auto"
    for cls in getattr(program, "classes", None) or []:
        try:
            got = source_for(cls, tables)
        except _AutoRefused as refused:
            for code, m, detail in refused.failures:
                _report(code, m, cls, detail)
            # The refused methods stop being AUTO: the AUTO-clone check reads any
            # method still marked AUTO as an `AUTO clone` and would add a misleading
            # E6066 ("requires IMPLEMENTS Cloneable") after the real error.
            for m in cls.methods or []:
                if getattr(m, "is_auto", False) and m.name in ("serialize", "reconstruct"):
                    m.is_auto = False
                    m.auto_refused = True
            continue
        if got is None:
            continue
        text, autos = got
        src = f"MODULE {module}\n\nCLASS {cls.name} {{\n{text}\n}}\n"
        # The generated lines keep their own numbering, under a file named for what
        # they are: a diagnostic in one reads `<AUTO codecs of T>:12`. Stamping every
        # node with the AUTO declaration's line instead made distinct statements look
        # identical to a pass that keys on the line, and one of them was dropped.
        generated = parse_source(src, f"<AUTO codecs of {cls.name}>")
        gen_cls = next(c for c in generated.classes if c.name == cls.name)
        for gm in gen_cls.methods:
            m = autos.get(gm.name)
            if m is None:
                continue
            m.body = gm.body
            m.is_auto = False  # an ordinary body from here on
            m.auto_synthesized = True  # IDENTITY still lists AUTO (descriptors)
