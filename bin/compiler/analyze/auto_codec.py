# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/auto_codec.py — the AUTO `serialize` / `reconstruct` bodies.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.auto_codec
#
# Serde explicit-codecs design §4.4 / §4.6 (revised by Brian, 2026-10-21, at plan
# Phase 11): a type opts in with
#
#     AUTO METHOD serialize(MUTABLE REFERENCE Serializer s) RETURNS STATUS { }
#     AUTO MODIFY METHOD reconstruct(MUTABLE REFERENCE Reconstructor source, ParseMode mode) RETURNS STATUS { }
#
# and this module writes each body as ENVZN SOURCE — one line per field per direction,
# exactly what a developer could hand-write — which the analysis context's parser turns
# into the method's body BEFORE run 1. From there it is ordinary code: typed, checked,
# lowered and emitted like any method, so a generator slip is a located diagnostic, not
# a clang error. The rules live in the kernel's `NAMESPACE Fields`; the keys come from
# `IDENTITY(T).dataFields`, the one static instance (A13).
#
# What a field's TYPE decides is the only knowledge here: which typed put / read, or
# which `Fields` helper. A field that cannot travel is E6101 at the AUTO declaration
# (GROUP fields are deferred, Brian 2026-10-21; I.P).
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
    reported at the AUTO declaration (Phase 11.4): E6104 a REFERENCE field, E6102 an
    interface or abstract type, E6107 a collection other than `Array[E]` (a native
    `T[]`, an `Array` of `Array`, `Dictionary`, `Set`, …), E6103 a `Dictionary` key with
    no reversible text form (raised alongside its E6107), E6101 anything else."""

    def __init__(self, why: str, code: int = 6101, also=()):
        super().__init__(why)
        self.code = code
        self.also = tuple(also)  # further (code, why) for the same field


def _spell(t) -> str:
    ns = getattr(t, "namespace", None)
    params = getattr(t, "params", None) or []
    head = f"{ns}::{t.name}" if ns else t.name
    if params:
        head += "[" + ", ".join(_spell(p) for p in params) + "]"
    return head + ("[]" if getattr(t, "is_array", False) else "")


def _key(t):
    """A field type as the symbol tables' lookups take it: `(name, module)` when it
    is qualified by a module other than the kernel, else its bare name (Phase 8
    of 11, step 6b — the joined `ns::name` key is retired)."""
    ns = getattr(t, "namespace", None)
    return (t.name, ns) if ns and ns != "ENVZN" else t.name


def _kind(t, tables, in_array: bool = False) -> tuple:
    """(kind, detail) for a field type. Raises _CannotTravel with the reason and code."""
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
    """The fields that travel, in `IDENTITY(T).dataFields` order (ancestors first),
    neither DERIVED nor CONSTANT. Each carries `auto_data_index`, its slot in
    `IDENTITY(T).dataFields` (every field counted), so a key is named straight from the
    static facts: the generator settles which fields travel once, at compile time, and
    the codec never asks again per key."""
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
    """Statements that write `expr` (a field read or a loop element) to sink `s`."""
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
        # A class-typed value may be EMPTY: it travels as JSON null (Brian, 2026-10-21).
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
    return f'RETURN (Fields.mismatch("{tname}", "{fname}"))'


def _checked(expr: str) -> list:
    """`expr` (a STATUS call) with its FAILURE returned. `$?` would DISCARD it."""
    return [
        f"autoStatus = {expr}",
        "IF autoStatus IS FAILURE THEN {",
        "    RETURN (autoStatus)",
        "}",
    ]


def _expand(lines: list) -> list:
    """Every generated `$? = call` line as a checked call, indentation kept."""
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
    return (
        [f"IF {cond} THEN {{"]
        + ["    " + ln for ln in then]
        + ["}", "ELSE {"]
        + ["    " + ln for ln in otherwise]
        + ["}"]
    )


def _read(kind, store, tname: str, fname: str, src: str, mode: str, depth: int = 0) -> list:
    """Statements that read one value of `kind` from `src` and hand it to `store`, a
    function from a value expression to the statements that keep it."""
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
        # JSON null is the field's EMPTY (Brian, 2026-10-21).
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
    """How a read value lands in field `f`: assignment, or an append for an Array."""
    k, d = kind
    if k == "array":
        # `$=` is bound to a local before anything is done with it (Brian, 2026-10-21).
        elem = d

        def append(v):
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
        return [f".{f.name} = EMPTY"] if empty else [f".{f.name} {op} {v}"]

    return assign


def _reconstruct_body(
    tname: str, fields: list, tables, src: str, mode: str, has_restore: bool
) -> list:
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
    return [getattr(p, "name", "") for p in (getattr(m, "params", None) or [])]


def _report(code: int, m, cls, detail: str) -> None:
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
        super().__init__("; ".join(d for (_c, _m, d) in failures))
        self.failures = failures


def source_for(cls, tables) -> "tuple[str, dict] | None":
    """The Envzn text of `cls`'s AUTO codec methods, and which methods it covers;
    None when `cls` declares none. Raises _AutoRefused with every reason it cannot be
    generated (a field with no line, an AUTO reconstruct with no RESTORE)."""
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
    """Fill every AUTO `serialize` / `reconstruct` body in `program` from generated
    Envzn source, before run 1. A field that cannot travel is reported at the AUTO
    declaration under its I.P code (E6101–E6104, E6107), an AUTO reconstruct with no
    RESTORE is E6100, and the body stays empty."""
    if parse_source is None or tables is None:
        return
    # E6106 is a DECLARATION rule, true whether or not the type ever travels: DERIVED
    # on a STRUCT, or on a CLASS with no RESTORE, has nothing to compute it (I.P.d). It
    # ran inside the use-site pass that Phase 11.3 commented out, so it is called here.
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
