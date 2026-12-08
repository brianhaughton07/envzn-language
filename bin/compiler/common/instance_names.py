# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/instance_names.py — the names a template instance is known by.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.instance_names
#
# Backend-neutral renderings of a type symbol: the instance's FILE stem
# (`.hpp`, `.cpp` and `.ll` share one), its identifier encoding and the
# inverse, generic-method instance names, and `written_type`, the
# form a developer writes. It lives in `common/` because several stages need it —
# the C++ backend names the files, and the analyzer refuses a clash before any
# backend runs (E9063), since an emitter cannot diagnose.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import hashlib as _hashlib
import re as _re

_STEM_RUN = _re.compile(r"[^A-Za-z0-9]+")


def looks_like_instance(name: str) -> bool:
    """Does:    tells a template INSTANCE's symbol (`ENVZN:Equatable[ENVZN:BinaryWord]`) from
             a generic spelling (`Array<T>`, `Array[T]`) by its shape alone.
    When:    the stages that may not import the analyzer: evir/facts, evir/shape_queries._base,
             common/identity_facts._instance_symbol, and instance_template below.
    Expects: name: a str.
    Returns: True when `name` has a `[` with a `:` before it; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    An instance's head is always module-qualified; a generic edge's never is. The
    shape test only — `common/template_names.is_instance_name` parses it in full.
    """
    head, sep, _ = name.partition("[")
    return bool(sep) and ":" in head


def instance_file_stem(symbol: str) -> str:
    """Does:    names a template instance's generated files: `_<stem>_<hash4>`.
    When:    cxx_emit/names.instance_file_name and cxx_emit/instances.instances_of, naming the
             `.hpp`, `.cpp` and `.ll`; file_name_clashes below, before any backend runs.
    Expects: symbol: a type-instance symbol (`ENVZN:Array[ENVZN:String]`).
    Returns: `_`, the stem, `_`, then four hex digits of SHA-256(symbol). In the stem every
             run outside [A-Za-z0-9] becomes one `_`, a trailing `_` goes, and it is capped
             at 200 bytes; the hash separates the stems that collide (case variants,
             `_`-joins).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The leading `_` marks a generated file: E1020 bans it on every authored name.
    """
    stem = _STEM_RUN.sub("_", symbol).rstrip("_")[:200]
    return f"_{stem}_{_hashlib.sha256(symbol.encode()).hexdigest()[:4]}"


def file_name_clashes(symbols) -> list:
    """Does:    finds the instance symbols whose file names are equal under case-folding.
    When:    analyze/templates/crossmodule.report_file_name_clashes, which reports E9063 for
             each pair before any backend runs.
    Expects: symbols: an iterable of instance symbols.
    Returns: `[(first, second)]`, one pair for each symbol whose case-folded stem equals that
             of an earlier, different symbol; `first` is the first symbol seen with that
             stem. An empty list when nothing clashes; a repeated symbol is not a clash.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A clash is refused, never overwritten — a case-insensitive filesystem would write
    both to one file.
    """
    seen: dict = {}
    out: list = []
    for s in symbols:
        key = instance_file_stem(s).casefold()
        if key in seen and seen[key] != s:
            out.append((seen[key], s))
        else:
            seen.setdefault(key, s)
    return out


# ── The length-prefixed encoding, shared: type instances (`instance_identifier`,
# below) and generic-METHOD instances (`member_identifier` below) ────────────────
def _parse_symbol(text: str, i: int = 0):
    """Does:    parses one type symbol, `module:name[arg,arg]`, starting at `i`.
    When:    member_identifier, instance_identifier and written_type below, and itself for
             each argument; cxx_emit/emitter/dispatch.cxx_namespace and cxx_qualified.
    Expects: text: the symbol text. i: the index the symbol starts at (0 by default).
    Returns: `(module, name, args, end)`: module is None for an unqualified name (a
             primitive); args is a list of `(module, name, args)` triples, empty when there
             is no `[...]`; end is the index just past the symbol, which a caller compares
             with `len(text)` to refuse trailing text.
    Mutates: nothing.
    Fails:   never.
    Errors:  ValueError on an empty name or an unexpected character between arguments;
             IndexError when the text ends inside an unclosed `[`.
    """
    j = i
    while j < len(text) and text[j] not in ":[],":
        j += 1
    first, module, name = text[i:j], None, text[i:j]
    if not first:
        raise ValueError(f"empty name at {i} in {text!r}")
    if j < len(text) and text[j] == ":":
        k = j + 1
        while k < len(text) and text[k] not in ":[],":
            k += 1
        module, name, j = first, text[j + 1 : k], k
    args = []
    if j < len(text) and text[j] == "[":
        j += 1
        while True:
            m, n, a, j = _parse_symbol(text, j)
            args.append((m, n, a))
            if text[j] == ",":
                j += 1
                continue
            if text[j] == "]":
                j += 1
                break
            raise ValueError(f"unexpected {text[j]!r} in {text!r}")
    return module, name, args, j


_MANGLED_HEAD = _re.compile(r"_EV_IM(\d+)")


def instance_template(name: str) -> "tuple[str, str] | None":
    """Does:    reads the `(module, template)` of a template instance's name, in either
             spelling: the symbol `ENVZN:NativeArray[ENVZN:String]`, or the C++ identifier
             the emitter writes, `_EV_IM5ENVZN11NativeArrayAM5ENVZN6StringE` (`_EV_I` +
             `_encode`).
    When:    evir/shape_queries.is_array_backing, evir/build_ir/normalize_shapes,
             debug_dump._source_name and _written_name, and type_inference._instance_copy.
    Expects: name: a str; "" is accepted.
    Returns: `(module, template)`, e.g. `("ENVZN", "NativeArray")`; None for anything that is
             not an instance.
    Mutates: nothing.
    Fails:   returns None for a non-instance. An identifier is read only as far as its
             module and template, so a malformed tail goes unnoticed.
    Errors:  never.
    """
    if looks_like_instance(name):
        head = name.partition("[")[0]
        module, _, tmpl = head.rpartition(":")
        return module, tmpl
    m = _MANGLED_HEAD.match(name or "")
    if m is None:
        return None
    i, n = m.end(), int(m.group(1))
    module, i = name[i : i + n], i + n
    j = i
    while j < len(name) and name[j].isdigit():
        j += 1
    if j == i:
        return None
    n = int(name[i:j])
    return module, name[j : j + n]


def _encode(module, name, args) -> str:
    """Does:    writes one parsed type symbol in the length-prefixed encoding.
    When:    instance_identifier and member_identifier below, and itself for each argument.
    Expects: module: the symbol's module, or None for a bare primitive. name: its name,
             `Outer$Inner` for a nested type. args: `(module, name, args)` triples as
             _parse_symbol gives them.
    Returns: a primitive as `<len><name>` (`5int32`); a module type as
             `M<len><module><len><head>`, an `N<len><part>` per nested segment, then
             `A<args>E` when it has arguments. The caller adds the `_EV_I` or `_EV_IN` head.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if module is None:
        # A bare primitive. A C-ABI type (`C.size_t`) or an UNSAFE one (`UNSAFE.HANDLE`)
        # writes its `.` as `_`, which a C++ identifier allows:
        # `8C_size_t`, `13UNSAFE_HANDLE`. No other primitive's name starts `C_` or
        # `UNSAFE_`, so the decoder restores the `.`.
        name = name.replace(".", "_")
        return f"{len(name)}{name}"
    head, *nested = name.split("$")  # `Outer$Inner` → N-segments
    out = f"M{len(module)}{module}{len(head)}{head}" + "".join(f"N{len(n)}{n}" for n in nested)
    if args:
        out += "A" + "".join(_encode(*a) for a in args) + "E"
    return out


def member_identifier(method: str, arg_symbols) -> str:
    """Does:    names a generic method's instance: `echo[int32]` → `_EV_IN4echoA5int32E`.
    When:    analyze/templates/methods: instantiate_method and _request_class_member.
    Expects: method: the generic member's name. arg_symbols: its type arguments, each a whole
             type symbol (`ENVZN:String`, `int32`).
    Returns: `_EV_IN<len><method>A<args>E`, each argument in the length-prefixed encoding.
    Mutates: nothing.
    Fails:   never.
    Errors:  ValueError when an argument is not a whole type symbol; _parse_symbol's
             ValueError or IndexError propagates for a malformed one.

    Scoped by its owner (a member of the class, a function of the namespace), so it carries
    the member and its arguments only, each argument in the length-prefixed encoding —
    reversible (`member_display`), and no authored name starts with `_` (E1020).
    """
    out = f"_EV_IN{len(method)}{method}A"
    for sym in arg_symbols:
        module, name, args, end = _parse_symbol(sym)
        if end != len(sym):
            raise ValueError(f"not a type symbol: {sym!r}")
        out += _encode(module, name, args)
    return out + "E"


def is_member_identifier(name: str) -> bool:
    """Does:    tells whether `name` is a generic method's instance name (`_EV_IN…`).
    When:    common/template_names: is_member_instance, authored_name and shown;
             analyze/native_array_surface._generic_name.
    Expects: name: any value.
    Returns: True for a str that starts `_EV_IN`; False otherwise, a non-str included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return isinstance(name, str) and name.startswith("_EV_IN")


def member_display(ident: str) -> str:
    """Does:    decodes a generic-method instance name into how a developer reads it:
             `echo[int32]`, `row[Array[String]]` — modules dropped, as
             `template_names.display` shows a type instance.
    When:    common/template_names: authored_name and shown.
    Expects: ident: a member identifier, `_EV_IN…`. The prefix is skipped, not checked;
             is_member_identifier is the check.
    Returns: `<method>[<arg>, <arg>]`, a nested type as `Outer$Inner`. A C-ABI or UNSAFE
             argument keeps its encoded `_` (`C_size_t`).
    Mutates: nothing.
    Fails:   never.
    Errors:  ValueError when no `A` follows the method name, or a length prefix is missing;
             IndexError on a truncated identifier.
    """
    i = 6

    def num(j):
        """Does:    reads the decimal length prefix at `j`.
        When:    take, for every length-prefixed name.
        Expects: j: an index into `ident`.
        Returns: `(length, index past the digits)`.
        Mutates: nothing.
        Fails:   never.
        Errors:  ValueError when no digit is at `j`; IndexError when the digits run to the end
                 of `ident`.
        """
        k = j
        while ident[k].isdigit():
            k += 1
        return int(ident[j:k]), k

    def take(j):
        """Does:    reads one length-prefixed name at `j`.
        When:    member_display for the method name, and typ for every name it reads.
        Expects: j: the index of the name's length prefix.
        Returns: `(name, index past the name)`.
        Mutates: nothing.
        Fails:   a length past the end of `ident` yields a short name.
        Errors:  none of its own; num's ValueError or IndexError propagates.
        """
        n, k = num(j)
        return ident[k : k + n], k + n

    def typ(j):
        """Does:    decodes one type argument at `j` into its display form.
        When:    member_display for each argument, and itself for nested arguments.
        Expects: j: the index of the argument's encoding.
        Returns: `(text, index past the argument)`: a primitive's name as encoded, or a module
                 type's name without its module (`Outer$Inner` when nested), followed by
                 `[a, b]` when it has arguments.
        Mutates: nothing.
        Fails:   never.
        Errors:  IndexError when an argument list has no closing `E`; take's ValueError or
                 IndexError propagates.
        """
        if ident[j] != "M":
            return take(j)
        _module, j = take(j + 1)
        name, j = take(j)
        while j < len(ident) and ident[j] == "N":
            part, j = take(j + 1)
            name += "$" + part
        if j < len(ident) and ident[j] == "A":
            j += 1
            args = []
            while ident[j] != "E":
                a, j = typ(j)
                args.append(a)
            name += "[" + ", ".join(args) + "]"
            j += 1
        return name, j

    method, i = take(i)
    if ident[i] != "A":
        raise ValueError(f"not a member identifier: {ident!r}")
    i += 1
    args = []
    while ident[i] != "E":
        a, i = typ(i)
        args.append(a)
    return f"{method}[{', '.join(args)}]"


def instance_identifier(symbol: str) -> str:
    """Does:    names a type instance as a C++ identifier:
             `ENVZN:Array[ENVZN:String]` → `_EV_IM5ENVZN5ArrayAM5ENVZN6StringE`.
    When:    cxx_emit/instances.instances_of and _native_array_fields,
             cxx_emit/type_lowering.native_array_instance_of, and cxx_emit/emitter's
             dispatch, decl_init and expr_index_create; dispatcher_name in
             common/dispatch_names.
    Expects: symbol: a whole, module-qualified type symbol.
    Returns: `_EV_I` followed by the symbol's length-prefixed encoding.
    Mutates: nothing.
    Fails:   never.
    Errors:  ValueError when `symbol` has trailing text or no module; _parse_symbol's
             ValueError or IndexError propagates for a malformed one.

    A length prefix consumes exactly its identifier, so an `N`, `A` or `E` inside a name
    never misparses, and the encoding is reversible (`symbol_of_identifier`). Unlike the file
    stem it cannot collide: two modules' classes merging silently in one link is the failure
    it exists to prevent. It lives in common because a dispatcher's name is built from it,
    and every backend must name it alike.
    """
    module, name, args, end = _parse_symbol(symbol)
    if end != len(symbol) or module is None:
        raise ValueError(f"not a type symbol: {symbol!r}")
    return "_EV_I" + _encode(module, name, args)


def symbol_of_identifier(ident: str) -> str:
    """Does:    decodes a type-instance identifier back to the type symbol it encodes — the
             inverse of instance_identifier above.
    When:    common/dispatch_names: unrename and owner_symbol;
             cxx_emit/type_lowering.native_array_symbol;
             common/identity_facts._instance_symbol; evir/build_ir/stamp_symbols._display_names.
    Expects: ident: an identifier starting `_EV_I`.
    Returns: the type symbol, `ENVZN:Array[ENVZN:String]`; a C-ABI or UNSAFE primitive gets its
             `.` back (`C_size_t` → `C.size_t`).
    Mutates: nothing.
    Fails:   never.
    Errors:  ValueError when `ident` does not start `_EV_I`, has trailing text, or lacks a
             length prefix; IndexError on a truncated identifier. unrename relies on both to
             find the longest prefix that decodes.

    Moved here from `cxx_emit/names.py` so the analyzer can read an instance back without
    importing a backend.
    """
    if not ident.startswith("_EV_I"):
        raise ValueError(f"not an instance identifier: {ident!r}")

    def num(i):
        """Does:    reads the decimal length prefix at `i`.
        When:    take, for every length-prefixed name.
        Expects: i: an index into `ident`.
        Returns: `(length, index past the digits)`.
        Mutates: nothing.
        Fails:   never.
        Errors:  ValueError when no digit is at `i`; IndexError when the digits run to the end
                 of `ident`.
        """
        j = i
        while ident[j].isdigit():
            j += 1
        return int(ident[i:j]), j

    def take(i):
        """Does:    reads one length-prefixed name at `i`.
        When:    typ, for every module and name it reads.
        Expects: i: the index of the name's length prefix.
        Returns: `(name, index past the name)`.
        Mutates: nothing.
        Fails:   a length past the end of `ident` yields a short name.
        Errors:  none of its own; num's ValueError or IndexError propagates.
        """
        n, j = num(i)
        return ident[j : j + n], j + n

    def typ(i):
        """Does:    decodes one encoded type at `i` into its type symbol.
        When:    symbol_of_identifier for the whole identifier (from index 5, past `_EV_I`), and
                 itself for each argument.
        Expects: i: the index of the type's encoding.
        Returns: `(symbol, index past the type)`: a primitive's name, with a `C_` or `UNSAFE_`
                 head turned back into `C.` or `UNSAFE.`; or `module:name`, `Outer$Inner` when
                 nested, followed by `[a,b]` when it has arguments.
        Mutates: nothing.
        Fails:   never.
        Errors:  IndexError when an argument list has no closing `E`; take's ValueError or
                 IndexError propagates.
        """
        if ident[i] != "M":
            name, i = take(i)
            # a C-ABI or UNSAFE primitive wrote its `.` as `_` (`C_size_t` → `C.size_t`)
            for prefix in ("C", "UNSAFE"):
                if name.startswith(prefix + "_"):
                    return prefix + "." + name[len(prefix) + 1 :], i
            return name, i
        module, i = take(i + 1)
        name, i = take(i)
        while i < len(ident) and ident[i] == "N":
            part, i = take(i + 1)
            name += "$" + part
        args = []
        if i < len(ident) and ident[i] == "A":
            i += 1
            while ident[i] != "E":
                a, i = typ(i)
                args.append(a)
            i += 1
        return f"{module}:{name}" + (f"[{','.join(args)}]" if args else ""), i

    out, end = typ(5)
    if end != len(ident):
        raise ValueError(f"trailing text in {ident!r}")
    return out


# ── The written form: how a developer writes the type a symbol names ──────────
# One renderer behind both `common/template_names.display` (diagnostics) and IDENTITY's
# `fullname` / `type`, so the two can never disagree. It is
# computed by the compiler from the symbol alone. A 1-D array is `elem[]`; a
# runtime N-D array is its rank spine, `elem[,]` / `elem[,,]` (I.J.i(o)), named
# `NdArray<rank>` in an instance symbol because the rank is part of the type. A
# fixed array never reaches a symbol: it cannot be a type argument
# (template_names.FixedArrayArgumentError).
_ND_SELECTOR_PREFIX = "NdArray"


def written_type(symbol: str, qualified: bool = True) -> str:
    """Does:    renders a type symbol as a developer writes it: `Cell[float64[,]]`, or with
             `qualified` the module-qualified spelling IDENTITY reports,
             `idp::Cell[float64[,]]` (a primitive is never qualified, `ENVZN::String` is).
    When:    common/template_names.display (diagnostics, unqualified);
             common/identity_facts: render_typeref, render_resolved and _decl_spelling
             (IDENTITY); evir/build_ir: debug_dump._written_name and
             stamp_symbols._display_names.
    Expects: symbol: a whole type symbol. qualified: True to prefix each module type with
             `<module>::`.
    Returns: the written form; `ENVZN:NativeArray[T]` as `T[]`, and `ENVZN:NdArray<rank>[T]`
             as `T[,]` with rank - 1 commas.
    Mutates: nothing.
    Fails:   never.
    Errors:  ValueError when `symbol` has trailing text; _parse_symbol's ValueError or
             IndexError propagates for a malformed one.
    """
    module, name, args, end = _parse_symbol(symbol)
    if end != len(symbol):
        raise ValueError(f"trailing text in {symbol!r}")
    return _written(module, name, args, qualified)


def _written(module, name, args, qualified: bool) -> str:
    """Does:    renders one parsed symbol, and its arguments, in the written form.
    When:    written_type above, and itself, through arg, for each argument.
    Expects: module, name, args: the first three fields of a _parse_symbol result.
             qualified: as for written_type.
    Returns: `elem[]` for an `ENVZN:NativeArray`, `elem[,]` (rank - 1 commas) for an
             `ENVZN:NdArray<rank>`; else the name, `<module>::name` when qualified and the
             type has a module, followed by `[a, b]` when it has arguments.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """

    def arg(a) -> str:
        """Does:    renders one `(module, name, args)` argument triple.
        When:    _written, for an array's element and for each type argument.
        Expects: a: a `(module, name, args)` triple.
        Returns: its written text, under the enclosing call's `qualified`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        m, n, aa = a
        return _written(m, n, aa, qualified)

    if module == "ENVZN" and len(args) == 1:
        if name == "NativeArray":
            return arg(args[0]) + "[]"
        if name.startswith(_ND_SELECTOR_PREFIX) and name[len(_ND_SELECTOR_PREFIX) :].isdigit():
            rank = int(name[len(_ND_SELECTOR_PREFIX) :])
            return arg(args[0]) + "[" + "," * (rank - 1) + "]"
    head = f"{module}::{name}" if (qualified and module) else name
    if args:
        head += "[" + ", ".join(arg(a) for a in args) + "]"
    return head
