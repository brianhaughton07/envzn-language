# compiler/common/c_catalog.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The C signature catalog check: a FOREIGN BIND against the C it names.

Design: docs/specifications-drafted/c-signature-catalog-design.md §5. The catalog is
`<module>/build/c-catalog.json`, written by `epm/tools/c_catalog.py` before evc runs.
The driver loads it; this module only compares. Like `foreign_bounds`, it takes its
own small description of a binding, so it is pure and imports no phase: the analyzer
adapts its AST to `BindSig`, and the tests write signatures by hand.

Values are compared by ABI (width and signedness), pointers by exact type (§5):

  E2161 NOT_IN_CATALOG  the name is in no list: the catalog predates the binding
  E2162 ARITY           a parameter count that differs, or a return where C has none
  E2163 SCALAR          C takes a scalar and the binding's differs in width or sign
  E2164 POINTER         C takes a pointer and the binding's crosses as another type
  E2165 WIDE_VOID       a wider array than a byte array crosses as `void *`
  E2166 VARIADIC        a variadic tail argument that C promotes (an int narrower than
                        `int`, a float): the callee would read another width
  E2167 CONSTANT        a FOREIGN BIND CONSTANT is missing, or does not fit its type

A name the catalog lists as `unresolved` is a C++ function; it is never reported
(Brian, 2026-10-20: the list is the worklist for moving off C++). Three rules carry
no code and are recorded only for the census: a read array or String against a
non-const pointer (wrinkle 9), a LOAD array against a const pointer, and a C or
Envzn type the check does not model.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from compiler.common import primitives
from compiler.common.foreign_bounds import Shape

# 3 (2026-12-02): `layouts` carries each declared field's canonical C type, `types`, which
# check_field compares (foreign-scalar-type-design P4).
SCHEMA = 3


class Rule(Enum):
    NOT_IN_CATALOG = (2161, "not-in-catalog")
    ARITY = (2162, "arity")
    SCALAR = (2163, "scalar")
    POINTER = (2164, "pointer")
    WIDE_VOID = (2165, "wide-void")
    VARIADIC = (2166, "variadic")
    CONSTANT = (2167, "constant")
    READ_INTO_MUTABLE = (None, "read-into-mutable")
    LOAD_INTO_CONST = (None, "load-into-const")
    UNCHECKED = (None, "unchecked")

    @property
    def code(self) -> int | None:
        """Does:    gives the rule's diagnostic number.
        When:    Finding.code, which every reader of a finding goes through.
        Expects: nothing; it reads the member's value.
        Returns: the E-code as an int (2161 to 2167); None for the census-only rules
                 READ_INTO_MUTABLE, LOAD_INTO_CONST and UNCHECKED.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.value[0]

    @property
    def label(self) -> str:
        """Does:    gives the rule's census label.
        When:    driver/c_catalog.write_census, writing one row per finding.
        Expects: nothing; it reads the member's value.
        Returns: the kebab-case label (`not-in-catalog`, `read-into-mutable`, ...).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.value[1]


def envzn_c_name(module: str, name: str) -> str:
    """Does:    spells the C name of an Envzn STRUCT or UNION: `_EV_<module>_<name>`.
    When:    cxx_emit/kernel_headers, which defines the type under that name, and
             analyze/foreign_bind_diagnostics.check_against_c_catalog, which compares a binding
             against C's prototype.
    Expects: module: the Envzn module's name. name: the STRUCT or UNION name.
    Returns: the C name, e.g. `_EV_ENVZN_EvArr`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    One spelling for the header that defines the type and the check that compares a
    binding against C's prototype.
    """
    return f"_EV_{module}_{name}"


@dataclass(frozen=True)
class BindArg:
    """One parameter or the return of a binding. `type_name` is the Envzn spelling
    (`int32`, `C.size_t`, `String`, `UNSAFE.HANDLE`, a FOREIGN_TYPE name); for an
    array it is the element. `aggregate` is the C type an Envzn STRUCT or UNION is
    (`struct _EV_ENVZN_EvArr`), and `ref` how it is lent: "read" (REFERENCE, a const
    pointer), "write" (MUTABLE REFERENCE, a pointer), or "" (not by reference)."""

    name: str
    type_name: str
    shape: Shape
    is_load: bool
    aggregate: str = ""
    ref: str = ""


@dataclass(frozen=True)
class BindSig:
    name: str
    params: tuple[BindArg, ...]
    returns: BindArg | None  # None: no RETURNS, the result is discarded
    owned_return: bool = False  # `$*` / `$(freer)`


@dataclass(frozen=True)
class ConstSig:
    name: str
    type_name: str


@dataclass(frozen=True)
class Finding:
    rule: Rule
    name: str  # the bound C name
    index: int | None  # parameter index, -1 for the return, None for the binding
    detail: str

    @property
    def code(self) -> int | None:
        """Does:    gives the diagnostic number of the finding's rule.
        When:    analyze/foreign_bind_diagnostics.check_against_c_catalog, which reports a coded
                 finding and skips an uncoded one, and driver/c_catalog.write_census.
        Expects: nothing; it reads `rule`.
        Returns: `rule.code`: an int, or None for a census-only rule.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.rule.code


# ── the C side ────────────────────────────────────────────────────────────────

_QUALIFIERS = {"const", "volatile"}
_C_FLOATS = {"float", "double", "long double"}


@dataclass(frozen=True)
class _CType:
    base: str  # qualifiers removed: "void", "int", "struct __sFILE"
    depth: int  # pointer levels
    const_pointee: bool  # the pointed-at type is const
    text: str  # as the catalog spells it


def _c_type(text: str) -> _CType:
    """Does:    parses a C type spelling into its base type, pointer depth and whether the
             pointed-at type is const.
    When:    _same_type, _check_position and check_bind.
    Expects: text: a C type as the catalog spells it.
    Returns: a _CType: `base` with `const`/`volatile` removed, `depth` the number of `*`,
             `const_pointee` True when `const` appears before the first `*`, and `text` with its
             whitespace collapsed.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    t = " ".join(text.split())
    depth = t.count("*")
    head = t.split("*", 1)[0] if depth else t
    words = head.split()
    const = "const" in words
    base = " ".join(w for w in words if w not in _QUALIFIERS)
    return _CType(base, depth, const, t)


def _same_type(a: str, b: str) -> bool:
    """Does:    tests whether two canonical C types are the same, ignoring qualifiers and spacing.
    When:    _check_position, comparing a FOREIGN_TYPE, aggregate or UNSAFE pointee with C's type.
    Expects: a, b: C type spellings.
    Returns: True when the base types and pointer depths agree; constness is not compared.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ca, cb = _c_type(a), _c_type(b)
    return ca.base == cb.base and ca.depth == cb.depth


# ── the Envzn side ────────────────────────────────────────────────────────────

_BYTE_ELEMENTS = {"binary", "int8", "uint8", "char8"}
# A char crosses as the unsigned integer of its width; `char16_t` and `char32_t`
# have no `lowerings` entry, and their prototypes canonicalize to these.
_ELEMENT_LOWERING = {"char16": "uint16_t", "char32": "uint32_t", "boolean": "_Bool"}
_UNSAFE_POINTEE = {"UNSAFE.MUTEX": "pthread_mutex_t", "UNSAFE.CONDVAR": "pthread_cond_t"}
_INT_KINDS = {"signed_int", "unsigned_int"}


def _element_c(elem: str, catalog: Mapping) -> str | None:
    """Does:    finds the canonical C type an array of `elem` points at.
    When:    _check_position, for a native-array parameter.
    Expects: elem: the array's element type spelling. catalog: the module's loaded C catalog.
    Returns: the C type, put through the catalog's `lowerings`: `uint16_t` for `char16`, `uint32_t`
             for `char32`, `_Bool` for `boolean`, otherwise primitives.ffi_c_pointee's answer; None
             when `elem` is not a primitive.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A char crosses as the unsigned integer of its width: `char16_t` and `char32_t` have
    no `lowerings` entry, and their prototypes canonicalize to those integers.
    """
    spelled = _ELEMENT_LOWERING.get(elem) or primitives.ffi_c_pointee(elem)
    if spelled is None:
        return None
    return catalog.get("lowerings", {}).get(spelled, spelled)


def _scalar_abi(type_name: str, catalog: Mapping) -> tuple[int, bool | None, bool] | None:
    """Does:    describes an Envzn scalar's ABI: its width, its sign and whether it is a float.
    When:    _check_position, _check_variadic_tail and check_constant.
    Expects: type_name: an Envzn type spelling. catalog: the module's loaded C catalog.
    Returns: (bits, signed, is_float). `signed` is None where Envzn defines no sign (chars,
             `binary`, `boolean`). A `C.*` type reads its width and sign from the catalog's
             `scalars`; `boolean` reads `_Bool`'s width there, 8 when absent. None when the name is
             not an active primitive, is a `C.*` type the catalog has no scalar for, or has no
             scalar ABI here (`number`, `opaque`, ...).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; a KeyError from a `scalars` entry without `bits` or `signed` (a
             malformed catalog) propagates.
    """
    p = primitives.get(type_name)
    if p is None or p.state != "active":
        return None
    if p.kind == "c_abi":
        c = catalog.get("lowerings", {}).get(p.cpp or "", p.cpp or "")
        s = catalog.get("scalars", {}).get(c)
        return None if s is None else (s["bits"], s["signed"], False)
    if p.kind in _INT_KINDS and p.bit_width:
        return (p.bit_width, p.kind == "signed_int", False)
    if p.kind == "float" and p.bit_width:
        return (p.bit_width, True, True)
    if p.kind in ("char", "binary") and p.bit_width:
        return (p.bit_width, None, False)
    if p.kind == "boolean":
        bits = catalog.get("scalars", {}).get("_Bool", {}).get("bits", 8)
        return (bits, None, False)
    return None


def _c_scalar_abi(c: _CType, catalog: Mapping) -> tuple[int, bool, bool] | None:
    """Does:    describes a C scalar type's ABI: its width, its sign and whether it is a float.
    When:    _check_position, comparing a scalar or a LOAD scalar's pointee.
    Expects: c: the parsed C type. catalog: the module's loaded C catalog.
    Returns: (bits, signed, is_float) from the catalog's `scalars`; None for a pointer or a type the
             catalog does not list.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; a KeyError from a `scalars` entry without `bits` or `signed` (a
             malformed catalog) propagates.
    """
    if c.depth:
        return None
    s = catalog.get("scalars", {}).get(c.base)
    if s is None:
        return None
    return (s["bits"], s["signed"], c.base in _C_FLOATS)


def _abi_agrees(env: tuple[int, bool | None, bool], c: tuple[int, bool, bool]) -> bool:
    """Does:    tests whether an Envzn scalar and a C scalar cross with the same ABI.
    When:    _check_position, for a scalar and for a LOAD scalar's pointee.
    Expects: env: an Envzn ABI from _scalar_abi. c: a C ABI from _c_scalar_abi.
    Returns: True when the widths and float-ness agree and so does the sign, the sign being skipped
             when Envzn defines none or C's type is a float; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if env[0] != c[0] or env[2] != c[2]:
        return False
    return env[1] is None or c[2] or env[1] == c[1]


def spelling_key(t: str) -> str:
    """Does:    gives one spelling per C type, whatever the spacing: `FILE*` and `FILE *` are both
             `FILE *`.
    When:    _canonical_foreign, keying a FOREIGN_TYPE's spelling into the catalog's `types`. The
             generator keys `types` the same way (epm/tools/c_catalog.spelling_key).
    Expects: t: a C type spelling.
    Returns: the spelling with whitespace collapsed, the stars joined to each other, and one space
             before the first star (`char**` -> `char **`).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    t = re.sub(r"\s*\*\s*", "*", " ".join(t.split()))
    return re.sub(r"(?<=[^*\s])\*", " *", t, count=1)


def _canonical_foreign(
    type_name: str, foreign_types: Mapping[str, str | None], catalog: Mapping
) -> str | None:
    """Does:    finds the canonical C type a FOREIGN_TYPE BIND name stands for.
    When:    _check_position, for a FOREIGN_TYPE argument and for a function-pointer parameter.
    Expects: type_name: an Envzn type spelling. foreign_types: each FOREIGN_TYPE BIND name in scope
             mapped to its C spelling, None for the opaque form. catalog: the module's loaded C
             catalog.
    Returns: the catalog's canonical spelling for the type's spelling_key, or the key itself when
             the catalog does not list it; None when `type_name` is not a FOREIGN_TYPE or is the
             opaque form.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    spelled = foreign_types.get(type_name)
    if spelled is None:
        return None
    spelled = spelling_key(spelled)
    return catalog.get("types", {}).get(spelled, spelled)


def classify_foreign(spelling: str, catalog: Mapping) -> str:
    """Does:    decides the category of a concrete FOREIGN_TYPE BIND from the platform's catalog:
             "scalar", "aggregate", "pointer" or "unknown".
    When:    _check_position, before comparing a FOREIGN_TYPE argument with C's type; the category
             is the catalog's, never the spelling's (foreign-scalar-type-design.md §3).
    Expects: spelling: the C text the FOREIGN_TYPE BIND declares (`nfds_t`, `SSL *`). catalog: the
             module's loaded C catalog.
    Returns: on the canonical type (`types[spelling_key(spelling)]`, else the key itself):
             "pointer" when it holds `(` or `*` (a function pointer hidden by a typedef included);
             "scalar" when, qualifiers removed, it is a key of `scalars` or a C `enum`; "aggregate"
             when the catalog resolved the spelling to anything else (a struct, union, array, or
             an anonymous-struct typedef such as glibc's `__sigset_t`); "unknown" otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    key = spelling_key(spelling)
    types = catalog.get("types", {})
    canon = types.get(key, key)
    if "(" in canon or "*" in canon:
        return "pointer"
    base = " ".join(w for w in canon.split() if w not in _QUALIFIERS)
    if base in catalog.get("scalars", {}) or base.startswith("enum "):
        return "scalar"
    if key in types:
        return "aggregate"
    return "unknown"


def _foreign_scalar_abi(
    type_name: str, foreign_types: Mapping[str, str | None], catalog: Mapping
) -> tuple[str, tuple[int, bool, bool] | None] | None:
    """Does:    describes a FOREIGN_TYPE the catalog classifies as a scalar: its canonical C type
             and that type's ABI.
    When:    _check_position, for a foreign scalar by value, returned, or under LOAD.
    Expects: type_name: an Envzn type spelling. foreign_types: each FOREIGN_TYPE BIND name in scope
             mapped to its C spelling, None for the opaque form. catalog: the module's loaded C
             catalog.
    Returns: (canon, abi), abi being (bits, signed, is_float) from _c_scalar_abi, or None for a C
             enum the catalog's `scalars` does not list; None when `type_name` is not a FOREIGN_TYPE,
             is opaque, or classify_foreign does not say "scalar".
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; a KeyError from a malformed catalog `scalars` entry propagates.
    """
    spelled = foreign_types.get(type_name)
    if spelled is None or classify_foreign(spelled, catalog) != "scalar":
        return None
    canon = _canonical_foreign(type_name, foreign_types, catalog) or spelled
    return canon, _c_scalar_abi(_c_type(canon), catalog)


def check_field(
    spelling: str,
    field: str,
    env_type: str,
    catalog: Mapping,
    foreign_types: Mapping[str, str | None],
) -> "Finding | None":
    """Does:    compares one field a FOREIGN_TYPE body declares with the C type C gives it.
    When:    analyze/foreign_bind_diagnostics.check_against_c_catalog, for each declared field.
    Expects: spelling: the FOREIGN_TYPE's C text (`struct timeval`). field: the C member name.
             env_type: the Envzn type the body declares it with. catalog: the module's loaded C
             catalog (schema 3). foreign_types: each FOREIGN_TYPE BIND name in scope mapped to
             its C spelling.
    Returns: a SCALAR Finding (E2163) when C's type is a scalar and the declared type is a scalar
             of another width or sign; None when they agree, or when either side has no scalar
             ABI to compare (a struct-typed field, a field C does not have).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; a KeyError from a malformed catalog `scalars` entry propagates.

    The rule a parameter follows, applied to a field: by width and sign, never by spelling.
    `int32 tv_usec` is right on Darwin and wrong on glibc, where `suseconds_t` is a `long`.
    """
    layouts = catalog.get("layouts") or {}
    layout = layouts.get(spelling) or layouts.get(spelling_key(spelling))
    c_text = ((layout or {}).get("types") or {}).get(field)
    if not c_text:
        return None
    c_abi = _c_scalar_abi(_c_type(c_text), catalog)
    if c_abi is None:
        return None
    foreign = _foreign_scalar_abi(env_type, foreign_types, catalog)
    if foreign is not None:
        canon, env_abi = foreign
        if env_abi is None or _abi_agrees(env_abi, c_abi):
            return None
        what = f"`{env_type}` is {_abi_text(canon, env_abi)}"
    else:
        plain = _scalar_abi(env_type, catalog)
        if plain is None or _abi_agrees(plain, c_abi):
            return None
        sign = "" if plain[1] is None else ("signed " if plain[1] else "unsigned ")
        what = f"`{env_type}` is a {plain[0]}-bit {sign}{'float' if plain[2] else 'integer'}"
    return Finding(
        Rule.SCALAR,
        f"{spelling}.{field}",
        None,
        f"field `{field}`: {what}; C declares `{c_text}` ({c_abi[0]}-bit)",
    )


def _abi_text(canon: str, abi: tuple[int, bool, bool] | None) -> str:
    """Does:    spells a C scalar and its width for a finding: "`unsigned int` (32-bit)".
    When:    _check_position, wording a foreign scalar's finding.
    Expects: canon: the C type. abi: its ABI from _c_scalar_abi, or None.
    Returns: the backquoted type, followed by its width when the ABI is known.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return f"`{canon}`" + ("" if abi is None else f" ({abi[0]}-bit)")


def _describe(arg: BindArg) -> str:
    """Does:    spells a binding argument the way a finding names it: `LOAD int32[]`.
    When:    _check_position, for every finding's text.
    Expects: arg: the BindArg.
    Returns: the type name, prefixed `LOAD ` when the argument is a LOAD and suffixed `[]` when it
             is not a scalar.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    load = "LOAD " if arg.is_load else ""
    suffix = "[]" if arg.shape is not Shape.SCALAR else ""
    return f"{load}{arg.type_name}{suffix}"


def _where(index: int) -> str:
    """Does:    names a binding position for a finding's text.
    When:    _check_position and _check_variadic_tail.
    Expects: index: the 0-based parameter index, negative for the return.
    Returns: "the return" for a negative index; otherwise "parameter N", counting from 1.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return "the return" if index < 0 else f"parameter {index + 1}"


# ── one position ──────────────────────────────────────────────────────────────


def _check_position(
    name: str,
    index: int,
    arg: BindArg,
    c_text: str,
    catalog: Mapping,
    foreign_types: Mapping[str, str | None],
    owned: bool,
) -> list[Finding]:
    """Does:    compares one position of a binding, a parameter or the return, with the C type C
             declares there.
    When:    check_bind, for each fixed parameter and for the return.
    Expects: name: the bound C name. index: the 0-based parameter index, -1 for the return. arg: the
             binding's BindArg there. c_text: C's type there, as the catalog spells it. catalog: the
             module's loaded C catalog. foreign_types: each FOREIGN_TYPE BIND name in scope mapped
             to its C spelling, None for the opaque form. owned: whether the return is owned (`$*`),
             which only words a String return's finding.
    Returns: an empty list when the two agree; otherwise one Finding: SCALAR (E2163), POINTER
             (E2164), WIDE_VOID (E2165), or one of the census-only READ_INTO_MUTABLE,
             LOAD_INTO_CONST and UNCHECKED. An `UNSAFE.HANDLE` or `opaque` against any pointer
             always agrees.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; it reports nothing (check_against_c_catalog reports the coded
             findings). A KeyError from a malformed catalog `scalars` entry propagates.

    Values are compared by ABI (width and signedness), pointers by exact type (§5 of
    docs/specifications-drafted/c-signature-catalog-design.md). A FOREIGN_TYPE that
    classify_foreign calls a scalar is a value: by value or returned it is compared by
    the ABI of its canonical C type, and under LOAD by that ABI against C's pointee
    (foreign-scalar-type-design.md §3). A pointer or aggregate FOREIGN_TYPE keeps the
    exact-type comparison.
    """
    c = _c_type(c_text)
    env = _describe(arg)
    at = _where(index)

    def f(rule: Rule, detail: str) -> list[Finding]:
        """Does:    wraps one finding at this position, its detail prefixed with the position's
                 name.
        When:    every mismatch branch of _check_position.
        Expects: rule: the Rule broken. detail: the text after the position's name.
        Returns: a one-element list holding the Finding, for the enclosing function to return.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return [Finding(rule, name, index, f"{at}: {detail}")]

    if "(" in c.text:  # a function pointer
        # Only a FOREIGN_TYPE naming that same C type crosses here (a destructor such as
        # SQLITE_TRANSIENT); a callback written in Envzn is out of scope (bind-spec §13).
        canon = _canonical_foreign(arg.type_name, foreign_types, catalog)
        if canon is not None and canon.replace(" ", "") == c.text.replace(" ", ""):
            return []
        return f(
            Rule.POINTER,
            f"C takes the function pointer `{c.text}`; `{env}` is not "
            f"one (a FOREIGN_TYPE BIND of that C type is)",
        )

    # A String return: C hands over a `char *` (owned under `$*`, copied otherwise).
    if index < 0 and arg.type_name == "String" and arg.shape is Shape.SCALAR:
        if c.depth == 1 and c.base == "char":
            return []
        what = "an owned `char *`" if owned else "a `char *`"
        return f(Rule.POINTER, f"`{env}` needs {what}; C returns `{c.text}`")

    # ── C takes a scalar ──
    if c.depth == 0:
        c_abi = _c_scalar_abi(c, catalog)
        if c_abi is None:
            canon = _canonical_foreign(arg.type_name, foreign_types, catalog)
            if canon is not None and not arg.is_load and arg.shape is Shape.SCALAR:
                if _same_type(canon, c.text):
                    return []
                return f(Rule.POINTER, f"`{env}` is `{canon}`; C takes `{c.text}`")
            return f(Rule.UNCHECKED, f"C takes `{c.text}`")
        if arg.is_load or arg.shape is not Shape.SCALAR:
            return f(Rule.SCALAR, f"`{env}` crosses as a pointer; C takes `{c.text}`")
        # A FOREIGN_TYPE the catalog calls a scalar crosses by ABI: whatever the
        # platform makes its typedef (`nfds_t` is 32-bit on Darwin, 64 on glibc).
        foreign = _foreign_scalar_abi(arg.type_name, foreign_types, catalog)
        if foreign is not None:
            canon, f_abi = foreign
            if (f_abi is not None and _abi_agrees(f_abi, c_abi)) or _same_type(canon, c.text):
                return []
            return f(
                Rule.SCALAR,
                f"`{env}` is {_abi_text(canon, f_abi)}; C takes {_abi_text(c.text, c_abi)}",
            )
        env_abi = _scalar_abi(arg.type_name, catalog)
        if env_abi is None:
            if arg.type_name in foreign_types or arg.type_name.startswith("UNSAFE."):
                return f(Rule.SCALAR, f"`{env}` crosses as a pointer; C takes `{c.text}`")
            return f(Rule.UNCHECKED, f"`{env}` against C `{c.text}`")
        if _abi_agrees(env_abi, c_abi):
            return []
        sign = "" if env_abi[1] is None else ("signed " if env_abi[1] else "unsigned ")
        kind = "float" if env_abi[2] else "integer"
        return f(
            Rule.SCALAR,
            f"`{env}` is a {env_abi[0]}-bit {sign}{kind}; C takes `{c.text}` ({c_abi[0]}-bit)",
        )

    # ── C takes a pointer ──
    if arg.type_name == "UNSAFE.HANDLE" or arg.type_name == "opaque":
        return []
    # A STRUCT or UNION lent by reference crosses as its address: REFERENCE as a
    # pointer to const, MUTABLE REFERENCE as a pointer C may write through.
    if arg.aggregate and arg.ref and arg.shape is Shape.SCALAR and not arg.is_load:
        want = f"{arg.aggregate} *"
        if not _same_type(want, c.text):
            return f(
                Rule.POINTER,
                f"`{env}` crosses as `{'const ' if arg.ref == 'read' else ''}"
                f"{want}`; C takes `{c.text}`",
            )
        if arg.ref == "read" and not c.const_pointee:
            return f(Rule.READ_INTO_MUTABLE, f"`{env}` is read-only; C takes `{c.text}`")
        if arg.ref == "write" and c.const_pointee:
            return f(
                Rule.LOAD_INTO_CONST,
                f"C does not write `{c.text}`; MUTABLE REFERENCE is unnecessary",
            )
        return []
    # C converts any object pointer to `void *`, so a handle that crosses as a
    # single-level pointer fits one. Arrays keep their own rule (E2165) below.
    is_void_ptr = c.depth == 1 and c.base == "void"
    if arg.type_name in _UNSAFE_POINTEE:
        want = (
            catalog.get("types", {}).get(
                _UNSAFE_POINTEE[arg.type_name], _UNSAFE_POINTEE[arg.type_name]
            )
            + " *"
        )
        if is_void_ptr or _same_type(want, c.text):
            return []
        return f(Rule.POINTER, f"`{env}` points at `{want[:-2]}`; C takes `{c.text}`")

    if arg.type_name in foreign_types and arg.shape is Shape.SCALAR:
        canon = _canonical_foreign(arg.type_name, foreign_types, catalog)
        if canon is None:  # opaque: void *
            if c.depth >= (2 if arg.is_load else 1):
                return []
            return f(Rule.POINTER, f"`{env}` crosses as `void **`; C takes `{c.text}`")
        want = canon + (" *" if arg.is_load else "")
        foreign = _foreign_scalar_abi(arg.type_name, foreign_types, catalog)
        if foreign is not None and arg.is_load:
            # A LOAD foreign scalar: a pointer to it, its pointee compared by ABI.
            f_abi = foreign[1]
            p_abi = _c_scalar_abi(_c_type(c.base), catalog) if c.depth == 1 else None
            if (f_abi is not None and p_abi is not None and _abi_agrees(f_abi, p_abi)) or (
                _same_type(want, c.text)
            ):
                return []
            return f(
                Rule.POINTER,
                f"`{env}` crosses as a pointer to {_abi_text(canon, f_abi)}; C takes `{c.text}`",
            )
        if _same_type(want, c.text) or (is_void_ptr and _c_type(want).depth == 1):
            return []
        return f(Rule.POINTER, f"`{env}` crosses as `{want}`; C takes `{c.text}`")

    if arg.type_name == "String" and arg.shape is Shape.SCALAR:
        if c.depth == 1 and c.base == "char":
            if not c.const_pointee:
                return f(Rule.READ_INTO_MUTABLE, f"`{env}` is read-only; C takes `{c.text}`")
            return []
        return f(Rule.POINTER, f"`{env}` crosses as `const char *`; C takes `{c.text}`")

    if arg.type_name == "String" and arg.shape is not Shape.SCALAR:
        if c.depth == 2 and c.base == "char":
            return []
        return f(Rule.POINTER, f"`{env}` crosses as `char **`; C takes `{c.text}`")

    if arg.shape is not Shape.SCALAR:  # a native array
        elem = _element_c(arg.type_name, catalog)
        if elem is None:
            return f(Rule.UNCHECKED, f"`{env}` against C `{c.text}`")
        if c.depth == 1 and c.base == "void":
            if arg.type_name not in _BYTE_ELEMENTS:
                return f(
                    Rule.WIDE_VOID,
                    f"`{env}` crosses as `void *`; only a byte array (binary, int8, uint8, "
                    f"char8) may. Convert it with ByteOrderCodec.toBytes and pass the bytes",
                )
        elif not (c.depth == 1 and c.base == elem):
            return f(Rule.POINTER, f"`{env}` points at `{elem}`; C takes `{c.text}`")
        if arg.is_load and c.const_pointee:
            return f(Rule.LOAD_INTO_CONST, f"C does not write `{c.text}`; LOAD is unnecessary")
        if not arg.is_load and not c.const_pointee:
            return f(Rule.READ_INTO_MUTABLE, f"`{env}` is read-only; C takes `{c.text}`")
        return []

    if arg.is_load:  # a LOAD scalar: a pointer to it
        env_abi = _scalar_abi(arg.type_name, catalog)
        c_abi = _c_scalar_abi(_c_type(c.base), catalog) if c.depth == 1 else None
        if env_abi is not None and c_abi is not None and _abi_agrees(env_abi, c_abi):
            return []
        if env_abi is None:
            return f(Rule.UNCHECKED, f"`{env}` against C `{c.text}`")
        return f(Rule.POINTER, f"`{env}` crosses as a pointer to it; C takes `{c.text}`")

    if _scalar_abi(arg.type_name, catalog) is not None:
        return f(Rule.POINTER, f"`{env}` is a value; C takes `{c.text}`")
    return f(Rule.UNCHECKED, f"`{env}` against C `{c.text}`")


# ── a binding ─────────────────────────────────────────────────────────────────


def _nearest(name: str, names) -> str:
    """Does:    suggests the catalog name closest to one the catalog lacks.
    When:    check_bind and check_constant, wording a NOT_IN_CATALOG or CONSTANT finding.
    Expects: name: the missing name. names: the catalog's names of that kind.
    Returns: "; did you mean `x`?" when difflib finds a match at ratio 0.75 or better; "" otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    near = difflib.get_close_matches(name, sorted(names), n=1, cutoff=0.75)
    return f"; did you mean `{near[0]}`?" if near else ""


def check_bind(
    sig: BindSig, catalog: Mapping, foreign_types: Mapping[str, str | None]
) -> list[Finding]:
    """Does:    compares one FOREIGN BIND function with its C prototype in the catalog.
    When:    analyze/foreign_bind_diagnostics.check_against_c_catalog, for each binding in the
             module; tests/test_c_catalog_check.py, with signatures written by hand.
    Expects: sig: the binding's BindSig. catalog: the module's loaded C catalog
             (`<module>/build/c-catalog.json`). foreign_types: each FOREIGN_TYPE BIND name in scope
             mapped to its C spelling, None for the opaque form.
    Returns: every Finding, in position order. Empty when the binding agrees, when the name is
             listed `unresolved` (a C++ function, never reported), or when it names a constant. One
             NOT_IN_CATALOG when the name is in no list. One ARITY when the parameter counts differ,
             or fall short of a variadic function's fixed parameters, after each ByteBuffer expands
             into its (pointer, length) pair. Otherwise a finding per position that disagrees, per
             variadic tail argument C would promote, and an ARITY at the return when the binding has
             RETURNS and C returns `void`.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; it reports nothing. check_against_c_catalog reports the first coded
             finding (E2161 to E2166), which fails the build. A KeyError from a malformed catalog
             `scalars` entry propagates.

    A ByteBuffer parameter crosses as (pointer, length): the pointer as a read byte
    array, the length as uint64. A variadic function takes its fixed parameters and then
    a tail: the binding's parameters past C's fixed ones are passed as C passes variadic
    arguments (Brian, 2026-10-20; translate lowers the call form from the catalog,
    §12.1).
    """
    functions = catalog.get("functions", {})
    fn = functions.get(sig.name)
    if fn is None:
        if sig.name in catalog.get("unresolved", ()):
            return []
        if sig.name in catalog.get("constants", {}):
            return []
        return [
            Finding(
                Rule.NOT_IN_CATALOG,
                sig.name,
                None,
                f"`{sig.name}` is not in the module's C catalog, which was made before "
                f"this binding{_nearest(sig.name, functions)}",
            )
        ]
    c_params = list(fn.get("params", []))
    expanded: list[tuple[int, BindArg]] = []
    for i, arg in enumerate(sig.params):
        if arg.type_name == "ByteBuffer" and arg.shape is Shape.SCALAR:
            # (pointer, length): the pointer as a read byte array, the length as uint64.
            expanded.append((i, BindArg(arg.name, "binary", Shape.ARRAY, False)))
            expanded.append((i, BindArg(arg.name, "uint64", Shape.SCALAR, False)))
        else:
            expanded.append((i, arg))
    # A variadic function takes its fixed parameters and then a tail: the binding's
    # parameters past C's fixed ones are passed as C passes variadic arguments
    # (Brian, 2026-10-20; translate lowers the call form from the catalog, §12.1).
    variadic = bool(fn.get("variadic"))
    if (len(expanded) < len(c_params)) or (not variadic and len(expanded) != len(c_params)):
        least = "at least " if variadic else ""
        return [
            Finding(
                Rule.ARITY,
                sig.name,
                None,
                f"C takes {least}{len(c_params)} parameter(s) (`{fn.get('spelled', '')}`); "
                f"the binding passes {len(expanded)}",
            )
        ]

    out: list[Finding] = []
    for (i, arg), c_text in zip(expanded, c_params):
        out += _check_position(sig.name, i, arg, c_text, catalog, foreign_types, False)
    for i, arg in expanded[len(c_params) :]:
        out += _check_variadic_tail(sig.name, i, arg, catalog)

    if sig.returns is not None:
        c_ret = fn.get("returns", "void")
        if _c_type(c_ret).base == "void" and _c_type(c_ret).depth == 0:
            out.append(
                Finding(
                    Rule.ARITY,
                    sig.name,
                    -1,
                    f"the return: C returns nothing (`{fn.get('spelled', '')}`); remove RETURNS",
                )
            )
        else:
            out += _check_position(
                sig.name, -1, sig.returns, c_ret, catalog, foreign_types, sig.owned_return
            )
    return out


def _check_variadic_tail(name: str, index: int, arg: BindArg, catalog: Mapping) -> list[Finding]:
    """Does:    checks one argument a binding passes in a variadic call's tail.
    When:    check_bind, for each binding parameter past C's fixed ones.
    Expects: name: the bound C name. index: the argument's 0-based parameter index. arg: the
             argument's BindArg. catalog: the module's loaded C catalog.
    Returns: one VARIADIC finding when C would promote the argument: a float narrower than 64 bits,
             or an integer narrower than the catalog's `int` (32 bits when the catalog does not list
             it); an empty list for a pointer (a LOAD or an array), a type with no scalar ABI, or a
             scalar C passes unchanged.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; a KeyError from a malformed catalog `scalars` entry propagates.

    C promotes an integer narrower than `int` and a `float` before the call, so the
    callee reads a width the binding never passed.
    """
    if arg.is_load or arg.shape is not Shape.SCALAR:
        return []  # a pointer: passed unchanged
    abi = _scalar_abi(arg.type_name, catalog)
    if abi is None:
        return []
    bits, _, is_float = abi
    int_bits = catalog.get("scalars", {}).get("int", {}).get("bits", 32)
    if (is_float and bits < 64) or (not is_float and bits < int_bits):
        to = "double" if is_float else "int"
        wide = "float64" if is_float else "int32"
        return [
            Finding(
                Rule.VARIADIC,
                name,
                index,
                f"{_where(index)}: `{arg.type_name}` in a variadic call is promoted to "
                f"`{to}` by C, so `{name}` would read a different width; bind it as "
                f"`{wide}`",
            )
        ]
    return []


def check_constant(sig: ConstSig, catalog: Mapping) -> list[Finding]:
    """Does:    checks one FOREIGN BIND CONSTANT against the value the catalog records for it.
    When:    analyze/foreign_bind_diagnostics.check_against_c_catalog, for each constant in the
             module.
    Expects: sig: the constant's ConstSig. catalog: the module's loaded C catalog.
    Returns: an empty list when the value fits the type, when the type is a float, or when the name
             is listed `unresolved`. One CONSTANT finding when the name is not in the catalog, when
             C's value is floating-point and the type an integer, or when the value lies outside the
             type's range (an unsigned range for an unsigned type, or for a signless one whose C
             value is unsigned). One UNCHECKED finding when the type has no scalar ABI here.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; it reports nothing. check_against_c_catalog reports E2167, which
             fails the build. A ValueError or TypeError from `int()` on a non-integer catalog
             value propagates.
    """
    consts = catalog.get("constants", {})
    c = consts.get(sig.name)
    if c is None:
        if sig.name in catalog.get("unresolved", ()):
            return []
        return [
            Finding(
                Rule.CONSTANT,
                sig.name,
                None,
                f"`{sig.name}` is not in the module's C catalog{_nearest(sig.name, consts)}",
            )
        ]
    value, kind = c.get("value"), c.get("type")
    p = primitives.get(sig.type_name)
    if p is None:
        abi = _scalar_abi(sig.type_name, catalog)
        if abi is None:
            return [Finding(Rule.UNCHECKED, sig.name, None, f"`{sig.type_name}` constant")]
        bits, signed, is_float = abi
    else:
        abi = _scalar_abi(sig.type_name, catalog)
        if abi is None:
            return [Finding(Rule.UNCHECKED, sig.name, None, f"`{sig.type_name}` constant")]
        bits, signed, is_float = abi
    if is_float:
        return []
    if kind == "double":
        return [
            Finding(
                Rule.CONSTANT,
                sig.name,
                None,
                f"`{sig.name}` is a floating-point value ({value}); `{sig.type_name}` "
                f"is an integer",
            )
        ]
    if signed is False or (signed is None and kind == "unsigned"):
        lo, hi = 0, (1 << bits) - 1
    else:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if lo <= int(value) <= hi:
        return []
    return [
        Finding(
            Rule.CONSTANT,
            sig.name,
            None,
            f"`{sig.name}` is {value}, which does not fit `{sig.type_name}` ({lo} to {hi})",
        )
    ]
