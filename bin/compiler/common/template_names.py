# compiler/common/template_names.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The §9 type symbol of a template instantiation, and the questions asked of it.

An instantiation's name is its TYPE SYMBOL (template-monomorphization design §9):

    module:Type[typeargs]          ENVZN:Array[ENVZN:String]
                                   lib:Pair[int32,ENVZN:String]

- the template is qualified by its HOME module (where it is declared);
- every declared-type argument is qualified by ITS OWN module;
- a primitive argument is bare;
- `$` survives only inside a name, to join a nested declaration (`app:Outer$Inner`).

No lexer reads this string and no authored name can equal it (`:` and `[` cannot
appear in an identifier), so it can be the in-memory name of the instance itself.
Every other rendering — the C++ identifier, the file name, the include guard — is
derived from it in `cxx_emit/names.py`, never from the instance's `TypeId.module`,
which is the CONSUMING module (design §9: "the mangler must read template_id").

A module is never blank: every type the compiler holds carries one (17473c20e),
so a name with no module is a bug upstream, and `symbol` refuses it.
"""

from __future__ import annotations

import dataclasses

from dataclasses import dataclass

from compiler.common import primitives

_PRIMS = frozenset(p.name for p in primitives.all_active() + primitives.all_reserved())


@dataclass(frozen=True)
class Sym:
    """A parsed type symbol. `module` is None for a primitive."""

    module: str | None
    name: str
    args: tuple = ()


# ── building ─────────────────────────────────────────────────────────────────
class InstanceNameError(ValueError):
    """These arguments or this text cannot form an instantiation symbol.

    An INTERNAL refusal, never shown to a developer: every caller catches it and
    records the instance as undecided (`substitute.instantiate`, `methods`) or
    answers "not an instance name" (`is_instance_name`). A subclass of ValueError
    so those catches are unchanged; named so the diagnostic-protocol gate can tell
    it from a user-facing failure, which a bare ValueError cannot say."""


def mangled_name(module: str | None, template: str, args, declared_in: dict) -> str:
    """Does:    builds the §9 type symbol `module:template[args]` for one instantiation: the
             producer of the name (design §6.3.1 item 1: "`mangled_name` (moved to the `:`
             form)").
    When:    templates/substitute.instantiate, templates/methods._request_class_member and
             type_hierarchy._edge_names_instance, naming an instance.
    Expects: module: the template's HOME module, never blank. template: its bare name.
             args: the TypeRefs of the type arguments. declared_in: a bare declared name ->
             its module (`program.symbols.declared_in`).
    Returns: the symbol, e.g. `lib:Pair[int32,ENVZN:String]`.
    Mutates: nothing.
    Fails:   never quietly; every refusal is raised.
    Errors:  InstanceNameError when `module` is blank or an argument cannot be named;
             FixedArrayArgumentError, its subclass, for a fixed-size array argument. Internal
             refusals, never shown to a developer: the callers catch them as ValueError.
    """
    if not module:
        raise InstanceNameError(f"template {template!r} has no module — a module is never blank")
    return render(Sym(module, template, tuple(_arg(a, declared_in) for a in args)))


# A native array argument is named by the SELECTOR the backends share — the C++
# emitter writes every `T[]` as `ENVZN::EvArray<elem>` (`cxx_emit/type_lowering`),
# and clang picks `_ValueArray`/`_ObjectArray` from the element; LLVM has one
# `%EvArr`. The symbol is the array's identity, never its backing (#435):
# `Queue[int32[]]` is `ENVZN:Queue[ENVZN:EvArray[int32]]`.
_ARRAY_SELECTOR = ("ENVZN", "EvArray")
ARRAY_SELECTOR = _ARRAY_SELECTOR  # read by the checks that resolve instance names

# A runtime-shape N-D argument (`float64[,]`) is named by a selector that carries
# its RANK in the name — `ENVZN:NdArray2[float64]` — because the §9 grammar has a
# slot for types, not values, and the rank is all that distinguishes two
# runtime-shape arrays of one element (the extents are runtime data). A pre-sized
# `T[N+]` is the heap `EvArray` a `T[]` is, the N only its starting capacity, so it
# takes the array's own name.
_ND_SELECTOR_PREFIX = "NdArray"


def nd_selector(rank: int) -> tuple[str, str]:
    """Does:    names the selector of a runtime-shape N-D array of `rank`: `("ENVZN",
             "NdArray2")` for rank 2.
    When:    _arg, naming a `T[,]` type argument.
    Expects: rank: the array's rank; nothing checks its value.
    Returns: the `(module, name)` pair.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return ("ENVZN", f"{_ND_SELECTOR_PREFIX}{rank}")


def is_native_selector(module, name) -> bool:
    """Does:    tests whether `module:name` is one of the native-array selectors, not a template:
             `ENVZN:EvArray` or `ENVZN:NdArray<rank>`.
    When:    cross_module_diagnostics._instance_resolves, so a selector is not looked up as a
             declared template; the retired show nested in display.
    Expects: module, name: any values.
    Returns: True for either selector; False otherwise, a non-string name and
             `ENVZN:NativeArray` included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if (module, name) == _ARRAY_SELECTOR:
        return True
    return (
        module == "ENVZN"
        and isinstance(name, str)
        and name.startswith(_ND_SELECTOR_PREFIX)
        and name[len(_ND_SELECTOR_PREFIX) :].isdigit()
    )


class FixedArrayArgumentError(InstanceNameError):
    """A fixed-size array (`T[N]`, `T[3,4]`) as a type argument. Its extents are
    part of its type and inline in its storage, and no symbol slot holds them; the
    use site reports E2163 (`templates.diagnostics`)."""


def _arg(t, declared_in: dict) -> Sym:
    """Does:    names one type argument as its §9 Sym: a primitive bare, a declared type by its
             own module, `T[]` and `T[N+]` as `ENVZN:NativeArray[elem]`, a runtime-extent `T[,]`
             as `ENVZN:NdArray<rank>[elem]`, `UNSAFE.HANDLE` whole.
    When:    mangled_name, for each argument; templates/methods (instantiate_method,
             _request_class_member), rendering a generic method's arguments; itself, for an
             element type or a type parameter.
    Expects: t: a TypeRef, read through getattr. declared_in: a bare declared name -> module.
    Returns: the Sym, its arguments named the same way at every depth.
    Mutates: nothing; an array is unwrapped through dataclasses.replace copies.
    Fails:   never quietly; every refusal is raised.
    Errors:  FixedArrayArgumentError for `T[N]` or `T[3,4]`, whose extents the §9 grammar has no
             slot for (#435); InstanceNameError for an argument with no name, or a declared
             type whose module is neither written nor in `declared_in`.
    """
    name = getattr(t, "name", None)
    if not name:
        raise InstanceNameError(f"type argument without a name: {t!r}")
    if getattr(t, "fixed_dims", None) or (
        getattr(t, "is_ndarray", False) and getattr(t, "nd_dims", None)
    ):
        # `T[N]` and `T[3,4]`: the extents are values the §9 grammar has no slot
        # for — refused, never named after their element (#435).
        raise FixedArrayArgumentError(
            f"type argument {name!r}: a fixed-size array cannot be a template argument"
        )
    if getattr(t, "is_ndarray", False):
        # A runtime-extent `T[,]` is NAMED by its rank, `NdArray2[elem]`, because the
        # rank is part of its type: `Cell[float64[,]]` and `Cell[float64[,,]]` are two
        # instances, as the developer wrote them, and `display` / IDENTITY show the
        # spine back (Brian, 2026-11-04). Its STORAGE is `NativeNdArray[elem]` whatever
        # the rank (§19.2) — that instance is named by `collect._native_backing`, not here.
        elem = dataclasses.replace(t, is_ndarray=False, nd_dims=[], nd_rank=0, nd_dim_exprs=[])
        nd_module, nd_name = nd_selector(getattr(t, "nd_rank", 0))
        return Sym(nd_module, nd_name, (_arg(elem, declared_in),))
    if getattr(t, "is_sso", False):
        t = dataclasses.replace(t, is_sso=False, start_dims=[], is_array=True)
    if getattr(t, "is_array", False):
        elem = (
            t.element
            if getattr(t, "element", None) is not None
            else dataclasses.replace(t, is_array=False, element=None)
        )
        # A 1-D array IS `NativeArray[elem]` (§19.2).
        return Sym("ENVZN", "NativeArray", (_arg(elem, declared_in),))
        # DEAD-CANDIDATE 2026-11-04 — the native-array switch retired the gate (native-array-primitive §19.3); remove after a clean full run:
        # return Sym(*_ARRAY_SELECTOR, (_arg(elem, declared_in),))
    if (
        "UNSAFE" in (getattr(t, "runtime_adjectives", None) or ())
        and name in primitives.UNSAFE_PRIMITIVE_TYPES
    ):
        # `UNSAFE.HANDLE` is the name `HANDLE` carrying the UNSAFE adjective; as an
        # argument it is named whole, so `NativeArray[UNSAFE.HANDLE]` (I.I.viii(b)).
        return Sym(None, f"UNSAFE.{name}")
    if name in _PRIMS and not getattr(t, "params", None):
        return Sym(None, name)
    module = getattr(t, "namespace", None) or declared_in.get(name)
    if not module:
        raise InstanceNameError(f"type argument {name!r} has no module — a module is never blank")
    return Sym(
        module, name, tuple(_arg(p, declared_in) for p in (getattr(t, "params", None) or ()))
    )


def render(s: Sym) -> str:
    """Does:    renders a Sym as its §9 text: `module:name[arg,arg]`, a primitive bare, no
             spaces.
    When:    mangled_name; templates/methods (instantiate_method, _request_class_member),
             naming a generic method's arguments; origin, for each argument; itself.
    Expects: s: a Sym.
    Returns: the text; no brackets when `s.args` is empty.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    head = s.name if s.module is None else f"{s.module}:{s.name}"
    return head + (f"[{','.join(render(a) for a in s.args)}]" if s.args else "")


# ── reading ──────────────────────────────────────────────────────────────────
def parse(text: str) -> Sym:
    """Does:    reads a §9 instantiation symbol back into a Sym: the inverse of `render`.
    When:    is_instance_name and origin; the retired show nested in display.
    Expects: text: the candidate symbol.
    Returns: the Sym.
    Mutates: nothing.
    Fails:   never quietly; every refusal is raised.
    Errors:  InstanceNameError for anything that is not a whole symbol with a module-qualified
             head and at least one argument, and for every malformation _parse finds.
    """
    sym, end = _parse(text, 0)
    if end != len(text) or sym.module is None or not sym.args:
        raise InstanceNameError(f"not an instantiation symbol: {text!r}")
    return sym


def _parse(text: str, i: int):
    """Does:    reads one symbol starting at index `i`, recursing into its bracketed arguments.
    When:    parse; itself, once per argument.
    Expects: text: the whole string. i: the index where the symbol starts.
    Returns: `(Sym, j)`, `j` the index just past the symbol. A bare name with no arguments
             is a primitive Sym, module None.
    Mutates: nothing.
    Fails:   never quietly; every refusal is raised.
    Errors:  InstanceNameError for an empty name, an empty type name after `module:`, an
             unclosed `[`, an unexpected character in an argument list, or a type with
             arguments but no module.
    """
    j = i
    while j < len(text) and text[j] not in ":[],":
        j += 1
    first = text[i:j]
    if not first:
        raise InstanceNameError(f"empty name at {i} in {text!r}")
    module, name = None, first
    if j < len(text) and text[j] == ":":
        k = j + 1
        while k < len(text) and text[k] not in ":[],":
            k += 1
        module, name, j = first, text[j + 1 : k], k
        if not name:
            raise InstanceNameError(f"empty type name after {module!r}: in {text!r}")
    args = []
    if j < len(text) and text[j] == "[":
        j += 1
        while True:
            arg, j = _parse(text, j)
            args.append(arg)
            if j >= len(text):
                raise InstanceNameError(f"unclosed '[' in {text!r}")
            if text[j] == ",":
                j += 1
                continue
            if text[j] == "]":
                j += 1
                break
            raise InstanceNameError(f"unexpected {text[j]!r} in {text!r}")
    if module is None and args:
        raise InstanceNameError(f"a type with arguments needs a module: {first!r} in {text!r}")
    return Sym(module, name, tuple(args)), j


# ── the questions asked of a name (design §6.3.1, item 1 — the locked surface) ─
def is_instance_name(text: str) -> bool:
    """Does:    tests whether a name is an instantiation's §9 symbol, as opposed to an authored
             name.
    When:    on hot paths, every name a normalizer cuts (declaration_key, shown); also
             cross_module_diagnostics, templates/uses, type_hierarchy, support, oop_diagnostics,
             expr_diagnostics, dict_key_diagnostics and lower_expr.
    Expects: text: any value.
    Returns: True only for a string that contains `:` and `[` and parses as a whole symbol.
    Mutates: nothing.
    Fails:   answers False for a non-string and for any text parse refuses.
    Errors:  never; parse's refusal is caught.

    Asked on hot paths, so the parse runs only when both markers a symbol must contain are
    present.
    """
    if not isinstance(text, str) or ":" not in text or "[" not in text:
        return False
    try:
        parse(text)
        return True
    except ValueError:
        return False


def origin(text: str) -> tuple:
    """Does:    says where an instance came from: `origin(name) -> (home module, template,
             arguments)`.
    When:    after is_instance_name says yes: support._instance_head, iterator_diagnostics,
             dict_key_diagnostics, array_proofs, cross_module_diagnostics, templates/uses,
             resolve_names, type_hierarchy, operator_proofs and expr_typing.
    Expects: text: an instantiation symbol.
    Returns: the triple, e.g. `("ENVZN", "Array", ("ENVZN:String",))`, each argument rendered
             as its own symbol.
    Mutates: nothing.
    Fails:   never quietly; a refusal is raised.
    Errors:  InstanceNameError when `text` is not an instantiation symbol.
    """
    s = parse(text)
    return (s.module, s.name, tuple(render(a) for a in s.args))


def declaration_key(text: str) -> str:
    """Does:    maps a name to its declaration key: "A generated name unchanged, any other
             stripped exactly as today" (§6.3.1).
    When:    template_qualifier_diagnostics (_alt_atom_names, _check_forwarded_slots).
    Expects: text: a name, as a string.
    Returns: an instance symbol whole; any other name cut at the first ` OF `, `<`, `[` or
             space and stripped (`Name<T>`, `Name[T]`, `Name OF T` -> `Name`). A `mod::`
             qualifier is left alone, because the helpers differ on it and each keeps its own
             handling.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The M1 fix: today's normalizers cut a name at ` OF `, `<`, `[` or a space, which maps
    every instance of a template onto ONE key: `ENVZN:Array[m:A]` and `ENVZN:Array[m:B]` both
    became `ENVZN:Array`. An instance keeps its whole name here, so each stays its own
    declaration.
    """
    if is_instance_name(text):
        return text
    s = text.split(" OF ", 1)[0]
    for sep in ("<", "[", " "):
        s = s.split(sep, 1)[0]
    return s.strip()


def display(text: str) -> str:
    """Does:    shows an instance as a developer sees it: modules dropped, `, ` between
             arguments, the spelling they wrote (`Array[Dictionary[String, int64, …]]`).
    When:    shown, for an instance symbol in a diagnostic.
    Expects: text: an instantiation symbol.
    Returns: `written_type(text, qualified=False)`.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; written_type's ValueError or IndexError propagates for a
             malformed symbol.

    The one renderer IDENTITY's `fullname` also uses (`common/instance_names.written_type`),
    so a diagnostic and IDENTITY never name a type two ways. The nested `show` below the
    return is a DEAD-CANDIDATE and never runs.
    """
    from compiler.common.instance_names import written_type

    return written_type(text, qualified=False)

    # DEAD-CANDIDATE 2026-11-04 — the renderer moved to common/instance_names so
    # IDENTITY shares it. Remove after a clean full run:
    def show(s: Sym) -> str:
        """Does:    rendered a parsed symbol as written: a native array as `int32[]`, an N-D
                 selector as `float64[,]`, any other symbol by name with `, ` between arguments.
        When:    never: it is defined after display's return (DEAD-CANDIDATE 2026-11-04; the
                 renderer moved to common/instance_names so IDENTITY shares it).
        Expects: s: a Sym.
        Returns: the written spelling, modules dropped.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if (s.module, s.name) in (_ARRAY_SELECTOR, ("ENVZN", "NativeArray")) and len(s.args) == 1:
            return show(s.args[0]) + "[]"  # as written: `int32[]`
        if is_native_selector(s.module, s.name) and len(s.args) == 1:
            rank = int(s.name[len(_ND_SELECTOR_PREFIX) :])
            return show(s.args[0]) + "[" + "," * (rank - 1) + "]"  # `float64[,]`
        return s.name + (f"[{', '.join(show(a) for a in s.args)}]" if s.args else "")

    return show(parse(text))


def is_member_instance(name) -> bool:
    """Does:    tests whether a name is a generic-method instance's member name (§11), or the
             namespace a consumer declares to host a dependency's (`_EV_NS…`,
             `methods.host_name`).
    When:    no caller in the compiler today; common/instance_names lists it among the users of
             is_member_identifier.
    Expects: name: any value.
    Returns: True for an `_EV_IN…` or `_EV_NS…` string; False otherwise, a non-string
             included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.instance_names import is_member_identifier

    return is_member_identifier(name) or (isinstance(name, str) and name.startswith("_EV_NS"))


def authored_name(name: str) -> str:
    """Does:    recovers the identifier a developer wrote from under a compiler-minted member
             name, so a rule on authored identifiers checks what was authored and nothing is
             exempt: `_EV_IN4echoA5int32E` -> `echo`; a host `_EV_NS3mda3Mda` -> `Mda`.
    When:    cross_module_diagnostics._reject_underscore, before it judges a name's spelling.
    Expects: name: an identifier.
    Returns: the method name of an `_EV_IN…` member; the owner, the second length-prefixed
             part, of an `_EV_NS<len><home><len><owner>` host; any other name unchanged.
    Mutates: nothing.
    Fails:   returns an `_EV_NS…` name unchanged when a length prefix is missing or the two
             parts do not end exactly at its end.
    Errors:  none of its own; member_display's ValueError or IndexError propagates for a
             malformed `_EV_IN…` name.
    """
    from compiler.common.instance_names import is_member_identifier, member_display

    if is_member_identifier(name):
        return member_display(name).split("[", 1)[0]
    if isinstance(name, str) and name.startswith("_EV_NS"):
        i, parts = 6, []
        for _ in range(2):  # <len><home><len><owner>
            j = i
            while j < len(name) and name[j].isdigit():
                j += 1
            if j == i:
                return name
            n = int(name[i:j])
            parts.append(name[j : j + n])
            i = j + n
        return parts[1] if i == len(name) else name
    return name


def shown(name: str) -> str:
    """Does:    spells a name as a developer reads it in a diagnostic: a generic-method
             instance (§11) through member_display, an instance symbol through `display`,
             anything else unchanged (design §8: no message carries a §9 symbol).
    When:    building diagnostic text: cross_module_diagnostics (E1104),
             internal_type_visibility_diagnostics, receiver_diagnostics._check_internal and
             return_slot_diagnostics.
    Expects: name: a name, possibly "" or None.
    Returns: the shown spelling; "" and None unchanged.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; member_display's ValueError or IndexError propagates for a
             malformed `_EV_IN…` name.
    """
    from compiler.common.instance_names import is_member_identifier, member_display

    if is_member_identifier(name):
        return member_display(name)  # a generic-method instance (§11)
    return display(name) if name and is_instance_name(name) else name
