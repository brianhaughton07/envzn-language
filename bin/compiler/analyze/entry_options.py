# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/entry_options.py — the program entry's generated members.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.entry_options
#
# A program that takes arguments implements
#
#     CLASS Greet IMPLEMENTS TaskStarterWithOptions OF GreetOptions {
#         METHOD start(REFERENCE GreetOptions options) RETURNS STATUS { ... }
#     }
#
# and its options class declares plain fields — blittable or String — with defaults set
# in INIT. The manifest's `entrypoint.options` block describes each field (help, alias,
# required, positional, forward). This module checks the class against the block and
# then writes, as ENVZN SOURCE parsed into the classes before run 1 (the way AUTO codecs
# are, analyze/auto_codec.py):
#
#   on the options class   describe(args)       one CommandLineArguments declaration per field
#                          load(args)           each parsed value into its field
#                          forwarded(dest)      the words to hand to another program
#                          given(name)          whether the option `name` appeared on the
#                                               command line, even with an empty value
#                          forwardedWords / forwardedTo / givenWords   where load keeps them
#   on the entry class     entryRun(argv)       fill the options through the kernel's
#                                               EntryOptions[T], then call start(options)
#
# From there it is ordinary code: typed, checked, lowered and emitted like any method, so
# a generator slip is a located diagnostic, not a clang error. The generated names carry
# no leading `_` (reserved for compiler-injected C++); declaring one by hand is E9071.
#
# Commands: the one field marked `"command": true` is an enum whose cases are the
# command words (`toolEXTERNAL_DEPS` is `external-deps`); `describe` declares the globals,
# then each command and the fields it lists, and `load` reads each command's fields only
# when that command was chosen. A `String[]` field is a positional that takes the rest of
# the words: one per command line, and its last positional.
#
# Diagnostics: E9070 an options field that is not blittable or String (or a String[] that
# is not positional); E9071 the manifest's options and the class disagree (or a generated
# member is declared by hand). The call-site check on `given(name)` — a string literal
# naming a declared option, E9075 — is entry_options_diagnostics', which reads the words
# synthesize records on the options class (`entry_option_words`).
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import NoReturn

from compiler.common import ces
from compiler.common.supertype_edges import (
    class_interface_refs,
    interface_names,
    qualified_edge_name,
)

_INTEGERS = {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32"}
_FLOATS = {"float32", "float64"}
_ALIASES = {"int": "int64", "integer": "int64", "float": "float32"}
_NO_TEXT_FORM = {
    "uint64",
    "int128",
    "uint128",
    "char",
    "char8",
    "char16",
    "char32",
    "binary",
    "decimal128",
    "decimal",
    "number",
    "complex",
    "opaque",
    "uint",
}
_OPTIONS_METHODS = ("describe", "load", "forwarded", "given")
_OPTIONS_FIELDS = ("forwardedWords", "forwardedTo", "givenWords")
_ENTRY_METHOD = "entryRun"


@dataclass
class _Leaf:
    """One command-line option: a scalar field, or a struct member reached by a path."""

    path: str  # the option's name: `times`, or `window.cols`
    access: str  # the Envzn place: `.times`, or `.window.cols`
    kind: str  # flag | text | integer | float | enum | rest (String[])
    type: str  # the declared type, normalised (`int` → `int64`)
    cases: tuple = ()  # an enum's case names
    enum: str = ""  # an enum's type name
    field: object = None
    word: str = ""  # the command-line word: `no-inline`, `window.cols` (option_word)


def option_word(path: str) -> str:
    """Does:    spells a field's command-line word: each part of the path in kebab case, joined by
             `.` (`noInline` is `no-inline`, `maxHTTPRetries` is `max-http-retries`, `snake_case` is
             `snake-case`).
    When:    _leaves, for every leaf; _load_forwarded, for each forwarded option;
             tests/test_entry_options_synthesis.py.
    Expects: path: a field path, `times` or `window.cols`.
    Returns: the word, e.g. `outer-box.inner-width`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The manifest names the field; the command line spells it this way, as command words are
    spelled from enum cases.
    """

    def part(name: str) -> str:
        """Does:    puts one path part into kebab case.
        When:    option_word, for each part of the path.
        Expects: name: one part, in camel, Pascal or snake case.
        Returns: the part lower-cased, with a `-` at each word boundary and in place of each `_`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", name)
        name = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "-", name)
        return name.replace("_", "-").lower()

    return ".".join(part(p) for p in path.split("."))


def _fail(code: int, node, fallback_file: str, detail: str) -> NoReturn:
    """Does:    reports an entry-options diagnostic at a node and stops the synthesis.
    When:    every refusal in this module: _leaves, _check, _check_command_field and synthesize.
    Expects: code: 9070 or 9071. node: the node to locate, or None. fallback_file: the file used
             when the node names none. detail: the message's specific part.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E<code> through the CES engine, fatal, so the build fails; with no CES engine, a
             ValueError naming the code.
    """
    if ces._ces:
        line, col = ces.span_of(node)[:2] if node is not None else (0, 0)
        ces._ces.report_fatal(
            code,
            ces.file_of(node) or fallback_file if node is not None else fallback_file,
            line,
            col,
            at=node,
            detail=detail,
        )
    raise ValueError(f"E{code}: {detail}")


def _string(text: str) -> str:
    """Does:    writes `text` as an Envzn string literal.
    When:    the source generators: _describe, _declare, _load, _load_leaf and _load_forwarded.
    Expects: text: any string.
    Returns: the text in double quotes, each backslash and double quote escaped with a backslash.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _norm(name: str) -> str:
    """Does:    normalises a type alias to its primitive: `int` and `integer` to int64, `float` to
             float32.
    When:    _leaves and _check, comparing types.
    Expects: name: a type name.
    Returns: the aliased name, or `name` unchanged.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _ALIASES.get(name, name)


# ── the options class's shape ────────────────────────────────────────────────


def _leaves(cls, program, src: str) -> list[_Leaf]:
    """Does:    lists every option the options class offers, in field declaration order, descending
             into blittable struct fields.
    When:    synthesize, before checking the class against the manifest.
    Expects: cls: the options ClassDecl. program: the Program, for its enums and structs. src: the
             fallback file for a report.
    Returns: one _Leaf per option, its `word` set by option_word.
    Mutates: nothing.
    Fails:   never returns on a bad field (see Errors).
    Errors:  E9070 for a field that is FOREIGN, an array other than a top-level String[], a kernel
             class, a type from another module, a reference, a String inside a struct, a type with
             no command-line form yet, or a class; fatal, so the build fails; with no CES engine, a
             ValueError naming the code.
    """
    enums = {e.name: e for e in program.enums or []}
    structs = {s.name: s for s in program.structs or []}
    out: list[_Leaf] = []

    def walk(fields, prefix: str, access: str, owner_node, in_struct: bool) -> None:
        """Does:    turns each field into a leaf, recursing into a struct field's members.
        When:    _leaves, over the class's fields; itself, for a struct.
        Expects: fields: the fields to walk. prefix: the path so far, `window.` or "". access: the
                 Envzn place so far. owner_node: the field or class that owns them. in_struct:
                 whether they are a struct's members.
        Returns: nothing.
        Mutates: the enclosing list of leaves.
        Fails:   never returns on a bad field.
        Errors:  E9070 as _leaves describes; fatal, so the build fails; with no CES engine, a
                 ValueError naming the code.
        """
        for f in fields:
            if getattr(f, "foreign_cpp_type", None):
                _fail(9070, f, src, f"{prefix}{f.name}: a FOREIGN field has no command-line form")
            t = f.type
            name = _norm(t.name)
            path, place = f"{prefix}{f.name}", f"{access}.{f.name}"
            why = None
            if (
                t.is_array
                and name == "String"
                and not in_struct
                and not t.params
                and not getattr(t, "fixed_dims", None)
                and not t.namespace
            ):
                out.append(_Leaf(path, place, "rest", "String[]", field=f))
                continue
            if t.is_array or getattr(t, "fixed_dims", None):
                why = "an array"
            elif t.params:
                why = f"a {t.name}[...] (a kernel class)"
            elif t.namespace:
                why = f"a type from module {t.namespace}"
            elif getattr(f, "is_reference", False) or getattr(f, "is_mutable_reference", False):
                why = "a reference"
            if why is None:
                if name == "boolean":
                    out.append(_Leaf(path, place, "flag", name, field=f))
                    continue
                if name in _INTEGERS:
                    out.append(_Leaf(path, place, "integer", name, field=f))
                    continue
                if name in _FLOATS:
                    out.append(_Leaf(path, place, "float", name, field=f))
                    continue
                if name == "String" and not in_struct:
                    out.append(_Leaf(path, place, "text", name, field=f))
                    continue
                if name in enums:
                    out.append(
                        _Leaf(
                            path,
                            place,
                            "enum",
                            name,
                            cases=tuple(enums[name].cases),
                            enum=name,
                            field=f,
                        )
                    )
                    continue
                if name in structs:
                    walk(structs[name].fields, f"{path}.", place, f, True)
                    continue
                if name == "String":
                    why = "a String inside a struct (the struct is then not blittable)"
                elif name in _NO_TEXT_FORM:
                    why = f"a {name}, which has no command-line form yet"
                else:
                    why = f"a {t.name}, which is a class"
            _fail(
                9070,
                f,
                src,
                f"options field {path} is {why}; an options field is "
                "boolean, an integer, a float, String, String[], an enum, or a blittable "
                "struct of those",
            )

    walk(cls.fields or [], "", "", cls, False)
    for leaf in out:
        leaf.word = option_word(leaf.path)
    return out


def _check(entry_cls, opt_cls, leaves: list[_Leaf], ep, src: str) -> dict:
    """Does:    checks the manifest's options block against the options and entry classes.
    When:    synthesize, after _leaves.
    Expects: entry_cls: the entry ClassDecl. opt_cls: the options ClassDecl. leaves: _leaves' list.
             ep: the manifest's entry point. src: the fallback file for a report.
    Returns: option name -> its manifest spec.
    Mutates: nothing.
    Fails:   never returns on a disagreement.
    Errors:  E9071 for two fields with one command-line word, an option or command option the class
             lacks, a type mismatch, a positional out of order (after the String[] rest, or required
             after optional), a generated member written by hand, or an options class with no
             INIT(); E9070 for a String[] not described as positional; each fatal, so the build
             fails; with no CES engine, a ValueError naming the code. _check_command_field's E9071
             too.
    """
    by_path = {leaf.path: leaf for leaf in leaves}
    by_word: dict = {}
    for leaf in leaves:
        if leaf.word in by_word:
            _fail(
                9071,
                leaf.field,
                src,
                f"fields {by_word[leaf.word].path!r} and {leaf.path!r} "
                f"are both the option --{leaf.word}; rename one",
            )
        by_word[leaf.word] = leaf
    specs = {}
    for spec in ep.options:
        described = by_path.get(spec.name)
        if described is None:
            names = ", ".join(by_path) or "none"
            _fail(
                9071,
                opt_cls,
                src,
                f"the manifest describes option {spec.name!r}, but "
                f"{opt_cls.name} has no such field (its options: {names})",
            )
        if _norm(spec.type) != described.type:
            _fail(
                9071,
                described.field,
                src,
                f"option {spec.name!r} says type {spec.type!r}, but the field is {described.type}",
            )
        specs[spec.name] = spec
    for leaf in leaves:
        if leaf.kind == "rest" and not (leaf.path in specs and specs[leaf.path].positional):
            _fail(
                9070,
                leaf.field,
                src,
                f"options field {leaf.path} is a String[], which takes "
                'the rest of the words; describe it with "positional": true',
            )
    _check_command_field(opt_cls, leaves, specs, ep, src)
    known = set(by_path)
    for c in ep.commands:
        for name in c.options:
            if name not in known and not any(p.startswith(name + ".") for p in known):
                _fail(
                    9071,
                    opt_cls,
                    src,
                    f"command {c.word!r} lists {name!r}, but {opt_cls.name} "
                    f"has no such field (its options: {', '.join(by_path) or 'none'})",
                )
    for scope, group in _groups(leaves, ep).items():  # positionals fill in FIELD order
        where = f" of command {scope!r}" if scope else ""
        optional = rest = None
        for leaf in group:
            spec = specs.get(leaf.path)
            if spec is None or not spec.positional:
                continue
            if rest:
                _fail(
                    9071,
                    leaf.field,
                    src,
                    f"positional {leaf.path!r}{where} is declared after "
                    f"{rest!r}, the String[] that takes the rest of the words; it comes last",
                )
            if leaf.kind == "rest":
                rest = leaf.path
            elif not spec.required:
                optional = optional or leaf.path
            elif optional:
                _fail(
                    9071,
                    leaf.field,
                    src,
                    f"required positional {leaf.path!r}{where} is declared "
                    f"after optional positional {optional!r}; positionals fill in field order",
                )
    for m in opt_cls.methods or []:
        if m.name in _OPTIONS_METHODS:
            _fail(9071, m, src, f"{opt_cls.name}.{m.name} is written by the compiler; remove it")
    for f in opt_cls.fields or []:
        if f.name in _OPTIONS_FIELDS:
            _fail(9071, f, src, f"{opt_cls.name}.{f.name} is a field the compiler adds; rename it")
    for m in entry_cls.methods or []:
        if m.name == _ENTRY_METHOD:
            _fail(
                9071,
                m,
                src,
                f"{entry_cls.name}.{_ENTRY_METHOD} is written by the compiler; rename it",
            )
    inits = [
        i for i in (opt_cls.init, *(getattr(opt_cls, "extra_inits", []) or [])) if i is not None
    ]
    if inits and not any(not i.params for i in inits):
        _fail(
            9071,
            inits[0],
            src,
            f"{opt_cls.name} needs an INIT() with no parameters: the "
            "runtime creates it before reading the command line",
        )
    return specs


def command_word(case: str) -> str:
    """Does:    spells an enum case's command word: the leading lower-case prefix dropped,
             lower-cased, `_` as `-`.
    When:    _check_command_field and _load.
    Expects: case: an enum case name.
    Returns: the word: `epmBUILD` is `build`, `epmEXTERNAL_DEPS` is `external-deps`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return re.sub(r"^[a-z][a-z0-9]*(?=[A-Z])", "", case).lower().replace("_", "-")


def _command_leaf(leaves, specs) -> "_Leaf | None":
    """Does:    finds the leaf the manifest marks `"command": true`.
    When:    _check_command_field, _describe and _load.
    Expects: leaves: the options' leaves. specs: option name -> manifest spec.
    Returns: the first such leaf; None for a program without commands.
    Mutates: nothing.
    Fails:   returns None when no field receives the command.
    Errors:  never.
    """
    return next((leaf for leaf in leaves if leaf.path in specs and specs[leaf.path].command), None)


def _check_command_field(opt_cls, leaves, specs, ep, src: str) -> None:
    """Does:    checks that the command field is an enum whose cases are exactly the command words.
    When:    _check.
    Expects: opt_cls: the options ClassDecl. leaves: the options' leaves. specs: option name ->
             manifest spec. ep: the manifest's entry point. src: the fallback file for a report.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no field receives the command.
    Errors:  E9071 when the field is not an enum, two cases name one word, a case's word is not a
             listed command, or a listed command has no case; fatal, so the build fails; with no CES
             engine, a ValueError naming the code.
    """
    leaf = _command_leaf(leaves, specs)
    if leaf is None:
        return
    if leaf.kind != "enum":
        _fail(
            9071,
            leaf.field,
            src,
            f"option {leaf.path!r} receives the command, so it is an "
            f"enum whose cases are the command words, not {leaf.type}",
        )
    words = {command_word(c): c for c in leaf.cases}
    if len(words) != len(leaf.cases):
        _fail(9071, leaf.field, src, f"two cases of {leaf.enum} name the same command word")
    listed = [c.word for c in ep.commands]
    missing = [w for w in words if w not in listed]
    extra = [w for w in listed if w not in words]
    if missing:
        _fail(
            9071,
            leaf.field,
            src,
            f"{leaf.enum}.{words[missing[0]]} is the command "
            f"{missing[0]!r}, which the manifest's commands do not list",
        )
    if extra:
        _fail(
            9071,
            leaf.field,
            src,
            f"the manifest lists the command {extra[0]!r}, but {leaf.enum} has no case for it",
        )


def _scope(leaf: _Leaf, ep) -> tuple:
    """Does:    lists the commands a leaf belongs to, in manifest order.
    When:    _groups, _describe and _load.
    Expects: leaf: a _Leaf. ep: the manifest's entry point.
    Returns: the command words that list the leaf's path or a prefix of it; () for a global.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """

    def lists(c) -> bool:
        """Does:    tells whether a command lists the leaf, by its path or an enclosing struct's.
        When:    _scope, for each command.
        Expects: c: a manifest command.
        Returns: True when one of the command's option names is the leaf's path or a prefix of it
                 ending at a `.`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return any(leaf.path == n or leaf.path.startswith(n + ".") for n in c.options)

    return tuple(c.word for c in ep.commands if lists(c))


def _groups(leaves, ep) -> dict:
    """Does:    groups the leaves each command line reads.
    When:    _check, checking positional order per command line.
    Expects: leaves: the options' leaves. ep: the manifest's entry point.
    Returns: command word -> its leaves; {"": every leaf} for a program without commands.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not ep.commands:
        return {"": list(leaves)}
    return {c.word: [leaf for leaf in leaves if c.word in _scope(leaf, ep)] for c in ep.commands}


# ── the generated source ─────────────────────────────────────────────────────


def _describe(leaves, specs, ep) -> list[str]:
    """Does:    writes the body lines of the generated `describe(args)`: the globals, each command
             and its options, then the trailing switches.
    When:    _options_source.
    Expects: leaves: the options' leaves. specs: option name -> manifest spec. ep: the manifest's
             entry point.
    Returns: the Envzn source lines, unindented.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    One `declared` set serves the whole method: an enum option scoped to two commands is declared
    under each, and its default local must be declared only the first time (E3012 redeclaration
    otherwise; found by epm's `--emit`).
    """
    command = _command_leaf(leaves, specs)
    numbered = [(n, leaf) for n, leaf in enumerate(leaves) if leaf is not command]
    # One set for the whole method: an enum option scoped to two commands is declared
    # under each, and its default local must be declared only the first time (E3012
    # redeclaration otherwise; found by epm's `--emit`).
    declared: set[int] = set()
    out = _declare([(n, leaf) for n, leaf in numbered if not _scope(leaf, ep)], specs, declared)
    for c in ep.commands:
        out.append(f"args->addCommand({_string(c.word)}, {_string(c.help)})")
    for c in ep.commands:
        out.append(f"args->forCommand({_string(c.word)})")
        out += _declare(
            [(n, leaf) for n, leaf in numbered if c.word in _scope(leaf, ep)], specs, declared
        )
    if ep.commands:
        out.append("args->forAllCommands()")
    if ep.after_double_dash:
        out.append("args->collectAfterDoubleDash()")
    return out


def _declare(numbered, specs, declared: set[int]) -> list[str]:
    """Does:    writes the `args->add…` lines that declare a list of options.
    When:    _describe, for the globals and for each command.
    Expects: numbered: (field position, leaf) pairs. specs: option name -> manifest spec. declared:
             the positions whose enum default local is already declared.
    Returns: the Envzn source lines: a positional, a flag, a text, integer or float option (widened
             to int64 / float64), or an enum declared through a String default local, then
             `args->require` for a required one.
    Mutates: declared: adds each enum position the first time.
    Fails:   never.
    Errors:  never.
    """
    out = []
    for n, leaf in numbered:
        spec = specs.get(leaf.path)
        help_, alias = _string(spec.help if spec else ""), _string(spec.alias if spec else "")
        name = _string(leaf.word)
        if leaf.kind == "rest":
            out.append(f"args->addRemainingPositionals({name}, {help_})")
            continue
        if spec is not None and spec.positional:
            out.append(
                f"args->{'addPositional' if spec.required else 'addOptionalPositional'}"
                f"({name}, {help_})"
            )
            continue
        if leaf.kind == "flag":
            out.append(f"args->addFlag({name}, {alias}, {help_})")
        elif leaf.kind == "text":
            out.append(f"args->addTextOption({name}, {alias}, {leaf.access}, {help_})")
        elif leaf.kind == "integer":
            value = leaf.access if leaf.type == "int64" else f"{leaf.access} INTO int64"
            out.append(f"args->addIntegerOption({name}, {alias}, {value}, {help_})")
        elif leaf.kind == "float":
            value = leaf.access if leaf.type == "float64" else f"{leaf.access} INTO float64"
            out.append(f"args->addFloatOption({name}, {alias}, {value}, {help_})")
        else:  # enum: its default is a case name
            local = f"entryDefault{n}"
            # The generated body is straight-line, so the local declared under the first
            # command is in scope under every later one; the value cannot differ.
            if n not in declared:
                declared.add(n)
                out.append(f"String {local} := {_string(leaf.cases[0])}")
                out.append(f"MATCH {leaf.access} {{")
                out += [f"    WHEN {c}: {{ {local} := {_string(c)} }}" for c in leaf.cases]
                out.append("}")
            out.append(f"args->addTextOption({name}, {alias}, {local}, {help_})")
        if spec is not None and spec.required:
            out.append(f"args->require({name})")
    return out


def _load(leaves, specs, ep) -> list[str]:
    """Does:    writes the body lines of the generated `load(args)`: the command word first, then
             each option, guarded by its commands, then the forwarded words.
    When:    _options_source.
    Expects: leaves: the options' leaves. specs: option name -> manifest spec. ep: the manifest's
             entry point.
    Returns: the Envzn source lines, unindented, ending in `RETURN (SUCCESS)`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = []
    command = _command_leaf(leaves, specs)
    if command is not None:
        out.append("String entryWord := args->command()")
        first = True
        for c in command.cases:
            out.append(
                f"{'IF' if first else 'ELSE IF'} entryWord->equals({_string(command_word(c))})"
                f" THEN {{ {command.access} = {command.enum}.{c} }}"
            )
            first = False
    for n, leaf in enumerate(leaves):
        if leaf is command:
            continue
        lines = _load_leaf(n, leaf, specs.get(leaf.path))
        words = _scope(leaf, ep)
        if words:
            test = " OR ".join(f"entryWord->equals({_string(w)})" for w in words)
            out.append(f"IF {test} THEN {{")
            out += ["    " + ln for ln in lines]
            out.append("}")
        else:
            out += lines
    out += _load_forwarded(ep)
    return out


def _load_leaf(n: int, leaf: _Leaf, spec) -> list[str]:
    """Does:    writes the lines that read one option into its field.
    When:    _load, for each leaf but the command.
    Expects: n: the field's position, used to name locals. leaf: the _Leaf. spec: its manifest spec,
             or None.
    Returns: the Envzn source lines: a flag's isSet, a rest's remaining(), or a text read and, for a
             number or enum, its conversion with a FAILURE status naming the word when the text does
             not fit. Each read is followed by the line that records the word in givenWords when the
             option appeared (_record_given).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: list[str] = []
    name = _string(leaf.word)
    positional = spec is not None and spec.positional
    record = f"{{ .givenWords[.givenWords.length] := {name} }}"
    if leaf.kind == "flag":
        out.append(f"{leaf.access} = args->isSet({name})")
        out.append(f"IF {leaf.access} THEN {record}")
        return out
    if leaf.kind == "rest":
        out.append(f"{leaf.access} := args->remaining()")
        out.append(f"IF {leaf.access}.length > 0 THEN {record}")
        return out
    text = f"entryText{n}"
    out.append(
        f"String {text} := "
        + (f"args->positional({name})" if positional else f"args->textValue({name})")
    )
    # A positional is not an option slot, so isSet would halt on it; positional() answers ""
    # for one not given. An option appeared exactly when isSet says so, even with "" as value.
    if positional:
        out.append(f"IF NOT {text}->isEmpty() THEN {record}")
    else:
        out.append(f"IF args->isSet({name}) THEN {record}")
    guard = f"IF NOT {text}->isEmpty() THEN {{"
    if leaf.kind == "text":
        out.append(
            f"{guard} {leaf.access} := {text} }}" if positional else f"{leaf.access} := {text}"
        )
    elif leaf.kind in ("integer", "float"):
        wide = "int64" if leaf.kind == "integer" else "float64"
        word = "a whole number" if leaf.kind == "integer" else "a number"
        out.append(guard)
        out.append(f"    IF {text} INTO {wide} THEN {{")
        out.append(f"        {wide} entryWide{n} := $=")
        if leaf.type == wide:
            out.append(f"        {leaf.access} = entryWide{n}")
        else:
            out.append(f"        IF entryWide{n} AS {leaf.type} THEN {{ {leaf.access} := $= }}")
            out.append(
                f'        ELSE {{ RETURN (FAILURE(("{leaf.word} is out of range for '
                f'{leaf.type}: $1")->format({text}))) }}'
            )
        out.append("    }")
        out.append(
            f'    ELSE {{ RETURN (FAILURE(("{leaf.word} expects {word}, not $1")'
            f"->format({text}))) }}"
        )
        out.append("}")
    else:  # enum
        listed = " or ".join(leaf.cases)
        out.append(guard)
        first = True
        for c in leaf.cases:
            out.append(
                f"    {'IF' if first else 'ELSE IF'} {text}->equals({_string(c)}) THEN "
                f"{{ {leaf.access} = {leaf.enum}.{c} }}"
            )
            first = False
        out.append(
            f'    ELSE {{ RETURN (FAILURE(("{leaf.word} must be {listed}, not $1")'
            f"->format({text}))) }}"
        )
        out.append("}")
    return out


def _load_forwarded(ep) -> list[str]:
    """Does:    writes the lines that keep the words to forward to each destination, and the
             final `RETURN (SUCCESS)`.
    When:    _load, at its end.
    Expects: ep: the manifest's entry point.
    Returns: the Envzn source lines: per destination, the options spelled as given and, for the
             after-`--` destination, the words after the double dash, appended to forwardedWords and
             forwardedTo.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: list[str] = []
    destinations: list[str] = []
    for spec in ep.options:
        if spec.forward and spec.forward not in destinations:
            destinations.append(spec.forward)
    if ep.after_double_dash and ep.after_double_dash not in destinations:
        destinations.append(ep.after_double_dash)
    for k, dest in enumerate(destinations):
        names = [option_word(s.name) for s in ep.options if s.forward == dest]
        if names:
            out.append(f"String[] entryNames{k} = [{', '.join(_string(x) for x in names)}]")
            out.append(f"String[] entryGiven{k} := args->spelledAsGiven(entryNames{k})")
            out.append(f"FOR entryWord IN entryGiven{k} {{")
            out.append("    .forwardedWords[.forwardedWords.length] := DUPLICATE entryWord")
            out.append(f"    .forwardedTo[.forwardedTo.length] := {_string(dest)}")
            out.append("}")
        if ep.after_double_dash == dest:
            out.append(f"String[] entryRest{k} := args->afterDoubleDash()")
            out.append(f"FOR entryRestWord IN entryRest{k} {{")
            out.append("    .forwardedWords[.forwardedWords.length] := DUPLICATE entryRestWord")
            out.append(f"    .forwardedTo[.forwardedTo.length] := {_string(dest)}")
            out.append("}")
    out.append("RETURN (SUCCESS)")
    return out


def _options_source(module, opt_cls, leaves, specs, ep) -> str:
    """Does:    writes the Envzn source of the options class's generated members: the forwardedWords,
             forwardedTo and givenWords fields, describe, load, forwarded and given.
    When:    synthesize.
    Expects: module: the module name. opt_cls: the options ClassDecl. leaves: its leaves. specs:
             option name -> manifest spec. ep: the manifest's entry point.
    Returns: a whole `MODULE … CLASS …` source text.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    body = [
        "    PRIVATE String[] forwardedWords",
        "    PRIVATE String[] forwardedTo",
        "    PRIVATE String[] givenWords",
        "",
        "    METHOD describe(MUTABLE REFERENCE CommandLineArguments args) {",
    ]
    body += ["        " + ln for ln in _describe(leaves, specs, ep)]
    body += [
        "    }",
        "",
        "    MODIFY METHOD load(REFERENCE CommandLineArguments args) RETURNS STATUS {",
    ]
    body += ["        " + ln for ln in _load(leaves, specs, ep)]
    body += [
        "    }",
        "",
        "    METHOD forwarded(REFERENCE String destination) RETURNS String[] {",
        "        String[] entryResult",
        "        FOR entryIndex = 0 UNTIL .forwardedWords.length {",
        "            IF .forwardedTo[entryIndex]->equals(destination) THEN {",
        "                entryResult[entryResult.length] := DUPLICATE .forwardedWords[entryIndex]",
        "            }",
        "        }",
        "        RETURN (entryResult)",
        "    }",
        "",
        "    METHOD given(REFERENCE String name) RETURNS boolean {",
        "        FOR entryGivenWord IN .givenWords {",
        "            IF entryGivenWord->equals(name) THEN { RETURN (TRUE) }",
        "        }",
        "        RETURN (FALSE)",
        "    }",
    ]
    return f"MODULE {module}\n\nCLASS {opt_cls.name} {{\n" + "\n".join(body) + "\n}\n"


def _entry_source(module, entry_cls, opt_name) -> str:
    """Does:    writes the Envzn source of the entry class's generated `entryRun(argv)`: fill the
             options through the kernel's EntryOptions[T], then call start(options).
    When:    synthesize.
    Expects: module: the module name. entry_cls: the entry ClassDecl. opt_name: the options class's
             name.
    Returns: a whole `MODULE … CLASS …` source text; entryRun returns the filler's code when it is
             non-negative, else 0 for a SUCCESS from start and 1 otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return f"""MODULE {module}

CLASS {entry_cls.name} {{
    INTERNAL METHOD {_ENTRY_METHOD}(REFERENCE String[] argv) RETURNS int32 {{
        {opt_name} entryOptions := CREATE {opt_name}()
        EntryOptions[{opt_name}] entryFiller := CREATE EntryOptions[{opt_name}]()
        int32 entryCode = entryFiller->fill(argv, entryOptions)
        IF entryCode >= 0 THEN {{ RETURN (entryCode) }}
        STATUS entryStatus = start(entryOptions)
        IF entryStatus IS SUCCESS THEN {{ RETURN (0) }}
        RETURN (1)
    }}
}}
"""


def _merge(target, generated) -> None:
    """Does:    appends a generated class's fields and methods to the written class.
    When:    synthesize, for the options class and the entry class.
    Expects: target: the written ClassDecl. generated: the parsed generated ClassDecl.
    Returns: nothing.
    Mutates: target.fields and target.methods: replaced by new lists with the generated members
             appended.
    Fails:   never.
    Errors:  never.
    """
    target.fields = list(target.fields or []) + list(generated.fields or [])
    target.methods = list(target.methods or []) + list(generated.methods or [])


def interface_head(name: str) -> str:
    """Does:    strips an IMPLEMENTS name to its bare head:
             `ENVZN::TaskStarterWithOptions<GreetOptions>` → `TaskStarterWithOptions`.
    When:    options_class_of.
    Expects: name: an interface name, as the parser keeps it with its type arguments folded in.
    Returns: the head, with no module and no type arguments.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return name.split("<", 1)[0].split("::")[-1]


def options_class_of(entry_cls) -> "str | None":
    """Does:    finds the options class a `TaskStarterWithOptions OF T` entry names.
    When:    synthesize.
    Expects: entry_cls: the entry ClassDecl.
    Returns: T's name, qualified as written; None when the class does not implement
             TaskStarterWithOptions or names no argument.
    Mutates: nothing.
    Fails:   returns None for a plain TaskStarter.
    Errors:  never.

    An instance ref (after monomorphization) keeps the template's name in origin[0].
    """
    for ref in class_interface_refs(entry_cls):
        # An instance ref (after monomorphization) keeps the template's name in origin[0].
        origin = getattr(ref, "origin", None)
        head = origin[0] if origin else ref.name
        if interface_head(head) == "TaskStarterWithOptions":
            params = getattr(ref, "params", None) or ()
            return qualified_edge_name(params[0]) if params else None
    return None


def synthesize(program, entry_point, parse_source) -> None:
    """Does:    checks the entry's options against the manifest and writes the generated members as
             Envzn source parsed into the classes: describe, load, forwarded, given and the
             forwardedWords / forwardedTo / givenWords fields on the options class, entryRun on the
             entry class.
    When:    analyze/driver.analyze_program, before run 1, after the AUTO codecs are written.
    Expects: program: the parsed Program. entry_point: the manifest's entry point, or None for a
             library. parse_source: the parser entry, taking (source, file name).
    Returns: nothing.
    Mutates: the options and entry classes: the generated members are merged in; the options
             class's `entry_option_words` is set to the words `given` answers for (every option but
             the command field), which entry_options_diagnostics checks each `given` call against.
    Fails:   does nothing for a library, without a parser, or when the entry class is missing (E9036
             is the entry checks'); returns after a plain TaskStarter with no `options` block.
    Errors:  E9071 for options on a plain TaskStarter, an options class not declared in this module
             or not IMPLEMENTS TaskStarterOptions, and every disagreement _check finds; E9070 from
             _leaves; each fatal, so the build fails; with no CES engine, a ValueError naming the
             code.
    """
    if entry_point is None or parse_source is None:
        return
    src = getattr(program, "source_file", "") or ""
    module = getattr(program, "module_name", "") or "app"
    entry_cls = next((c for c in program.classes or [] if c.name == entry_point.class_name), None)
    if entry_cls is None:
        return  # E9036, from the entry checks
    opt_name = options_class_of(entry_cls)
    if opt_name is None:
        if entry_point.options or entry_point.after_double_dash or entry_point.commands:
            _fail(
                9071,
                entry_cls,
                src,
                f"{entry_cls.name} implements the plain TaskStarter, so "
                "it takes no options; implement TaskStarterWithOptions OF <its options class>",
            )
        return
    bare = opt_name.split("::")[-1]
    opt_cls = next((c for c in program.classes or [] if c.name == bare), None)
    if opt_cls is None or "::" in opt_name:
        _fail(9071, entry_cls, src, f"the options class {opt_name} must be declared in this module")
    if "TaskStarterOptions" not in interface_names(opt_cls):
        _fail(9071, opt_cls, src, f"{opt_cls.name} must IMPLEMENTS TaskStarterOptions")
    leaves = _leaves(opt_cls, program, src)
    specs = _check(entry_cls, opt_cls, leaves, entry_point, src)
    command = _command_leaf(leaves, specs)
    opt_cls.entry_option_words = tuple(leaf.word for leaf in leaves if leaf is not command)
    generated = parse_source(
        _options_source(module, opt_cls, leaves, specs, entry_point),
        f"<entry options of {opt_cls.name}>",
    )
    _merge(opt_cls, next(c for c in generated.classes if c.name == opt_cls.name))
    runner = parse_source(
        _entry_source(module, entry_cls, opt_cls.name), f"<entry of {entry_cls.name}>"
    )
    _merge(entry_cls, next(c for c in runner.classes if c.name == entry_cls.name))
