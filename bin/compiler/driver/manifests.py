# compiler/driver/manifests.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Reading a module's manifests: `<Module>.json` (with located JSON-syntax diagnostics),
the lint overrides, and `entrypoint.json` with its entry-class check."""

from __future__ import annotations

from pathlib import Path
import json
import re
import sys
from typing import NamedTuple, NoReturn

from compiler.common import ces
from compiler.common.ast_nodes import BuildFlags
from compiler.common.ast_nodes import Dependency

from compiler.common.ast_nodes import CommandSpec, EntryPoint, OptionSpec
from compiler.common.ast_nodes import ForeignLibrary
from compiler.common.ast_nodes import ForeignMetadata
from compiler.common.ast_nodes import ModuleManifest
from compiler.driver.build_flags import _reject_banned_buildflags


def _parse_module_deps(
    data: dict, source: str = ""
) -> tuple[list[Dependency], BuildFlags, "ForeignMetadata | None"]:
    """Does:    reads the dependency, build-flag and foreign sections out of a manifest dict:
             `dependencies`, `buildFlags`, `nativeSources` and `foreign`.
    When:    load_module_manifest, for `<Module>.json` or a legacy `dependencies.json`;
             driver/module_build.compile_module, reading a flat-libs dependency's staged
             `lib/<dep>.json` for the build flags it passes on.
    Expects: data: the parsed manifest JSON object. source: the manifest's path, for the
             diagnostic location; "" names `<manifest>` in a banned-flag diagnostic.
    Returns: `(dependencies, build_flags, foreign)`: a Dependency per entry (`version`
             "" when absent), the BuildFlags with `nativeSources` (a sibling of
             `dependencies`/`buildFlags`), and ForeignMetadata, or None when `foreign` is
             absent or not an object. Missing sections give empty lists.
    Mutates: nothing.
    Fails:   a `foreign.libraries` entry that is not an object with a `name` is dropped
             without a word.
    Errors:  E9014 when `dependencies` is not a list or an entry is not an object with a
             `name`, fatal, so the build fails; without a CES engine, a
             ValueError. E9051 propagates from _reject_banned_buildflags, which checks the
             literal flag text here (the first of two checks). A `buildFlags`
             that is not an object raises AttributeError.
    """
    raw_deps = data.get("dependencies", [])
    if not isinstance(raw_deps, list):
        if ces._ces:
            ces._ces.report_fatal(
                9014,
                source,
                0,
                0,
                detail="'dependencies' must be a list of {name[, version][, path]} objects.",
            )
        raise ValueError("malformed 'dependencies': not a list")
    deps = []
    for d in raw_deps:
        # `version` is optional: an in-tree dependency names
        # none, because it is built from the same commit as this module and so is
        # always the version that is there — a bump then edits nothing. A version is
        # for a package fetched from outside; "" means any, as epm reads it.
        if not isinstance(d, dict) or "name" not in d:
            if ces._ces:
                ces._ces.report_fatal(
                    9014,
                    source,
                    0,
                    0,
                    detail="each dependency must be an object with a 'name' key "
                    "(and an optional 'version' and 'path').",
                )
            raise ValueError("malformed dependency entry")
        deps.append(Dependency(name=d["name"], version=d.get("version", ""), path=d.get("path")))
    bf_data = data.get("buildFlags", {})
    build_flags = BuildFlags(
        compiler=list(bf_data.get("compiler", [])),
        linker=list(bf_data.get("linker", [])),
        # `nativeSources` is a sibling of `dependencies`/`buildFlags`.
        nativeSources=list(data.get("nativeSources", [])),
    )
    foreign = None
    fd = data.get("foreign")
    if isinstance(fd, dict):
        foreign = ForeignMetadata(
            headers=list(fd.get("headers", [])),
            libraries=[
                ForeignLibrary(name=lib["name"], path=lib.get("path"))
                for lib in fd.get("libraries", [])
                if isinstance(lib, dict) and "name" in lib
            ],
            include_paths=list(fd.get("includePaths", [])),
        )
    # The first of two checks. Literal text only — a `${VAR}` hiding a
    # banned flag survives this and is caught post-expansion. Here for the
    # LOCATION: this fires naming the manifest that declared it.
    _reject_banned_buildflags(build_flags, source or "<manifest>", expanded=False)
    return deps, build_flags, foreign


class _JsonObjectSpan:
    """A span carrier for a defect in a JSON manifest.

    Same duck-typing as `_SyntaxErrorSpan` below — `ces.span_of` reads the four
    coordinates off anything — but a different reason for needing one. There the
    file failed to parse so no AST exists; here the file parsed FINE and is not
    Envzn source at all, so no AST will ever exist for it. A manifest defect
    still owes the developer a caret, and the honest anchor for "this object is
    missing fields" is the object's own opening brace: the thing that is
    incomplete, rather than any one key inside it.
    """

    __slots__ = ("line", "col", "end_line", "end_col")

    def __init__(self, line: int = 1, col: int = 1, end_line: int = 0, end_col: int = 0) -> None:
        """Does:    sets the four span coordinates.
        When:    opening_brace and key; tests/test_entrypoint_manifest.py builds one directly.
        Expects: line, col: the start, 1-based. end_line, end_col: the end, or 0 for the
                 default.
        Returns: nothing.
        Mutates: self: `line`, `col`, `end_line` (the start line when 0), `end_col` (one past
                 the start column when 0).
        Fails:   never.
        Errors:  never.
        """
        self.line = line
        self.col = col
        self.end_line = end_line or line
        self.end_col = end_col or (col + 1)

    @classmethod
    def opening_brace(cls, text: str) -> "_JsonObjectSpan":
        """Does:    spans the first `{` in a manifest's text, 1-based.
        When:    load_module_manifest, anchoring E9013; key, when the key is not found;
                 dependency_anchor, for a dependency the manifest does not list by name.
        Expects: text: the manifest's text, possibly "".
        Returns: the span of that brace; 1:1 when there is none (an array, or an empty file)
                 — a point at the head of the file still beats the `0:0` that renders as no
                 span at all.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        i = text.find("{")
        if i < 0:
            return cls()
        return cls(line=text.count("\n", 0, i) + 1, col=i - text.rfind("\n", 0, i))

    @classmethod
    def key(cls, text: str, key: str) -> "_JsonObjectSpan":
        """Does:    spans the first occurrence of the quoted key `"<key>"` in a manifest's text,
                 1-based.
        When:    load_thread_stack_size and load_entrypoint_manifest, anchoring their
                 diagnostics; dependency_anchor, as its fallback.
        Expects: text: the manifest's text, possibly "". key: the key, unquoted.
        Returns: the span of the quoted key; the opening brace when the key cannot be found
                 textually.
        Mutates: nothing.
        Fails:   never; the match is textual, so the same quoted word used as a value earlier
                 in the file is found first.
        Errors:  never.
        """
        needle = f'"{key}"'
        i = text.find(needle)
        if i < 0:
            return cls.opening_brace(text)
        line = text.count("\n", 0, i) + 1
        col = i - text.rfind("\n", 0, i)
        return cls(line=line, col=col, end_line=line, end_col=col + len(needle))


def dependency_anchor(folder: Path, dep_name: "str | None" = None) -> tuple[str, int, int]:
    """Does:    finds where a dependency diagnostic points: the manifest that DECLARES the
             module's dependencies, at the quoted `"<dep_name>"` inside its
             `dependencies` list.
    When:    driver/module_build.compile_module, for the SOURCE dependency diagnostics
             E9019, E9020 and E9021, which are about what the manifest says.
    Expects: folder: the module's folder. dep_name: the dependency's name, or None for one
             the manifest does not list by name (the implicit kernel, a transitive hop).
    Returns: `(file, line, col)`, 1-based. The file is the first `<Module>.json` (name,
             version and target present) that has a `dependencies` key, else a legacy
             `dependencies.json`, else the first full manifest. The position is the
             opening brace when dep_name is None, and the key's first occurrence anywhere
             when it is not inside the list.
    Mutates: nothing.
    Fails:   `(folder, 1, 1)` when no manifest is found; `(file, 1, 1)` when the chosen
             file cannot be read. A JSON file that cannot be read or parsed is skipped.
    Errors:  never.

    They reported `<folder>/dependencies.json:0:0`, a file most modules no longer have, at
    a position that renders as no span. The RESOURCE ones (E9002, E9018, E9042)
    name the missing or unreadable file instead and never a line (`ErrorMessage.scope`).
    The search starts at `"dependencies"` because the module's own `"name"` comes first
    and would otherwise catch a self-dependency (E9019) or a dependency named like the
    module.
    """
    legacy = folder / "dependencies.json"
    chosen: "Path | None" = None
    fallback: "Path | None" = None
    for p in sorted(folder.glob("*.json")):
        if p.name == "dependencies.json":
            continue
        try:
            data = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if not (isinstance(data, dict) and all(k in data for k in ("name", "version", "target"))):
            continue
        fallback = fallback or p
        if "dependencies" in data:
            chosen = p
            break
    if chosen is None:
        chosen = legacy if legacy.exists() else fallback
    if chosen is None:
        return str(folder), 1, 1
    try:
        text = chosen.read_text()
    except OSError:
        return str(chosen), 1, 1
    if not dep_name:
        span = _JsonObjectSpan.opening_brace(text)
        return str(chosen), span.line, span.col
    # Inside the `dependencies` list: the module's own `"name"` comes first and would
    # otherwise catch a self-dependency (E9019) or a dependency named like the module.
    start = max(text.find('"dependencies"'), 0)
    i = text.find(f'"{dep_name}"', start)
    if i < 0:
        span = _JsonObjectSpan.key(text, dep_name)
        return str(chosen), span.line, span.col
    return str(chosen), text.count("\n", 0, i) + 1, i - text.rfind("\n", 0, i)


def load_module_manifest(folder: Path) -> ModuleManifest:
    """Does:    loads `<ModuleName>.json` from the module folder into a ModuleManifest,
             merging in its dependency, build-flag and foreign sections.
    When:    driver/module_build.compile_module, first thing in a module build;
             driver/dependencies.load_dependencies; tests/test_entrypoint_manifest.py.
    Expects: folder: the module's folder.
    Returns: the ModuleManifest. Its dependency sections come from the manifest when it
             declares any of `dependencies`, `buildFlags`, `nativeSources` or `foreign`,
             else from a legacy `dependencies.json` (transitional),
             else they are empty. `allows-foreign` is read
             hyphenated only; `groups` and `lint` default to {}.
    Mutates: nothing.
    Fails:   a `*.json` that cannot be read, does not parse, or is not an object is
             skipped as a candidate; one lacking any of `name`, `version`, `target` is not
             a manifest.
    Errors:  each fatal, so the build fails; without a CES engine, the exception named.
             E9013 when no file is a full manifest but `<folder>.json` exists and lacks
             fields, anchored on its opening brace and naming only the missing ones.
             E9017 (FileNotFoundError) when there is no usable manifest at all. E9044
             (ValueError) when more than one file is a full manifest. E9001 (ValueError)
             when the manifest's stem is not its `name`. E9014 when a legacy
             `dependencies.json` cannot be read or parsed (the original error re-raised).
             E9014 and E9051 propagate from _parse_module_deps.

    Convention: each module's manifest is named after the module itself (e.g.,
    Networking/Networking.json, Data/Data.json, kernel/ENVZN.json). The compiler scans the
    folder for `*.json` files (excluding dependencies.json) and takes the one that
    declares `name`, `version` and `target`; its filename stem must then match its `name`
    field, so the filename alone identifies which module the file declares.
    """
    candidates = [p for p in sorted(folder.glob("*.json")) if p.name != "dependencies.json"]
    manifests: list[tuple[Path, dict]] = []
    # Subgroup 6 — track candidate JSONs whose stem matches the folder name but
    # are missing required manifest fields. These are "intended" manifests by
    # convention (folder/<folder>.json), so a missing field is a 9013 catch
    # rather than the silent skip the loader did before.
    folder_stem_match_partial: Path | None = None
    folder_stem_match_data: dict = {}
    for p in candidates:
        try:
            data = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(data, dict):
            continue
        has_all = all(k in data for k in ("name", "version", "target"))
        if has_all:
            manifests.append((p, data))
        elif folder_stem_match_partial is None and p.stem == folder.name:
            folder_stem_match_partial = p
            folder_stem_match_data = data

    if not manifests:
        # Subgroup 6 (9013): a JSON with the conventional <folder>.json name
        # exists but is missing one of the required fields. Surface 9013 first
        # — it points at the actual file the user meant, rather than the more
        # generic 9017 "no manifest at all".
        if folder_stem_match_partial is not None and ces._ces:
            # E9013 carries a span: with a hardcoded line/col and no `at=`, the
            # report would carry no caret at all and the developer would get the file
            # name and nothing else. A manifest is not Envzn source, so there is no
            # node to point at; the brace of the incomplete object is the anchor (see
            # _JsonObjectSpan).
            #
            # `detail` names only the fields actually missing: the catalog message
            # names all three required fields unconditionally, so a manifest that
            # already declared `name` and `version` would be told it was "missing
            # fields: name, version, target" — two thirds of that wrong, and the
            # developer would have to diff the list against their own file to find
            # which third is real.
            _missing = [k for k in ("name", "version", "target") if k not in folder_stem_match_data]
            try:
                _text = folder_stem_match_partial.read_text()
            except OSError:
                _text = ""
            _span = _JsonObjectSpan.opening_brace(_text)
            ces._ces.report_fatal(
                9013,
                str(folder_stem_match_partial),
                _span.line,
                _span.col,
                at=_span,
                detail=("missing required field(s): " + ", ".join(f"`{k}`" for k in _missing))
                if _missing
                else None,
            )
        # Subgroup 6 (9017): no USABLE manifest. Fire 9017 via CES so tooling
        # sees a structured error code rather than just FileNotFoundError.
        #
        # E9017 IS A RESOURCE DIAGNOSTIC AND CARRIES NO SPAN, DELIBERATELY. Two classes of error
        # exist and they want different shapes: one is about a TOKEN in source, which is what
        # spans are for; the other is about a file, directory or tool that is
        # absent, and has no token to point at because there is no text.
        #
        # The line between them is not "is a path involved" — it is whether the
        # content was READ. E9013 one branch up is a SOURCE diagnostic: the
        # manifest exists, parsed cleanly, and a specific object in it is
        # deficient, so it earns a caret on that object's brace. E9017 is the
        # other class: the manifest is NOT THERE. A folder has no interior
        # position and a file that does not exist has none either.
        #
        # An earlier pass of this fix (same day) gave the no-candidate branch
        # `at=<folder>/<folder>.json:1:1` — the path the manifest ought to
        # occupy. It rendered, and it satisfied `run_span_census.sh` CHECK A,
        # and it was wrong: 1:1 of a file that does not exist is a fabricated
        # position, and a checker satisfied by a fabrication is worse off than
        # one left failing. What the developer needs here is the PATH, which
        # `detail` carries in prose.
        #
        # CONSEQUENCE, recorded so it is not "fixed" back: CHECK A counts every
        # reporter site without `at=` and has no exemption mechanism, so this
        # site reads as one bare site BY DESIGN until the catalog can declare a
        # code resource-class and the census can honour it.
        if ces._ces:
            if candidates:
                _why = (
                    f"found `{candidates[0].name}`, but a manifest must be "
                    f"named `{folder.name}.json` and declare `name`, "
                    f"`version` and `target`"
                )
            else:
                _why = f"no JSON in this folder — create `{folder.name}.json`"
            ces._ces.report_fatal(9017, str(folder), 0, 0, detail=_why)
        raise FileNotFoundError(
            f"No module manifest found in {folder}. Expected a "
            f"<ModuleName>.json file with required fields: name, version, target. "
            f"See ENVZN_CONSTITUTION.md §I.N.b."
        )
    if len(manifests) > 1:
        names = ", ".join(p.name for p, _ in manifests)
        # 9044: more than one <ModuleName>.json in the folder.
        if ces._ces:
            ces._ces.report_fatal(9044, str(folder), 0, 0, detail=f"found: {names}")
        raise ValueError(
            f"Multiple module manifests in {folder}: {names}. "
            f"Each module folder must contain exactly one <ModuleName>.json "
            f"manifest. Move the others or rename them so only the active "
            f"manifest matches the manifest shape (name + version + target)."
        )

    p, data = manifests[0]
    if p.stem != data["name"]:
        # Filename stem vs name-field mismatch — surface via CES 9001 if
        # available; otherwise raise. Filename is canonical: rename the
        # file or the name field.
        if ces._ces:
            ces._ces.report_fatal(9001, str(p), 0, 0)
        raise ValueError(
            f"Manifest filename mismatch: {p.name} declares "
            f'name="{data["name"]}". The filename stem must match the '
            f"module name (e.g., a module named 'Networking' lives in "
            f"'Networking.json'). Rename the file or the name field."
        )

    # `dependencies`, `foreign`, and `buildFlags` live inline in
    # `<ModuleName>.json`. Transitional: if the manifest declares none of those
    # keys and a legacy `dependencies.json` exists, read it instead so
    # un-migrated modules keep building.
    _dep_keys = ("dependencies", "buildFlags", "nativeSources", "foreign")
    if any(k in data for k in _dep_keys):
        deps, build_flags, foreign_meta = _parse_module_deps(data, str(p))
    else:
        legacy = folder / "dependencies.json"
        if legacy.exists():
            try:
                legacy_data = json.loads(legacy.read_text())
            except (json.JSONDecodeError, OSError):
                if ces._ces:
                    ces._ces.report_fatal(9014, str(legacy), 0, 0)
                raise
            deps, build_flags, foreign_meta = _parse_module_deps(legacy_data, str(legacy))
        else:
            deps, build_flags, foreign_meta = [], BuildFlags(), None

    return ModuleManifest(
        name=data["name"],
        version=data["version"],
        target=data["target"],
        # Manifest keys are hyphenated; only `allows-foreign` is
        # read — the underscore spelling is not.
        allows_foreign=bool(data.get("allows-foreign", False)),
        dependencies=deps,
        foreign=foreign_meta,
        build_flags=build_flags,
        groups=data.get("groups", {}) or {},
        lint=data.get("lint", {}) or {},
        entrypoint=data.get("entrypoint"),
        thread_stack_size=data.get("thread-stack-size"),
    )


def parse_lint_overrides(lint_block: dict) -> dict[int, str]:
    """Does:    normalizes a manifest `lint` block (`{code-string: severity}`) into the
             `{int_code: severity}` map the CES lint sink consumes.
    When:    driver/module_build.compile_module, before parsing, when the CES engine is in
             lint mode.
    Expects: lint_block: the manifest's `lint` value. A key may carry letter prefixes:
             `"W10061"`, `"E2069"` and `"10061"` all resolve to the integer code. A value
             must be one of `off`/`info`/`warn`/`error`, in any case.
    Returns: the map; empty when lint_block is not a dict.
    Mutates: nothing; prints a `warning: lint config` line to stderr for each entry it
             skips.
    Fails:   skips an entry whose code is not digits after the prefix, or whose severity
             is not one of the four, rather than failing the run — a typo in lint
             config must not stop linting.
    Errors:  never.
    """
    from compiler.common.diagnostic_messages import LINT_SEVERITIES

    out: dict[int, str] = {}
    if not isinstance(lint_block, dict):
        return out
    for raw_key, raw_val in lint_block.items():
        key = str(raw_key).strip().lstrip("EeWw")
        val = str(raw_val).strip().lower()
        if not key.isdigit():
            print(f"warning: lint config — ignoring unparseable code '{raw_key}'", file=sys.stderr)
            continue
        if val not in LINT_SEVERITIES:
            print(
                f"warning: lint config — code {raw_key} has invalid "
                f"severity '{raw_val}' (use {'/'.join(LINT_SEVERITIES)})",
                file=sys.stderr,
            )
            continue
        out[int(key)] = val
    return out


class EntrypointWord(NamedTuple):
    """One word of the `entrypoint` block: where it may appear, what it holds, its
    default when left out, and what it means."""

    where: str
    value: str
    default: str
    meaning: str


# Every word with a meaning in the manifest's `entrypoint` block, in ONE place.
# The parser below reads this table and
# spells no key of its own; the Constitution's Reserved Identifiers Catalog lists the
# same rows, and tests/test_entrypoint_manifest.py holds the two together.
ENTRYPOINT_WORDS: dict[str, EntrypointWord] = {
    "entrypoint": EntrypointWord(
        "manifest",
        "string, or object",
        "",
        "the entry class: a string for a simple program, an object for one with options",
    ),
    "start": EntrypointWord(
        "entrypoint object", "string", "", 'the entry class, "<module>::<Class>::start"'
    ),
    "options": EntrypointWord(
        "entrypoint object, command entry",
        "object; a list in a command entry",
        "none",
        "one entry per options field, keyed by its name; in a command entry, the fields that command takes",
    ),
    "after-double-dash": EntrypointWord(
        "entrypoint object", "string", "none", "the program that receives the words after --"
    ),
    "commands": EntrypointWord(
        "entrypoint object",
        "object",
        "none",
        "the program's command words, each with its help and the fields it takes",
    ),
    "type": EntrypointWord(
        "option entry", "string, required", "", "the field's declared type, as the source spells it"
    ),
    "help": EntrypointWord("option entry, command entry", "string", '""', "the line --help prints"),
    "alias": EntrypointWord(
        "option entry", "string, one letter", "none", "the short name: -n for --name"
    ),
    "required": EntrypointWord(
        "option entry", "true / false", "false", "the program does not start without it"
    ),
    "positional": EntrypointWord(
        "option entry",
        "true / false",
        "false",
        "the value is a bare word in order, not text after the option's name",
    ),
    "forward": EntrypointWord(
        "option entry", "string", "none", "the program this option is also handed to"
    ),
    "command": EntrypointWord(
        "option entry", "true / false", "false", "the enum field that receives the chosen command"
    ),
}


def _keys_of(place: str) -> frozenset:
    """Does:    lists the `entrypoint` words that may appear in one place.
    When:    at import, building _OBJECT_KEYS, _OPTION_KEYS and _COMMAND_KEYS.
    Expects: place: a place named in ENTRYPOINT_WORDS' `where` column, e.g. "option
             entry".
    Returns: the words whose `where` names that place; empty for an unknown place.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return frozenset(w for w, r in ENTRYPOINT_WORDS.items() if place in r.where.split(", "))


_OBJECT_KEYS = _keys_of("entrypoint object")
_OPTION_KEYS = _keys_of("option entry")
_COMMAND_KEYS = _keys_of("command entry")
_COMMAND_WORD = re.compile(r"[a-z][a-z0-9-]*\Z")
_RESERVED_ALIAS = "h"  # -h is help
_RESERVED_OPTION = "help"  # --help is help


def _entry_fail(code: int, manifest_path: Path, span: "_JsonObjectSpan", detail: str) -> NoReturn:
    """Does:    reports an `entrypoint` defect and stops the build.
    When:    every check of the `entrypoint` block: parse_entrypoint, _parse_option,
             _parse_commands, _check_commands, _check_aliases_and_order.
    Expects: code: the diagnostic number. manifest_path: the manifest. span: where in it.
             detail: what is wrong.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E<code>, fatal, so the build fails; without a CES engine, a ValueError naming
             the manifest, the detail and the code.
    """
    if ces._ces:
        ces._ces.report_fatal(code, str(manifest_path), span.line, span.col, at=span, detail=detail)
    raise ValueError(
        f'manifest {manifest_path.name}: "entrypoint": {detail} (E{code}). '
        f"See ENVZN_CONSTITUTION.md §I.N."
    )


def _parse_option(
    name: str, entry: object, manifest_path: Path, span: "_JsonObjectSpan"
) -> OptionSpec:
    """Does:    reads one `options` entry into an OptionSpec, checked against the manifest
             alone.
    When:    parse_entrypoint, for each entry of the `options` object.
    Expects: name: the entry's key, the options field it describes. entry: its value.
             manifest_path, span: where a diagnostic points.
    Returns: the OptionSpec; `help`, `alias` and `forward` default to "", the three flags
             to False. `type` and `forward` are stripped.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  each fatal through _entry_fail. E9066 when the entry is not an object, holds
             an unknown key, lacks a non-blank string `type`, has a non-string `help` or
             `alias`, a non-boolean `required`/`positional`/`command`, or a blank or
             non-string `forward`. E9067 when the alias is not one letter or is `h` (the
             help). E9068 when the option is named `help`, is a positional or required
             boolean, a positional with `forward`, or a `command` field that is also
             positional, aliased, forwarded or required.
    """

    def bad(detail: str) -> NoReturn:
        """Does:    reports an E9066 defect in this option entry.
        When:    _parse_option, for each shape check it fails.
        Expects: detail: what is wrong; the option's name is prefixed.
        Returns: never.
        Mutates: nothing.
        Fails:   never returns.
        Errors:  E9066 through _entry_fail, fatal, so the build fails.
        """
        _entry_fail(9066, manifest_path, span, f"option {name!r}: {detail}")

    if not isinstance(entry, dict):
        bad('an option entry is an object, e.g. { "type": "String" }')
    unknown = sorted(set(entry) - _OPTION_KEYS)
    if unknown:
        bad(
            f"unknown key {unknown[0]!r}; an option entry holds only "
            + ", ".join(sorted(_OPTION_KEYS))
        )
    kind = entry.get("type")
    if not isinstance(kind, str) or not kind.strip():
        bad('"type" is required: the field\'s declared type, e.g. "String" or "int64"')
    for key in ("help", "alias"):
        if key in entry and not isinstance(entry[key], str):
            bad(f'"{key}" is a string')
    for key in ("required", "positional", "command"):
        if key in entry and not isinstance(entry[key], bool):
            bad(f'"{key}" is true or false')
    if "forward" in entry and (
        not isinstance(entry["forward"], str) or not entry["forward"].strip()
    ):
        bad('"forward" names the program this option is handed to')
    if "alias" in entry:
        given = entry["alias"]
        if len(given) != 1 or not given.isalpha():
            _entry_fail(
                9067, manifest_path, span, f"option {name!r}: an alias is one letter, got {given!r}"
            )
        if given == _RESERVED_ALIAS:
            _entry_fail(
                9067, manifest_path, span, f"option {name!r}: -{_RESERVED_ALIAS} is the help"
            )
    spec = OptionSpec(
        name=name,
        type=kind.strip(),
        help=entry.get("help", ""),
        alias=entry.get("alias", ""),
        required=entry.get("required", False),
        positional=entry.get("positional", False),
        forward=entry.get("forward", "").strip(),
        command=entry.get("command", False),
    )
    rule = None
    if name == _RESERVED_OPTION:
        rule = f"no option may be named {_RESERVED_OPTION!r}: --help is the help"
    elif spec.type == "boolean" and spec.positional:
        rule = f"option {name!r} is a boolean flag, which has no position"
    elif spec.type == "boolean" and spec.required:
        rule = f"option {name!r} is a boolean flag; a required flag means nothing"
    elif spec.positional and spec.forward:
        rule = f"option {name!r} is positional, so it has no option name to forward"
    elif spec.command and (spec.positional or spec.alias or spec.forward or spec.required):
        rule = (
            f"option {name!r} receives the command word, so it is never positional, "
            "aliased, forwarded or required"
        )
    if rule:
        _entry_fail(9068, manifest_path, span, rule)
    return spec


def _scopes(option: OptionSpec, commands: tuple) -> "set[str] | None":
    """Does:    finds the commands an option belongs to: those whose `options` list names it.
    When:    _check_aliases_and_order.
    Expects: option: an OptionSpec. commands: the CommandSpecs, possibly empty.
    Returns: the command words; None for a global option (listed by no command, or a
             program without commands).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    owners = {c.word for c in commands if option.name in c.options}
    return owners or None


def _check_aliases_and_order(
    options: tuple, commands: tuple, manifest_path: Path, span: "_JsonObjectSpan"
) -> None:
    """Does:    checks rules that span options: an alias is used once within any command
             line, a program with commands has no global positional, and within a
             command a required positional never follows an optional one.
    When:    parse_entrypoint, after _check_commands.
    Expects: options: the parsed OptionSpecs, each alias's own shape already checked.
             commands: the CommandSpecs, possibly empty. manifest_path, span: where a
             diagnostic points.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  each fatal through _entry_fail. E9067 when two options share an alias and
             either is global or they share a command. E9068 for a global positional in a
             program with commands, and for a required positional after an optional one,
             in options order, within each command (or across all options without
             commands).
    """
    for i, a in enumerate(options):
        for b in options[i + 1 :]:
            if not a.alias or a.alias != b.alias:
                continue
            sa, sb = _scopes(a, commands), _scopes(b, commands)
            if sa is None or sb is None or sa & sb:
                _entry_fail(
                    9067,
                    manifest_path,
                    span,
                    f"options {a.name!r} and {b.name!r} both use -{a.alias}",
                )
    if commands:
        for o in options:
            if o.positional and _scopes(o, commands) is None:
                _entry_fail(
                    9068,
                    manifest_path,
                    span,
                    f"positional {o.name!r} belongs to no command; with commands, "
                    "every positional belongs to the commands that list it",
                )
    groups = [[o for o in options if c.word in (_scopes(o, commands) or set())] for c in commands]
    for group in groups or [list(options)]:
        optional_seen = None
        for o in group:
            if not o.positional:
                continue
            if not o.required:
                optional_seen = optional_seen or o.name
            elif optional_seen:
                _entry_fail(
                    9068,
                    manifest_path,
                    span,
                    f"required positional {o.name!r} follows optional positional "
                    f"{optional_seen!r}; required positionals come first",
                )


def _parse_commands(block: object, manifest_path: Path, span: "_JsonObjectSpan") -> tuple:
    """Does:    reads the `commands` block into CommandSpecs: each command word with only its
             help and the options it takes.
    When:    parse_entrypoint, when the object holds `commands`.
    Expects: block: the `commands` value. manifest_path, span: where a diagnostic points.
    Returns: a tuple of CommandSpec, in the block's order; `help` defaults to "" and
             `options` to ().
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  E9065 through _entry_fail, fatal, so the build fails: the block is not a
             non-empty object, a word is not lower-case letters, digits and `-` starting
             with a letter, an entry is not an object or holds an unknown key, `help` is
             not a string, or `options` is not a list of distinct non-empty names.
    """

    def bad(detail: str) -> NoReturn:
        """Does:    reports an E9065 defect in the `commands` block.
        When:    _parse_commands, for each check it fails.
        Expects: detail: what is wrong.
        Returns: never.
        Mutates: nothing.
        Fails:   never returns.
        Errors:  E9065 through _entry_fail, fatal, so the build fails.
        """
        _entry_fail(9065, manifest_path, span, detail)

    if not isinstance(block, dict) or not block:
        bad('"commands" is an object with at least one command word')
    out = []
    for word, entry in block.items():
        if not isinstance(word, str) or not _COMMAND_WORD.match(word):
            bad(f"command word {word!r}: lower-case letters, digits and -, starting with a letter")
        if not isinstance(entry, dict):
            bad(f'command {word!r}: an object, e.g. {{ "help": "...", "options": [...] }}')
        unknown = sorted(set(entry) - _COMMAND_KEYS)
        if unknown:
            bad(
                f"command {word!r}: unknown key {unknown[0]!r}; a command holds only "
                + ", ".join(sorted(_COMMAND_KEYS))
            )
        if "help" in entry and not isinstance(entry["help"], str):
            bad(f'command {word!r}: "help" is a string')
        listed = entry.get("options", [])
        if (
            not isinstance(listed, list)
            or not all(isinstance(n, str) and n for n in listed)
            or len(set(listed)) != len(listed)
        ):
            bad(f'command {word!r}: "options" is a list of field names, each once')
        out.append(CommandSpec(word=word, help=entry.get("help", ""), options=tuple(listed)))
    return tuple(out)


def _check_commands(
    options: tuple, commands: tuple, manifest_path: Path, span: "_JsonObjectSpan"
) -> None:
    """Does:    checks that the command field and the `commands` block come together.
    When:    parse_entrypoint, after the options and commands are read.
    Expects: options: the parsed OptionSpecs. commands: the CommandSpecs, possibly empty.
             manifest_path, span: where a diagnostic points.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  E9068 through _entry_fail, fatal, so the build fails: commands with no
             `"command": true` option, such an option with no commands, two such options,
             or a command that lists the command field among its options.
    """
    fields = [o for o in options if o.command]
    if commands and not fields:
        _entry_fail(
            9068,
            manifest_path,
            span,
            'a program with "commands" needs one option '
            'with "command": true, the enum field that receives the command',
        )
    if fields and not commands:
        _entry_fail(
            9068,
            manifest_path,
            span,
            f'option {fields[0].name!r} receives a command, but there is no "commands" block',
        )
    if len(fields) > 1:
        _entry_fail(
            9068,
            manifest_path,
            span,
            f"options {fields[0].name!r} and {fields[1].name!r} "
            "both receive the command; there is one",
        )
    for c in commands:
        for name in c.options:
            if fields and name == fields[0].name:
                _entry_fail(
                    9068,
                    manifest_path,
                    span,
                    f"command {c.word!r} lists {name!r}, the "
                    "field that receives the command, which is no option",
                )


def parse_entrypoint(
    value: object, manifest: ModuleManifest, manifest_path: Path, span: "_JsonObjectSpan"
) -> EntryPoint:
    """Does:    reads the manifest's `entrypoint`, in either form: a
             string naming the entry class, or an object with `start` and optionally
             `options`, `commands` and `after-double-dash`.
    When:    load_entrypoint_manifest, when the manifest has the key;
             tests/test_entrypoint_manifest.py.
    Expects: value: the `entrypoint` value. manifest: the module's manifest, for its name.
             manifest_path, span: where a diagnostic points.
    Returns: the EntryPoint: the class name, the options, `after_double_dash` stripped or
             None, and the commands. A non-object value gives an EntryPoint with the class
             name alone.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  E9065 through _entry_fail, fatal, so the build fails: an unknown key, no
             `start` or a non-string one, a blank or non-string `after-double-dash`, or
             `options` that is not an object. E9055, E9056, E9057 and W9059 come from
             _parse_entrypoint_key; E9065 to E9068 from the option and command checks.

    Everything checkable from the manifest alone is checked here; the checks against the
    options class's fields run in the analyzer.
    """
    if not isinstance(value, dict):
        return EntryPoint(class_name=_parse_entrypoint_key(value, manifest, manifest_path, span))
    unknown = sorted(set(value) - _OBJECT_KEYS)
    if unknown:
        _entry_fail(
            9065,
            manifest_path,
            span,
            f"unknown key {unknown[0]!r}; the object holds only " + ", ".join(sorted(_OBJECT_KEYS)),
        )
    if "start" not in value:
        _entry_fail(
            9065,
            manifest_path,
            span,
            f'"start" is required: "start": "{manifest.name}::Main::start"',
        )
    if not isinstance(value["start"], str):
        _entry_fail(9065, manifest_path, span, '"start" is a string, "<module>::<Class>::start"')
    class_name = _parse_entrypoint_key(value["start"], manifest, manifest_path, span)
    after = value.get("after-double-dash")
    if "after-double-dash" in value and (not isinstance(after, str) or not after.strip()):
        _entry_fail(
            9065,
            manifest_path,
            span,
            '"after-double-dash" names the program the words after -- go to',
        )
    block = value.get("options", {})
    if not isinstance(block, dict):
        _entry_fail(9065, manifest_path, span, '"options" is an object, one entry per field')
    options = []
    for name, entry in block.items():
        options.append(_parse_option(name, entry, manifest_path, span))
    commands = (
        _parse_commands(value["commands"], manifest_path, span) if "commands" in value else ()
    )
    _check_commands(tuple(options), commands, manifest_path, span)
    _check_aliases_and_order(tuple(options), commands, manifest_path, span)
    return EntryPoint(
        class_name=class_name,
        options=tuple(options),
        after_double_dash=after.strip() if isinstance(after, str) else None,
        commands=commands,
    )


def _parse_entrypoint_key(
    value: object, manifest: ModuleManifest, manifest_path: Path, span: _JsonObjectSpan
) -> str:
    """Does:    validates an entry-class string and returns its class part.
    When:    parse_entrypoint, for a string `entrypoint` and for the object's `start`.
    Expects: value: the string; any other type is malformed. manifest: the module's
             manifest, for its name. manifest_path, span: where a diagnostic points.
    Returns: the class name. The full form is `<module>::<Class>::start`; the short forms
             `<Class>` and `<Class>::start` are accepted with W9059.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  each fatal, so the build fails; without a CES engine, a ValueError. E9055 when
             the value is not a string of 1–3 non-empty `::` parts free of whitespace;
             E9056 when the method part is not `start`; E9057 when the module part is not
             this module. W9059, a warning, for a short form.
    """
    src = str(manifest_path)
    parts = value.split("::") if isinstance(value, str) else []
    if (
        not isinstance(value, str)
        or not 1 <= len(parts) <= 3
        or any(not p or any(c.isspace() for c in p) for p in parts)
    ):
        if ces._ces:
            ces._ces.report_fatal(
                9055,
                src,
                span.line,
                span.col,
                at=span,
                detail=f'got {value!r}; write "{manifest.name}::Main::start"',
            )
        raise ValueError(
            f'manifest {manifest_path.name}: "entrypoint" must be '
            f'"<module>::<Class>::start" (got {value!r}). '
            f"See ENVZN_CONSTITUTION.md §I.N.c.v."
        )
    module: str | None = None
    method: str | None = None
    if len(parts) == 3:
        module, cls, method = parts
    elif len(parts) == 2:
        cls, method = parts
    else:
        cls = parts[0]
    if method is not None and method != "start":
        if ces._ces:
            ces._ces.report_fatal(9056, src, span.line, span.col, at=span, detail=f"got {method!r}")
        raise ValueError(
            f"manifest {manifest_path.name}: the entry method must be "
            f"`start` (the TaskStarter contract), got {method!r}. "
            f"See ENVZN_CONSTITUTION.md §I.N.c.v."
        )
    if module is not None and module != manifest.name:
        if ces._ces:
            ces._ces.report_fatal(
                9057,
                src,
                span.line,
                span.col,
                at=span,
                detail=f"names module {module!r}; this module is {manifest.name!r}",
            )
        raise ValueError(
            f'manifest {manifest_path.name}: "entrypoint" names module '
            f"{module!r}, but this module is {manifest.name!r}. "
            f"See ENVZN_CONSTITUTION.md §I.N.c.v."
        )
    if len(parts) < 3:
        if ces._ces:
            ces._ces.report_warning(
                9059,
                src,
                span.line,
                span.col,
                at=span,
                detail=f'write "{manifest.name}::{cls}::start"',
            )
    return cls


_STACK_MIN = 512 * 1024
_STACK_MAX = 32 * 1024 * 1024
_STACK_STEP = 16 * 1024  # the Apple-silicon page; pthread_attr_setstacksize wants whole pages
_STACK_FORM = re.compile(r"[1-9][0-9]*[KM]")


def parse_thread_stack_size(value: object) -> tuple[int | None, str]:
    """Does:    validates a "thread-stack-size" value: `<n>K` or `<n>M`, 512K to 32M, a
             multiple of 16K.
    When:    load_thread_stack_size; tests/test_thread_stack_size.py.
    Expects: value: the manifest value, of any type.
    Returns: `(bytes, "")` when valid, else `(None, why)` with the reason as a clause.
    Mutates: nothing.
    Fails:   returns `(None, why)` for a non-string, a malformed size, one below 512K or
             above 32M, or one that is not a whole number of 16K pages.
    Errors:  never.
    """
    if not isinstance(value, str) or not _STACK_FORM.fullmatch(value):
        return None, 'write a size like "8M" or "512K"'
    n = int(value[:-1]) * (1024 if value[-1] == "K" else 1024 * 1024)
    if n < _STACK_MIN:
        return None, "below the 512K minimum"
    if n > _STACK_MAX:
        return None, "above the 32M maximum"
    if n % _STACK_STEP != 0:
        return None, "not a multiple of 16K"
    return n, ""


def load_thread_stack_size(folder: Path, manifest: ModuleManifest) -> int | None:
    """Does:    reads the executable's thread stack size in bytes.
    When:    driver/module_build.compile_module, after the entry point, storing it as
             manifest.thread_stack_bytes.
    Expects: folder: the module's folder. manifest: its manifest.
    Returns: the size in bytes; None when the manifest does not set it (the 8 MB default).
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  E9060, anchored on the `"thread-stack-size"` key, when the value is
             malformed or out of range, or when a library sets it: only an executable has
             threads of its own to size. Fatal, so the build fails; without a CES engine,
             a ValueError.

    It sizes every task thread (`ev_thread_start`) and, through the link, the main thread
    on macOS.
    """
    value = manifest.thread_stack_size
    if value is None:
        return None
    manifest_path = folder / f"{manifest.name}.json"
    try:
        text = manifest_path.read_text() if manifest_path.exists() else ""
    except OSError:
        text = ""
    span = _JsonObjectSpan.key(text, "thread-stack-size")
    src = str(manifest_path)
    if manifest.target != "executable":
        detail = 'only an executable sets "thread-stack-size"; remove it from this library'
    else:
        n, why = parse_thread_stack_size(value)
        if n is not None:
            return n
        detail = f'got {value!r}: {why}; write "8M" (512K to 32M, in steps of 16K)'
    if ces._ces:
        ces._ces.report_fatal(9060, src, span.line, span.col, at=span, detail=detail)
    raise ValueError(
        f'manifest {manifest_path.name}: "thread-stack-size": {detail}. '
        f"See ENVZN_CONSTITUTION.md §I.N."
    )


def load_entrypoint_manifest(folder: Path, manifest: ModuleManifest) -> EntryPoint | None:
    """Does:    resolves the entry class of a module from the manifest's `entrypoint` key.
    When:    driver/module_build.compile_module, after the manifest is loaded and the
             target checked.
    Expects: folder: the module's folder. manifest: its manifest.
    Returns: the EntryPoint for an executable module (from parse_entrypoint); None for a
             module that is not an executable and declares none.
    Mutates: nothing.
    Fails:   never quietly. A leftover `entrypoint.json` is never read; it is only named
             in E9032's detail.
    Errors:  each fatal, so the build fails; without a CES engine, the exception named.
             E9033 (ValueError) when a `shared_library` declares the key. E9032
             (FileNotFoundError) when an executable has no key. E9055–E9057, W9059 and
             E9065–E9068 propagate from parse_entrypoint.

    The manifest's `entrypoint` key is the only way to name the entry class
    (`entrypoint.json` is retired and never read). The key is a string,
    `<module>::<Class>::start`, or an object with `start` and, for a program
    that takes arguments, `options`, `commands` and `after-double-dash`
    (parse_entrypoint).

    Per CONSTITUTION I.N.c.v (the program entry):
      - `target: "executable"` MUST declare an entry point — E9032.
      - `target: "shared_library"` MUST NOT declare one — E9033.
      - the key must be 1–3 non-empty `::` parts (E9055), its method part
        `start` (E9056), its module part this module's `name` (E9057); a
        short form is accepted with warning W9059.
      - the object form's own rules are E9065–E9068.

    Semantic checks against the program AST (the class exists, IMPLEMENTS
    TaskStarter or TaskStarterWithOptions, declares no INIT) run later in the
    analyzer pass (E9036, E9037, E9069), where the program is available.
    """
    is_executable = manifest.target == "executable"
    is_library = manifest.target == "shared_library"
    manifest_path = folder / f"{manifest.name}.json"
    try:
        text = manifest_path.read_text() if manifest_path.exists() else ""
    except OSError:
        text = ""
    key_span = _JsonObjectSpan.key(text, "entrypoint")
    has_key = manifest.entrypoint is not None
    file_path = folder / "entrypoint.json"
    # Program-entry design: `entrypoint.json` is RETIRED; the
    # manifest's key is the only way to name the entry class. A leftover file is never
    # read, and is named in E9032's detail when it is all a module has.
    stale_file = file_path.exists()
    # DEAD-CANDIDATE 2026-12-03 — `has_file` was the constant False, so every arm below that
    # needed it true (the file-only and both-named library cases) never ran; each condition
    # now drops it, its original kept as a comment directly above. Remove after a clean
    # full run:
    # has_file = False

    # if is_library and (has_key or has_file):
    if is_library and has_key:
        # Libraries are loaded by other modules, never invoked as programs.
        # if has_key and has_file:
        #     _which = 'the manifest declares "entrypoint" and entrypoint.json exists'
        # elif has_key:
        #     _which = 'the manifest declares "entrypoint"'
        # else:
        #     _which = "entrypoint.json exists"
        _which = 'the manifest declares "entrypoint"'
        if ces._ces:
            if has_key:
                ces._ces.report_fatal(
                    9033,
                    str(manifest_path),
                    key_span.line,
                    key_span.col,
                    at=key_span,
                    detail=_which,
                )
            # else:
            #     ces._ces.report_fatal(9033, str(file_path), 0, 0, detail=_which)
        raise ValueError(
            f"shared_library module at {folder} declares an entry point "
            f"({_which}) — libraries are loaded by other modules, not "
            f"invoked as programs. Remove the entry point or change target "
            f"to executable. See ENVZN_CONSTITUTION.md §I.N.c.v."
        )
    if not is_executable:
        return None

    # if not has_key and not has_file:
    if not has_key:
        retired = (
            " (entrypoint.json is retired and no longer read: move its class into the key)"
            if stale_file
            else ""
        )
        if ces._ces:
            ces._ces.report_fatal(
                9032,
                str(folder),
                0,
                0,
                detail=f'add "entrypoint": "{manifest.name}::Main::start" '
                f"to {manifest.name}.json{retired}",
            )
        raise FileNotFoundError(
            f"Executable module at {folder} requires an entry point: add "
            f'"entrypoint": "{manifest.name}::Main::start" to '
            f"{manifest.name}.json. See ENVZN_CONSTITUTION.md §I.N.c.v."
        )

    class_name: str | None = None
    parsed: EntryPoint | None = None
    if has_key:
        parsed = parse_entrypoint(manifest.entrypoint, manifest, manifest_path, key_span)
        class_name = parsed.class_name
    assert class_name is not None
    if parsed is not None:
        return parsed
    return EntryPoint(class_name=class_name)
