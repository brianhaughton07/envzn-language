# compiler/driver/manifests.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Reading a module's manifests: `<Module>.json` (with located JSON-syntax diagnostics),
the lint overrides, and `entrypoint.json` with its entry-class check. Moved out of
module_driver.py in Phase 3 of 11 of the compiler stage restructure."""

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
    """V1 Part E — extract the dependency / build / foreign sections from a
    manifest dict. The same key shapes are accepted from a legacy
    `dependencies.json` dict (transitional fallback). A malformed
    `dependencies` section is reported as a located E9014, never a raw
    KeyError/TypeError traceback (Bug #246). `source` is the manifest path
    for the diagnostic location."""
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
        # `version` is optional (Brian, 2026-11-13): an in-tree dependency names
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
        # Bug #7: `nativeSources` is a sibling of `dependencies`/`buildFlags`.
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
    # #34 Layer A, first of two checks. Literal text only — a `${VAR}` hiding a
    # banned flag survives this and is caught post-expansion. Here for the
    # LOCATION: this fires naming the manifest that declared it.
    _reject_banned_buildflags(build_flags, source or "<manifest>", expanded=False)
    return deps, build_flags, foreign


class _JsonObjectSpan:
    """A span carrier for a defect in a JSON manifest (#15 spans).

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
        self.line = line
        self.col = col
        self.end_line = end_line or line
        self.end_col = end_col or (col + 1)

    @classmethod
    def opening_brace(cls, text: str) -> "_JsonObjectSpan":
        """The top-level `{`, 1-based. Falls back to 1:1 when there is none
        (an array, or an empty file) — a point at the head of the file still
        beats the `0:0` that renders as no span at all."""
        i = text.find("{")
        if i < 0:
            return cls()
        return cls(line=text.count("\n", 0, i) + 1, col=i - text.rfind("\n", 0, i))

    @classmethod
    def key(cls, text: str, key: str) -> "_JsonObjectSpan":
        """The span of the quoted key `"<key>"`, 1-based; the opening brace
        when the key cannot be found textually."""
        needle = f'"{key}"'
        i = text.find(needle)
        if i < 0:
            return cls.opening_brace(text)
        line = text.count("\n", 0, i) + 1
        col = i - text.rfind("\n", 0, i)
        return cls(line=line, col=col, end_line=line, end_col=col + len(needle))


def dependency_anchor(folder: Path, dep_name: "str | None" = None) -> tuple[str, int, int]:
    """(file, line, col) a dependency diagnostic points at: the manifest that DECLARES
    the module's dependencies — `<Module>.json`, or a legacy `dependencies.json` — at
    the quoted `"<dep_name>"`, or at the manifest's opening brace for a dependency it
    does not list by name (the implicit kernel, a transitive hop). 1-based.

    For the SOURCE dependency diagnostics — E9019, E9020, E9021, which are about what
    the manifest says. They reported `<folder>/dependencies.json:0:0`, a file most
    modules no longer have, at a position that renders as no span (gh #475). The
    RESOURCE ones (E9002, E9018, E9042) name the missing or unreadable file instead
    and never a line (`ErrorMessage.scope`)."""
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
    """Load `<ModuleName>.json` from the module folder.

    Convention: each module's manifest is named after the module itself
    (e.g., Networking/Networking.json, Data/Data.json, kernel/ENVZN.json).
    The compiler scans the folder for `*.json` files (excluding
    dependencies.json) and uses the one whose `name` field matches its
    own filename stem. This makes manifest files self-describing — the
    filename alone identifies which module the file declares.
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
            # #15 spans — E9013 rendered `0:0` until 2026-09-23: it passed a
            # hardcoded line/col and no `at=`, so the report carried no caret at
            # all and the developer got the file name and nothing else. A
            # manifest is not Envzn source, so there is no node to point at; the
            # brace of the incomplete object is the anchor (see _JsonObjectSpan).
            #
            # `detail` fixes the second half of the same defect: the catalog
            # message names all three required fields unconditionally, so a
            # manifest that already declared `name` and `version` was still told
            # it was "missing fields: name, version, target" — two thirds of that
            # is wrong, and the developer has to diff the list against their own
            # file to find which third is real.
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
        # E9017 IS A RESOURCE DIAGNOSTIC AND CARRIES NO SPAN, DELIBERATELY
        # (Brian's ruling, 2026-09-23). Two classes of error exist and they want
        # different shapes: one is about a TOKEN in source, which is what #15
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
            f"See ENVZN_CONSTITUTION.md §17 Module system."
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

    # DESIGN_QUEUE #13 (2026-08-20): `language_version` is OBSOLETE — Envzn has a
    # single rule set and the 1.x/2.0 split is gone. The key is no longer read for
    # meaning, but it IS still read to diagnose, because silence here would be the
    # worst outcome: a module whose manifest still says "1.x" would be compiled
    # under the strict rules it explicitly did not ask for, and the developer would
    # meet that as a wall of unrelated diagnostics with nothing naming the cause.
    #
    # E9045 is RETARGETED rather than retired (as E4023/E1151 were for LABEL/LOOP):
    # it fires on any value that is not "2.0" — "1.x" and garbage alike — and stays
    # silent for "2.0" and for absence, so the ~1,200 manifests still carrying the
    # key are unaffected and need no sweep.
    # DEAD-CANDIDATE 2026-10-30 (program-entry design): `language_version` is removed from
    # every manifest, so there is no value left to diagnose; E9045 is retired with this.
    # _obsolete_lang = data.get("language_version")
    # if _obsolete_lang is not None and _obsolete_lang != "2.0":
    #     if ces._ces:
    #         ces._ces.report_fatal(9045, str(p), 0, 0,
    #                               detail=f"got {_obsolete_lang!r}")
    #     raise ValueError(
    #         f"`language_version` is obsolete and {p.name} declares "
    #         f"'{_obsolete_lang}'. Envzn has a single rule set — the 1.x/2.0 split "
    #         f"was removed. Delete the key from the manifest. See "
    #         f"ENVZN_CONSTITUTION.md §I.N."
    #     )

    # V1 Part E manifest merge (2026-05-17): `dependencies`, `foreign`, and
    # `buildFlags` now live inline in `<ModuleName>.json`. Transitional: if the
    # manifest declares none of those keys and a legacy `dependencies.json`
    # exists, read it instead so un-migrated modules keep building.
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
        # Manifest keys are hyphenated (Brian, 2026-10-30). The underscore spelling is
        # read only until migrations/program_entry/script_c has rewritten every manifest.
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
    """Normalize a manifest `lint` block (`{code-string: severity}`) into the
    `{int_code: severity}` map the CES lint sink consumes (linter-design.md §4).

    Keys may be written with or without a letter prefix — `"W10061"`, `"E2069"`,
    or `"10061"` all resolve to the integer code. Values must be one of
    `off`/`info`/`warn`/`error`. Malformed entries are skipped with a warning
    rather than failing the run — a typo in lint config must not abort linting."""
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


# DEAD-CANDIDATE 2026-10-30 (program-entry design §6): entrypoint.json is never read,
# so nothing calls this; E9034/E9035 are retired with it.
# def _read_entrypoint_json(path: Path) -> str:
#     """Parse a sibling `entrypoint.json` and return its `class` field.
#     E9034 (malformed JSON / not an object) and E9035 (no string `class`)
#     fire here, exactly as they did before the manifest key existed."""
#     try:
#         data = json.loads(path.read_text())
#     except (json.JSONDecodeError, OSError):
#         if ces._ces:
#             ces._ces.report_fatal(9034, str(path), 0, 0)
#         raise ValueError(
#             f"entrypoint.json at {path} is malformed JSON. "
#             f"Expected an object with a 'class' field. "
#             f"See ENVZN_CONSTITUTION.md §21."
#         ) from None
#     if not isinstance(data, dict):
#         if ces._ces:
#             ces._ces.report_fatal(9034, str(path), 0, 0)
#         raise ValueError(
#             f"entrypoint.json at {path} must be a JSON object "
#             f"(got {type(data).__name__}). "
#             f"See ENVZN_CONSTITUTION.md §21."
#         )
#     class_name = data.get("class")
#     if not isinstance(class_name, str) or not class_name:
#         if ces._ces:
#             ces._ces.report_fatal(9035, str(path), 0, 0)
#         raise ValueError(
#             f"entrypoint.json at {path} must declare a 'class' field of "
#             f"type string naming the entry class. "
#             f"See ENVZN_CONSTITUTION.md §21."
#         )
#     return class_name


class EntrypointWord(NamedTuple):
    """One word of the `entrypoint` block: where it may appear, what it holds, its
    default when left out, and what it means."""

    where: str
    value: str
    default: str
    meaning: str


# Every word with a meaning in the manifest's `entrypoint` block, in ONE place
# (program-entry design §2, Brian 2026-10-30). The parser below reads this table and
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
    return frozenset(w for w, r in ENTRYPOINT_WORDS.items() if place in r.where.split(", "))


_OBJECT_KEYS = _keys_of("entrypoint object")
_OPTION_KEYS = _keys_of("option entry")
_COMMAND_KEYS = _keys_of("command entry")
_COMMAND_WORD = re.compile(r"[a-z][a-z0-9-]*\Z")
_RESERVED_ALIAS = "h"  # -h is help
_RESERVED_OPTION = "help"  # --help is help


def _entry_fail(code: int, manifest_path: Path, span: "_JsonObjectSpan", detail: str) -> NoReturn:
    """Report an `entrypoint` defect and stop the build."""
    if ces._ces:
        ces._ces.report_fatal(code, str(manifest_path), span.line, span.col, at=span, detail=detail)
    raise ValueError(
        f'manifest {manifest_path.name}: "entrypoint": {detail} (E{code}). '
        f"See ENVZN_CONSTITUTION.md §I.N."
    )


def _parse_option(
    name: str, entry: object, manifest_path: Path, span: "_JsonObjectSpan"
) -> OptionSpec:
    """One `options` entry, checked against the manifest alone (E9066, E9068)."""

    def bad(detail: str) -> NoReturn:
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
    """The commands an option belongs to; None for a global (every command, or a
    program without commands)."""
    owners = {c.word for c in commands if option.name in c.options}
    return owners or None


def _check_aliases_and_order(
    options: tuple, commands: tuple, manifest_path: Path, span: "_JsonObjectSpan"
) -> None:
    """Across the options: an alias is used once within any command line (E9067); a
    required positional never follows an optional one within a command, and a program
    with commands has no global positional (E9068). Each alias's own shape was checked
    as it was read."""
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
    """The `commands` block (E9065): command words, each with only help and options."""

    def bad(detail: str) -> NoReturn:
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
    """The command field and the commands block come together (E9068)."""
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
    """The manifest's `entrypoint`, in either form (program-entry design §2): a string
    naming the entry class, or an object with `start` and optionally `options` and
    `after-double-dash`. Everything checkable from the manifest alone is checked here;
    the checks against the options class's fields run in the analyzer."""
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
    """Validate the manifest's `entrypoint` value and return the class part.

    Full form `<module>::<Class>::start`; the short forms `<Class>` and
    `<Class>::start` are accepted with W9059. E9055 malformed, E9056 method
    is not `start`, E9057 module part is not this module."""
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
            f"See ENVZN_CONSTITUTION.md §21."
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
            f"See ENVZN_CONSTITUTION.md §21."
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
            f"See ENVZN_CONSTITUTION.md §21."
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
    """Validate a "thread-stack-size" value: `<n>K` or `<n>M`, 512K to 32M, a
    multiple of 16K (§9.9 ruling 3). Returns `(bytes, "")`, or `(None, why)`."""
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
    """The executable's thread stack size in bytes, or None for the 8 MB default.

    It sizes every task thread (`ev_thread_start`) and, through the link, the
    main thread on macOS. E9060 when the value is malformed or out of range, or
    when a library sets it: only an executable has threads of its own to size."""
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
    """Resolve the entry class of a module.

    The manifest's `entrypoint` key is the only way to name the entry class
    (program-entry design, 2026-10-30; `entrypoint.json` is retired and never
    read). The key is a string, `<module>::<Class>::start`, or an object with
    `start` and, for a program that takes arguments, `options`, `commands` and
    `after-double-dash` (parse_entrypoint).

    Per CONSTITUTION §21 (Entry Point and System Singleton):
      - `target: "executable"` MUST declare an entry point — E9032.
      - `target: "shared_library"` MUST NOT declare one — E9033.
      - the key must be 1–3 non-empty `::` parts (E9055), its method part
        `start` (E9056), its module part this module's `name` (E9057); a
        short form is accepted with warning W9059.
      - the object form's own rules are E9065–E9068.

    Returns the `EntryPoint` for an executable module; `None` for a
    non-executable module that declares none.

    Semantic checks against the program AST (the class exists, IMPLEMENTS
    TaskStarter or TaskStarterWithOptions, declares no INIT) run later in the
    analyzer pass (E9036, E9037, E9069), where the program is available."""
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
    # Program-entry design (Brian, 2026-10-30): `entrypoint.json` is RETIRED; the
    # manifest's key is the only way to name the entry class. A leftover file is never
    # read, and is named in E9032's detail when it is all a module has.
    stale_file = file_path.exists()
    has_file = False

    if is_library and (has_key or has_file):
        # Libraries are loaded by other modules, never invoked as programs.
        if has_key and has_file:
            _which = 'the manifest declares "entrypoint" and entrypoint.json exists'
        elif has_key:
            _which = 'the manifest declares "entrypoint"'
        else:
            _which = "entrypoint.json exists"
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
            else:
                ces._ces.report_fatal(9033, str(file_path), 0, 0, detail=_which)
        raise ValueError(
            f"shared_library module at {folder} declares an entry point "
            f"({_which}) — libraries are loaded by other modules, not "
            f"invoked as programs. Remove the entry point or change target "
            f"to executable. See ENVZN_CONSTITUTION.md §21."
        )
    if not is_executable:
        return None

    if not has_key and not has_file:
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
            f"{manifest.name}.json. See ENVZN_CONSTITUTION.md §21."
        )

    class_name: str | None = None
    parsed: EntryPoint | None = None
    if has_key:
        parsed = parse_entrypoint(manifest.entrypoint, manifest, manifest_path, key_span)
        class_name = parsed.class_name
    # DEAD-CANDIDATE 2026-10-30: has_file is always False (the file is never read), so
    # this branch and E9058 cannot fire.
    # if has_file:
    #     file_class = _read_entrypoint_json(file_path)
    #     if class_name is not None and file_class != class_name:
    #         if ces._ces:
    #             ces._ces.report_fatal(
    #                 9058, str(manifest_path), key_span.line, key_span.col,
    #                 at=key_span,
    #                 detail=f"manifest names {class_name!r}, "
    #                        f"entrypoint.json names {file_class!r}")
    #         raise ValueError(
    #             f"manifest {manifest_path.name} names entry class "
    #             f"{class_name!r} but entrypoint.json names {file_class!r}. "
    #             f"Remove entrypoint.json or make the two agree. "
    #             f"See ENVZN_CONSTITUTION.md §21.")
    #     if class_name is None:
    #         class_name = file_class
    assert class_name is not None
    if parsed is not None:
        return parsed
    return EntryPoint(class_name=class_name)
