# ─────────────────────────────────────────────────────────────────────────────
# compiler/parse/kernel_scan.py — token scan of ENVZN.headers into a KernelInventory
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""Scan `ENVZN.headers` into a `KernelInventory` by reading declaration headers
off the token stream. The scan runs the lexer, so it lives with the lexer; the
inventory it returns lives in `common/`. The build does not call it: the
inventory comes from the parsed headers (`kernel_inventory.inventory_from_program`).
Tests (test_staged_kernel) still call `scan`."""

from __future__ import annotations

from pathlib import Path

from compiler.common.kernel_inventory import KernelInventory
from compiler.parse.tokens import tokenize, TK


#: Filled by `scan_tokens` as a side channel — the supertype names per
#: declaration, so `scan` can build the is-a closure without a second walk.
_SUPERS_SINK: dict = {}

#: Same side channel for the DECLARATION KEYWORD per type ("CLASS",
#: "INTERFACE", …) — the difference between "is an iterator" and "is an
#: iterator INTERFACE", which two compiler lists need to tell apart.
_KIND_SINK: dict = {}

#: The declaration keywords that introduce a named type.
_TYPE_KEYWORDS = ("CLASS", "INTERFACE", "STRUCT", "ENUM", "GROUP", "NAMESPACE")


def scan_group_members(toks: list) -> dict:
    """Does:    lists the members of every `GROUP Name { A, B, C }` in a token stream.
    When:    scan, building the inventory's group table.
    Expects: toks: the tokens of `ENVZN.headers`.
    Returns: `{group_name: [member, ...]}`, members as written; empty when there are no groups.
             A group declared twice keeps its first member list.
    Mutates: nothing.
    Fails:   a shape this does not recognise costs that one group, never the file; an
             unclosed group takes its identifiers to the end of the stream.
    Errors:  never.
    """
    members_by_group: dict = {}
    position, token_count = 0, len(toks)
    while position < token_count:
        token = toks[position]
        # Anything but the `GROUP Name {` opening is not a group declaration; step past it.
        if not (
            token.kind == TK.KEYWORD
            and token.value == "GROUP"
            and position + 2 < token_count
            and toks[position + 1].kind == TK.IDENT
            and toks[position + 2].kind == TK.LBRACE
        ):
            position += 1
            continue
        group_name = toks[position + 1].value
        members: list = []
        member_position = position + 3
        while member_position < token_count and toks[member_position].kind != TK.RBRACE:
            # Members are the identifiers; the commas between them are skipped.
            if toks[member_position].kind == TK.IDENT:
                members.append(toks[member_position].value)
            member_position += 1
        members_by_group.setdefault(group_name, members)
        position = member_position + 1
    return members_by_group


def scan_tokens(toks: list) -> dict:
    """Does:    maps each declared type name to its type parameters, read off a token stream.
    When:    scan; tests (test_parse_silent_paths).
    Expects: toks: the tokens of `ENVZN.headers`.
    Returns: `{name: [params]}`, empty params for a non-parametric type. The first
             declaration of a name wins.
    Mutates: the module-level _SUPERS_SINK (name -> supertype names) and _KIND_SINK (name ->
             declaration keyword): both are cleared, then filled, as a side channel for scan.
    Fails:   an unfamiliar construct costs its own declaration, not the scan.
    Errors:  never.

    Walks for a declaration keyword (CLASS, INTERFACE, STRUCT, ENUM, GROUP, NAMESPACE), takes
    the identifier after it, then the optional parameter tail in either spelling, `[K, V]` or
    `OF T`, and the bare identifiers of an EXTENDS / IMPLEMENTS clause up to the `{`.
    """
    type_parameters_by_name: dict = {}
    supertypes_by_name: dict = _SUPERS_SINK
    supertypes_by_name.clear()
    declaration_keyword_by_name: dict = _KIND_SINK
    declaration_keyword_by_name.clear()
    position, token_count = 0, len(toks)
    while position < token_count:
        declaration_token = toks[position]
        # Only a type-introducing keyword starts a declaration worth recording.
        if declaration_token.kind != TK.KEYWORD or declaration_token.value not in _TYPE_KEYWORDS:
            position += 1
            continue
        # A keyword with no name after it is a shape we do not recognise; skip it.
        if position + 1 >= token_count or toks[position + 1].kind != TK.IDENT:
            position += 1
            continue
        type_name = toks[position + 1].value
        type_parameters: list = []
        cursor = position + 2
        # `Name[K, V]` — collect the top-level identifiers inside the brackets.
        if cursor < token_count and toks[cursor].kind == TK.LBRACKET:
            cursor += 1
            depth = 1
            while cursor < token_count and depth:
                bracket_token = toks[cursor]
                # A nested `[` belongs to a type argument, not a new parameter.
                if bracket_token.kind == TK.LBRACKET:
                    depth += 1
                elif bracket_token.kind == TK.RBRACKET:
                    depth -= 1
                    # The closing bracket of the parameter list ends the tail.
                    if not depth:
                        break
                # Only depth-1 identifiers are the declared parameters themselves.
                elif depth == 1 and bracket_token.kind == TK.IDENT:
                    type_parameters.append(bracket_token.value)
                cursor += 1
        # `Name OF T` — the single-parameter spelling.
        elif (
            cursor < token_count
            and toks[cursor].kind == TK.KEYWORD
            and toks[cursor].value == "OF"
            and cursor + 1 < token_count
            and toks[cursor + 1].kind == TK.IDENT
        ):
            type_parameters.append(toks[cursor + 1].value)
        # A later declaration of the same name does not overwrite an earlier
        # one: the headers list a type once, and a duplicate means a nested or
        # forward form we would rather ignore than trust.
        # The SUPERTYPE clause, if any: everything between EXTENDS/IMPLEMENTS
        # and the opening brace, reduced to bare identifiers. Enough to answer
        # "does this extend Iterator" without parsing type arguments.
        supertype_names: list = []
        clause_position = cursor
        seen_supertype_keyword = False
        while clause_position < token_count and toks[clause_position].kind != TK.LBRACE:
            clause_token = toks[clause_position]
            # Identifiers count as supertypes only once EXTENDS/IMPLEMENTS has opened the clause.
            if clause_token.kind == TK.KEYWORD and clause_token.value in ("EXTENDS", "IMPLEMENTS"):
                seen_supertype_keyword = True
            elif seen_supertype_keyword and clause_token.kind == TK.IDENT:
                supertype_names.append(clause_token.value)
            clause_position += 1
        type_parameters_by_name.setdefault(type_name, type_parameters)
        supertypes_by_name.setdefault(type_name, supertype_names)
        declaration_keyword_by_name.setdefault(type_name, declaration_token.value)
        position += 2
    return type_parameters_by_name


# The token scan of a staged ENVZN.headers, kept for the staged-kernel tests; the compiler reads
# the kernel inventory another way.
def scan(headers_path: "Path | str") -> KernelInventory:
    """Does:    reads and scans `ENVZN.headers` into a KernelInventory.
    When:    tests (test_staged_kernel); no caller in the compiler, where the inventory
             comes out of the one parse of the headers.
    Expects: headers_path: the path to `ENVZN.headers`.
    Returns: the inventory of type parameters, group members, supertypes and declaration
             kinds; an EMPTY inventory when the file cannot be read or lexed.
    Mutates: _SUPERS_SINK and _KIND_SINK, through scan_tokens.
    Fails:   an unreadable or unlexable file yields an empty inventory rather than raising, so
             callers degrade to local-only knowledge.
    Errors:  never.
    """
    headers_file = Path(headers_path)
    try:
        text = headers_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return KernelInventory({}, str(headers_file), {})
    try:
        header_tokens = tokenize(text)
    except Exception:  # noqa: BLE001 — never fail a build here
        return KernelInventory({}, str(headers_file), {})
    type_parameters_by_name = scan_tokens(header_tokens)  # fills _SUPERS_SINK as it walks
    return KernelInventory(
        type_parameters_by_name,
        str(headers_file),
        scan_group_members(header_tokens),
        dict(_SUPERS_SINK),
        dict(_KIND_SINK),
    )
