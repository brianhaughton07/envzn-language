"""Completion — DESIGN_QUEUE #30 Phase 5.

Two sources, both already owned by something else:

  * KEYWORDS AND TYPES come from `editors/generate.py`, which derives them from
    `compiler/parse/tokens.py` and `compiler/common/primitives.py` and asserts at
    import that every one is accounted for. Importing it means completion
    inherits the anti-drift ratchet that already guards the grammars — a second
    hand-kept list of keywords would rot the first week a keyword is added.
  * DECLARATIONS AND MEMBERS come from the `--symbols-out` document Phase 4
    already fetches on every analysis.

WHAT IS NOT HERE, and why. Completing `someLocal->` needs the type of a local
variable, and locals are not in `SymbolTables` — the export carries declarations.
So member completion resolves the receivers it genuinely can (an enclosing class
via `.`, a named type or namespace, a field whose declared type is known) and
offers the plain identifier set otherwise. Offering a wrong member list is worse
than offering none: the developer trusts it and then hunts for a method that
does not exist.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# LSP CompletionItemKind
KIND_METHOD = 2
KIND_FIELD = 5
KIND_CLASS = 7
KIND_INTERFACE = 8
KIND_ENUM = 13
KIND_KEYWORD = 14
KIND_ENUM_MEMBER = 20
KIND_STRUCT = 22

_DECL_KIND = {
    "class": KIND_CLASS, "interface": KIND_INTERFACE, "struct": KIND_STRUCT,
    "enum": KIND_ENUM, "group": KIND_ENUM, "union": KIND_STRUCT,
}
_MEMBER_KIND = {
    "method": KIND_METHOD, "field": KIND_FIELD, "enum-case": KIND_ENUM_MEMBER,
    "member": KIND_FIELD,
}

# What each keyword bucket means to a developer reading the popup.
_CATEGORY_DETAIL = {
    "control": "control flow",
    "declaration": "declaration",
    "modifier": "modifier",
    "operator_word": "operator",
    "constant_status": "constant",
    "typeish": "type",
}

# A receiver: `.field->`, `Name.`, `Name->`, `.` on its own (self).
_RECEIVER = re.compile(r"(?:(\.)?([A-Za-z_][A-Za-z0-9_]*)\s*(->|\.)|(\.))\s*$")


def _generate_module():
    """`editors/generate.py`, imported for its derivation — never re-derived."""
    here = Path(__file__).resolve().parent.parent          # editors/
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import generate                                        # noqa: PLC0415
    return generate


def keyword_items() -> list[dict]:
    """Every language keyword and primitive/kernel type, as CompletionItems."""
    gen = _generate_module()
    by_cat, type_names, _ops, _sigils = gen._derive()
    items: list[dict] = []
    for category, words in by_cat.items():
        detail = _CATEGORY_DETAIL.get(category, category)
        for word in words:
            items.append({"label": word, "kind": KIND_KEYWORD, "detail": detail})
    for name in type_names:
        items.append({"label": name, "kind": KIND_CLASS, "detail": "type"})
    return items


def declaration_items(doc: dict | None) -> list[dict]:
    """Types visible to this module — local and dep alike."""
    if not doc:
        return []
    return [{
        "label": d.get("name", ""),
        "kind": _DECL_KIND.get(d.get("kind", ""), KIND_CLASS),
        "detail": f"{d.get('kind', '')} · {d.get('module', '')}".strip(" ·"),
    } for d in doc.get("declarations", []) if d.get("name")]


# Compiler-synthesised names. An operator is declared `METHOD operator [](…)`
# and mangled to `__op_index__`; offering that as something to type would be
# offering a name the developer cannot write. (Same mangling that makes W10027
# misfire — envzn-internals #193.)
_MANGLED = re.compile(r"^__.*__$")


def _member_items(decl: dict) -> list[dict]:
    """Members of one declaration, one entry per NAME.

    Overloads collapse: the export carries a member's declared type but not its
    parameter list, so two `equals` entries would render as the same line twice
    — indistinguishable noise rather than a useful choice. Showing signatures
    means exporting them, which is a compiler change and its own decision.
    """
    out = []
    seen: set[str] = set()
    for m in decl.get("members", []):
        if not m.get("name") or _MANGLED.match(m["name"]) or m["name"] in seen:
            continue
        seen.add(m["name"])
        out.append({
            "label": m["name"],
            "kind": _MEMBER_KIND.get(m.get("kind", ""), KIND_FIELD),
            "detail": m.get("type") or m.get("kind", ""),
            # Members sort above the ambient keyword set when a receiver is
            # known: they are the only correct answers in that position.
            "sortText": f"0{m['name']}",
        })
    return out


def _find_decl(doc: dict, name: str) -> dict | None:
    for d in doc.get("declarations", []):
        if d.get("name") == name:
            return d
    return None


def enclosing_declaration(doc: dict | None, path: Path, line: int) -> dict | None:
    """The declaration whose body the cursor is in — the last one starting at or
    above it in this file. Envzn is one-declaration-per-file by §17, so this is
    exact rather than heuristic in every kernel and module file."""
    if not doc:
        return None
    target = str(path.resolve())
    best = None
    for d in doc.get("declarations", []):
        if str(Path(d.get("file", "")).resolve()) != target:
            continue
        start = (d.get("position") or {}).get("line", 0)
        if start <= line and (best is None or start >= (best.get("position") or {}).get("line", 0)):
            best = d
    return best


def resolve_receiver(doc: dict | None, path: Path, line_text: str,
                     character: int, line: int) -> tuple[dict | None, bool]:
    """`(declaration whose members to offer, is_member_context)`.

    Handles the receivers the symbol document can honestly answer:
      `.`            → the enclosing class (Envzn's self-field access)
      `.field->`     → the declared type of that field
      `TypeName.`    → that type (a NAMESPACE host, an enum, a class)
      `TypeName->`   → that type
    Anything else — a local, a call result, a chain — is not resolvable here and
    returns `(None, True)`: a member context we decline to guess at.
    """
    m = _RECEIVER.search(line_text[:character])
    if not m:
        return None, False
    self_dot, name, _arrow, bare_dot = m.groups()

    if bare_dot:                                   # `.` alone → self members
        return enclosing_declaration(doc, path, line), True
    if not doc or not name:
        return None, True

    if self_dot:                                   # `.field->` → field's type
        owner = enclosing_declaration(doc, path, line)
        for member in (owner or {}).get("members", []):
            if member.get("name") == name and member.get("type"):
                return _find_decl(doc, member["type"]), True
        return None, True

    return _find_decl(doc, name), True             # `Name.` / `Name->`


def complete(doc: dict | None, path: Path, line_text: str, character: int,
             line: int) -> list[dict]:
    """The completion list for one cursor position."""
    decl, is_member = resolve_receiver(doc, path, line_text, character, line)
    if is_member:
        # A member context with an unresolvable receiver offers NOTHING rather
        # than the ambient keyword list: `x->` followed by `CLASS` is noise, and
        # a confidently wrong list is worse than an empty one.
        return _member_items(decl) if decl else []
    # A kernel type reaches the list twice — once as a curated KERNEL_TYPES
    # entry in generate.py, once as a declaration from the symbol document.
    # The declaration entry is richer (it names the kind and the module), so it
    # wins; a duplicated label in a completion popup just looks broken.
    seen: dict[str, dict] = {}
    for item in keyword_items() + declaration_items(doc):
        seen[item["label"]] = item
    return sorted(seen.values(), key=lambda i: i["label"])
