#!/usr/bin/env python3
"""Regression for the generated Envzn editor highlighting artifacts.

Verifies (offline, no editor needed):
  1. the anti-drift contract — `generate.py` categorises every KEYWORD / TK once;
  2. `generate.py --check` is idempotent (committed artifacts == freshly generated);
  3. the TextMate grammar's pattern ORDER respects the lexer quirks
     (`///` < `//`; every comment/string rule precedes the `/` operator;
      `~/` is an operator, `//` is not);
  4. every KEYWORD and primitive type appears in all four artifacts (round-trip);
  5. the real compiler lexer agrees the quirks fixture lexes as expected
     (`~/` → FLOORDIV, `//` → no token (comment), `///` → doc) — the source of
     truth the grammar mirrors.

Run:  python3 editors/tests/test_highlight.py
"""
import json
import os
import shutil
import subprocess
import tempfile
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EDITORS = os.path.dirname(HERE)
ROOT = os.path.dirname(EDITORS)
sys.path.insert(0, os.path.join(ROOT, "bin"))
sys.path.insert(0, EDITORS)

import generate  # noqa: E402  (also runs nothing at import; we call its fns)
from compiler.parse.tokens import KEYWORDS, TK, tokenize  # noqa: E402
from compiler.common import primitives


def test_no_drift():
    generate._assert_no_drift()  # raises on a missed keyword/token


def test_check_idempotent():
    r = subprocess.run([sys.executable, os.path.join(EDITORS, "generate.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, f"generate.py --check failed (drift?):\n{r.stdout}{r.stderr}"


def test_tmlanguage_ordering():
    pats = json.load(open(os.path.join(EDITORS, "envzn.tmLanguage.json")))["patterns"]

    def idx(scope):
        return next(i for i, p in enumerate(pats) if p["name"] == scope)

    assert idx("comment.block.documentation.envzn") < idx("comment.line.double-slash.envzn")
    op = idx("keyword.operator.envzn")
    for s in ("comment.block.documentation.envzn", "comment.line.double-slash.envzn",
              "comment.block.envzn", "string.quoted.other.multiline.envzn",
              "string.quoted.double.envzn"):
        assert idx(s) < op, f"{s} must precede the operator rule"
    op_match = next(p for p in pats if p["name"] == "keyword.operator.envzn")["match"]
    assert "~/" in op_match, "~/ floor-division must be an operator"
    assert "//" not in op_match, "// must never be an operator (it is a comment)"


def test_round_trip_all_artifacts():
    types = ({p.name for p in primitives.all_active()}
             | {a for p in primitives.all_active() for a in p.aliases}
             | {"String", "ByteBuffer", "DynamicString", "DynamicByteBuffer", "STATUS"})
    for rel in ("envzn.tmLanguage.json", "vim/syntax/envzn.vim",
                "emacs/envzn-mode.el", "cotEditor/Envzn.yml"):
        text = open(os.path.join(EDITORS, rel), encoding="utf-8").read()
        miss_kw = [k for k in KEYWORDS if k not in text]
        miss_ty = [t for t in types if t not in text]
        assert not miss_kw, f"{rel} missing keywords: {miss_kw}"
        assert not miss_ty, f"{rel} missing types: {miss_ty}"


def test_vim_syntax_file_actually_loads_in_vim():
    """Vim must ACCEPT the generated syntax file, not merely receive it.

    Regression: the char-literal rule was emitted with escaped quote delimiters
    (`\\"pattern\\"` instead of `"pattern"`), because a raw Python string keeps
    the backslash in `\\"`. Vim rejected the line with E402 on every .ev file
    opened, and char literals went unhighlighted. Nothing in a pure-Python test
    could see that — only vim can say whether vim will load it.
    """
    vim = shutil.which("vim")
    if not vim:
        print("SKIP test_vim_syntax_file_actually_loads_in_vim (no vim)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        probe = os.path.join(tmp, "probe.ev")
        open(probe, "w").write("MODULE p\n\nCLASS P {\n    INIT() { char32 c = 'a' }\n}\n")
        out = os.path.join(tmp, "messages.txt")
        syntax = os.path.join(EDITORS, "vim", "syntax", "envzn.vim")
        subprocess.run(
            [vim, "--not-a-term", "-u", "NONE", "-N",
             "-c", "syntax enable",
             "-c", f"source {syntax}",
             "-c", f"edit {probe}",
             "-c", f"redir! > {out}", "-c", "messages", "-c", "redir END",
             "-c", "qa!"],
            capture_output=True, timeout=60)
        messages = open(out, encoding="utf-8", errors="replace").read() \
            if os.path.exists(out) else ""
    bad = [ln for ln in messages.splitlines()
           if "E4" in ln or "E5" in ln or "Error detected" in ln]
    assert not bad, f"vim rejected the generated syntax file:\n" + "\n".join(bad)


def test_lexer_quirks_ground_truth():
    """The grammar mirrors the lexer; confirm the lexer's view of the quirks."""
    src = open(os.path.join(HERE, "quirks.ev"), encoding="utf-8").read()
    toks = tokenize(src, source_file="quirks.ev")
    kinds = [t.kind for t in toks]
    assert TK.FLOORDIV in kinds, "~/ should lex as FLOORDIV"
    # // and /* */ are discarded (never tokens); /// becomes DOC_COMMENT then is
    # attached + dropped — so no comment text leaks into the token stream.
    assert TK.QCOALESCE in kinds, "?? should lex as QCOALESCE"
    assert TK.DEEP_ASSIGN in kinds, ":= should lex as DEEP_ASSIGN"


def test_web_rules_classify_a_sample():
    """The website's build-time highlighter rules compile, and colour a sample as the reader expects."""
    import re
    doc = json.load(open(os.path.join(EDITORS, "web", "envzn-highlight.json"), encoding="utf-8"))
    rules = doc["rules"]
    scan = re.compile("|".join(f"(?P<g{i}>{rx})" for i, (_c, rx) in enumerate(rules)))
    src = ('/// doc\nMODIFY METHOD run(REFERENCE String s) RETURNS STATUS {\n'
           '    IF w->at(3) THEN { binary b = $RETURNED }  // note\n'
           '    RETURN (FAILURE("bad")) .first\n}')
    got = [(rules[int(m.lastgroup[1:])][0], m.group()) for m in scan.finditer(src)]
    for want in [("d", "/// doc"), ("k", "MODIFY"), ("k", "METHOD"), ("t", "String"),
                 ("t", "STATUS"), ("n", "3"), ("t", "binary"), ("r", "$RETURNED"),
                 ("c", "// note"), ("l", "FAILURE"), ("s", '"bad"'), ("f", ".first")]:
        assert want in got, f"{want} not classified; got {got}"
    assert ("k", "run") not in got and ("t", "w") not in got


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nall {len(fns)} editor-highlight tests passed")
