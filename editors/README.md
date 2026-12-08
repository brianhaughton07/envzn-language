# Envzn editor integration

Syntax highlighting for `.ev` files, generated from the compiler's single source
of truth so it can never drift from the language. Design: `../docs/specifications-implemented/editor-integration-design.md`
(DESIGN_QUEUE #30).

## What's here (Phase 0 — highlighting)

| File | Editor(s) |
|---|---|
| `envzn.tmLanguage.json` | VS Code, Sublime Text, TextMate |
| `vim/syntax/envzn.vim` + `vim/ftdetect/envzn.vim` | Vim / Neovim |
| `emacs/envzn-mode.el` | Emacs |
| `cotEditor/Envzn.yml` | CotEditor |

All four are **generated** by `generate.py` from `bin/compiler/parse/tokens.py`
(`KEYWORDS` + the `TK` token set) and `bin/compiler/common/primitives.py` (type names).
**Do not hand-edit the generated files** — edit `generate.py` (or the compiler)
and regenerate.

## Regenerate / check

```bash
python3 editors/generate.py            # rewrite all artifacts
python3 editors/generate.py --check    # CI/pre-commit gate: fail if a compiler
                                       # keyword/operator/type changed without
                                       # regenerating (anti-drift ratchet)
python3 editors/tests/test_highlight.py   # ordering + round-trip + lexer-quirk tests
```

`generate.py` carries one curated surface — the keyword→category map and the
symbolic-operator spellings — and asserts at run time that every compiler
`KEYWORD` and `TK` member is accounted for exactly once, so a new keyword fails
loudly until it's categorised.

## Install

```sh
./editors/install.sh            # every editor found on this machine
./editors/install.sh --vim      # or name them: --vim --emacs --vscode
./editors/install.sh --dry-run  # report only
```

It is idempotent, and it **never edits a config file you own** — where a change
has to go in your init (emacs), it prints the lines. It also checks the two
things that silently break everything: a **Python 3.10+** interpreter (the
compiler cannot be imported on older ones, and macOS ships 3.9.6 at
`/usr/bin/python3`) and a **staged kernel** (`make install`, or the server
reports "analysis unavailable" for every file).

What it will not do for you: clone third-party plugins. vim needs `vim-lsp`,
VS Code needs `npm`; if either is missing the script prints the exact command.

Manual paths, if you prefer them:

- **VS Code / Cursor** — `editors/vscode/package.sh` builds a `.vsix`; install it
  with `code --install-extension`, then quit VS Code fully. **Do not symlink into
  `~/.vscode/extensions`** — fine for a grammar, broken once an extension has a
  `main` and a dependency, and it leaves a registry entry that blocks reinstalls.
- **Vim/Neovim**: copy `vim/syntax/envzn.vim` → `~/.vim/syntax/` and
  `vim/ftdetect/envzn.vim` → `~/.vim/ftdetect/`; `source vim/lsp.vim` for the server.
- **Emacs**: add `editors/emacs/` to `load-path`, then `(require 'envzn-mode)` and
  `(require 'envzn-lsp)`.
- **CotEditor**: Settings → Syntax → import `cotEditor/Envzn.yml` (highlighting only —
  CotEditor has no LSP client).

## Language server (Phases 2–5 — shipped)

`lsp/` is a **stdlib-only** language server (no `pygls`) that runs the real
compiler and provides **diagnostics, hover, quick fixes, outline, go-to-def and
completion** for vim (`vim-lsp`), emacs (`eglot`) and VS Code.
**Install instructions: [`lsp/README.md`](lsp/README.md).**

## Not yet (later phases)

- **Phase 6** — Tree-sitter grammar (structural folding/selection, Neovim, Zed,
  Helix, GitHub).
- **Phase 7** — distribution via the toolchain installer.
- Not in V1 at all: formatting (the formatter moved to V3).
