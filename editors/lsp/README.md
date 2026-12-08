# envzn-lsp — the Envzn language server

Diagnostics, hover, quick fixes and navigation from the real compiler, in your
editor. **Pure stdlib Python** — no `pip install`, no `pygls`, nothing to build.

Design: `../../docs/specifications-implemented/editor-integration-design.md`
(DESIGN_QUEUE #30, Phases 2–4).

## What it does today

| | |
|---|---|
| **Diagnostics** | every error and warning `evc` reports, with the constitution ref attached |
| **Hover** | the catalog entry behind a diagnostic — what's wrong, the mistake, the fix, the constitution §. Instant: no compiler call |
| **Quick fixes** | the compiler's own machine-applicable edits, forwarded unchanged (6 codes carry one today, growing with DESIGN_QUEUE #60) |
| **Outline** | the file's classes and their members, with each member's declared type |
| **Go to definition / type definition** | jump to a declaration, or to the type of a field. Name-based — see the limitations below |
| **When** | on open and on **save** — `:w` / `C-x C-s` / ⌘S is what refreshes |
| **Scope** | the whole **module**: one save reports on every file in it, not just the buffer |
| **Completion** | keywords and types (derived from the compiler's own tables), the types your module can see, and members after `.` or `->`. Automatic in VS Code and emacs; **`<C-x><C-o>` in vim**, which has no as-you-type popup without `asyncomplete.vim` |
| **Not yet** | formatting (V3) · signatures on completion items |

> **Navigation needs a compiler built on or after 2026-08-09** — it rides the
> `--symbols-out` flag added for it. An older `evc` ignores the flag, so
> navigation quietly returns nothing while diagnostics and hover keep working.

## Requirements

**Python 3.10 or newer.** The compiler uses `X | None` at runtime, so it cannot
even be imported on older ones — and macOS ships **3.9.6** at
`/usr/bin/python3`, which is exactly what a GUI-launched editor finds on its
PATH. The VS Code extension probes for a usable interpreter; for vim and emacs,
set `g:envzn_python` / `envzn-lsp-python` if your editor's PATH differs from
your shell's. Run the wrong one and the server says so by name rather than
pretending your file is the problem.

A built Envzn toolchain — the server shells out to `bin/evc`, and the kernel
interface must be staged:

```sh
cd ~/Developer/Envzn && make install     # writes lib/ENVZN.headers
```

Without it the server does not guess. It publishes one warning saying exactly
what is missing, because the alternative (analysing the file alone, outside its
module) invents errors in correct code.

## Install

**vim** — with [`vim-lsp`](https://github.com/prabirshrestha/vim-lsp) installed:

```vim
source ~/Developer/Envzn/editors/vim/lsp.vim
```

**emacs** — with `eglot` (built in since Emacs 29):

```elisp
(add-to-list 'load-path "~/Developer/Envzn/editors/emacs")
(require 'envzn-mode)
(require 'envzn-lsp)
```

**VS Code** — build and install a `.vsix`. **Do not symlink into
`~/.vscode/extensions`**: that works for a grammar-only extension but not for
one with a `main` and a dependency, and it leaves a registry entry that blocks
later installs.

```sh
cd ~/Developer/Envzn/editors/vscode
npm install
npx @vscode/vsce package --allow-missing-repository -o /tmp/envzn-lang.vsix
"/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code" \
  --install-extension /tmp/envzn-lang.vsix
```

Quit VS Code fully (⌘Q) and reopen. The extension finds the checkout via
`envzn.repo`, its own location, your open folder's ancestors, or
`~/Developer/Envzn` — set `envzn.repo` if yours is elsewhere.

**CotEditor** has no LSP client — highlighting only (`../cotEditor/Envzn.yml`).

## Check it works

Put a deliberate mistake in a module file and save:

```envzn
int32 x = "hi"
```

You should get `E2002 — RHS type incompatible with declared type`, underlined,
with `See: ENVZN_CONSTITUTION.md §…` attached. A dropped `)` should give you
`E1032`.

Hover it to see the catalog entry — `K` in vim, mouse or `M-x eldoc-doc-buffer`
in emacs, mouse in VS Code. For a fix, try `String? name = EMPTY`: hover shows
**Quick fix available**, and the code-action menu (`<leader>a` in vim,
`M-x eglot-code-actions`, ⌘. in VS Code) offers *remove the '?' suffix*.

> `vim/lsp.vim` adds those buffer-local maps itself — `K`, `<leader>a`, and
> `]g`/`[g` for next/previous diagnostic — because **vim-lsp binds nothing by
> default**. It never overwrites a mapping you already have; set
> `g:envzn_lsp_no_mappings = 1` to opt out entirely.

## Cost

Measured, per save, on this machine: ~0.5 s for a small module, ~1.5 s for a
2,900-line one, **~6.3 s for the kernel** (133 files). Analysis is
whole-module; there is no incremental path yet.

## Layout

| file | role |
|---|---|
| `server.py` | lifecycle, document tracking, publishing |
| `protocol.py` | Content-Length framing + JSON-RPC. Knows nothing about Envzn |
| `analysis.py` | preconditions, running `evc`, dedupe, widening, capping, hover/action/symbol mapping |

Tests (91, all runnable standalone or under pytest):

| suite | covers |
|---|---|
| `../tests/test_lsp_protocol.py` | framing, lifecycle, end-to-end publish |
| `../tests/test_lsp_analysis.py` | the compiler→editor **contract**, preconditions, dedupe, widening |
| `../tests/test_lsp_hover_actions.py` | hover rendering, quick fixes, and applying one then recompiling |
| `../tests/test_lsp_symbols.py` | outline, go-to-def, and the symbol-document contract |

The contract suites are the load-bearing ones: if `analyze/diagnostic_json.py`
or `analyze/symbol_json.py` changes shape, they fail loudly rather than the
editor quietly going blank.

## Honest limitations

- **Memory-safety diagnostics do not appear.** The whole-program `verify/` walk
  runs inside emit, and this server stops at analyze. E3040 and friends are
  build-time only, by construction (design §7).
- **Most diagnostics point at a line, not a token.** #15 shipped ranges but only
  84 of 637 fire sites pass one, so `analysis.widen` fills the gap from the
  lexer's token boundaries. That widening is display-only, and retires itself
  code by code as real ranges land.
- **Navigation is name-based.** The compiler exports declarations, not a
  reference index, so go-to-def resolves the identifier under your cursor by
  name. A local variable that shadows a class name resolves to the class. Rather
  than guess, the server returns *every* match and lets your editor show a
  picker — you can see the scope, it can't.
- **Completion declines rather than guesses.** After `.` or `->` it offers members
  only when it can resolve the receiver — the enclosing class, a named type, or a
  field whose declared type is known. A local variable's type is not in the symbol
  tables, so `someLocal->` offers nothing at all. Overloads collapse to one entry,
  because the export carries no parameter lists.
- **Cross-module jumps land in `lib/<Module>.headers`**, the staged public
  interface, not the authored `.ev`. The position is exact; the file is the
  generated surface. A dep declaration carries no path to its original source.
