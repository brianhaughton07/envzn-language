#!/bin/sh
# Envzn editor support installer — DESIGN_QUEUE #30 Phase 7.
#
#   ./editors/install.sh              # install for every editor found
#   ./editors/install.sh --vim        # or name them: --vim --emacs --vscode
#   ./editors/install.sh --dry-run    # say what would happen, touch nothing
#
# POSIX sh, idempotent, and it never edits a config file you own. Where a change
# has to go in YOUR init (emacs), it prints the lines and stops — a tool that
# rewrites someone's init.el has earned every bug report it gets.
#
# What it refuses to guess: third-party plugins. vim needs vim-lsp, VS Code needs
# npm; if they are missing the script says so with the exact command rather than
# cloning things into your home directory on your behalf.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
DRY=0
WANT_VIM=0
WANT_EMACS=0
WANT_VSCODE=0
EXPLICIT=0

# The compiler uses `X | None` at runtime, so it cannot even be IMPORTED below
# 3.10 — and macOS ships 3.9.6 at /usr/bin/python3, which is what a
# GUI-launched editor finds on its PATH. Getting this wrong does not look like a
# version error: the server starts, refuses every buffer, and reports "no module
# manifest found" for perfectly good files.
MIN_PY_MAJOR=3
MIN_PY_MINOR=10

usage() {
  cat <<EOF
Envzn editor support installer

  --vim        vim / Neovim  (syntax + ftdetect + LSP client config)
  --emacs      Emacs         (major mode + eglot wiring; prints init lines)
  --vscode     VS Code       (builds and installs the extension)
  --all        everything applicable (default when no editor is named)
  --dry-run    report only
  -h, --help   this text
EOF
}

for arg in "$@"; do
  case "$arg" in
    --vim)     WANT_VIM=1;    EXPLICIT=1 ;;
    --emacs)   WANT_EMACS=1;  EXPLICIT=1 ;;
    --vscode)  WANT_VSCODE=1; EXPLICIT=1 ;;
    --all)     WANT_VIM=1; WANT_EMACS=1; WANT_VSCODE=1; EXPLICIT=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "install: unknown option '$arg'" >&2; usage >&2; exit 2 ;;
  esac
done

say()  { printf '%s\n' "$*"; }
step() { printf '  %s\n' "$*"; }
run()  { if [ "$DRY" -eq 1 ]; then printf '  would: %s\n' "$*"; else eval "$*"; fi; }

# Same as run(), but for commands that chatter on stderr when they SUCCEED —
# vsce warns about licences and bundling, and the VS Code CLI emits a Node
# deprecation notice. Printing those makes a clean install look broken, and
# hiding stderr outright would hide the real failures too. So: capture, and
# show it only if the command actually failed.
run_quiet() {
  if [ "$DRY" -eq 1 ]; then printf '  would: %s\n' "$*"; return 0; fi
  _log=$(mktemp)
  if eval "$* >\"$_log\" 2>&1"; then
    rm -f "$_log"
  else
    _rc=$?
    printf '  FAILED: %s\n' "$*" >&2
    sed 's/^/    /' "$_log" >&2
    rm -f "$_log"
    return "$_rc"
  fi
}

# ── the interpreter ─────────────────────────────────────────────────────────
find_python() {
  for py in python3.14 python3.13 python3.12 python3.11 python3.10 python3 \
            /opt/homebrew/bin/python3 /usr/local/bin/python3 /opt/anaconda3/bin/python3; do
    command -v "$py" >/dev/null 2>&1 || [ -x "$py" ] || continue
    if "$py" -c "import sys; sys.exit(0 if sys.version_info[:2] >= ($MIN_PY_MAJOR, $MIN_PY_MINOR) else 1)" 2>/dev/null; then
      command -v "$py" 2>/dev/null || printf '%s\n' "$py"
      return 0
    fi
  done
  return 1
}

say "Envzn editor support — $ROOT"
[ "$DRY" -eq 1 ] && say "(dry run — nothing will be written)"

if PYTHON=$(find_python); then
  PYVER=$("$PYTHON" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')
  say "Python: $PYTHON ($PYVER)"
else
  say "Python: NONE >= $MIN_PY_MAJOR.$MIN_PY_MINOR found."
  say "  The language server needs it — the compiler cannot be imported on older"
  say "  versions. Install one (brew install python@3.13) and re-run."
  PYTHON=""
fi

# The server resolves the kernel from lib/; without it every buffer reports
# 'unanalyzable' rather than diagnostics.
if [ ! -f "$ROOT/lib/ENVZN.headers" ]; then
  say "Kernel:  NOT staged — run 'make install' in $ROOT, or the server will"
  say "         report 'analysis unavailable' for every file."
else
  say "Kernel:  staged"
fi

if [ "$EXPLICIT" -eq 0 ]; then
  command -v vim  >/dev/null 2>&1 && WANT_VIM=1
  command -v emacs >/dev/null 2>&1 && WANT_EMACS=1
  [ -d "$HOME/.vscode/extensions" ] && WANT_VSCODE=1
fi

# ── vim ─────────────────────────────────────────────────────────────────────
if [ "$WANT_VIM" -eq 1 ]; then
  say ""
  say "vim:"
  run "mkdir -p '$HOME/.vim/syntax' '$HOME/.vim/ftdetect' '$HOME/.vim/plugin'"
  # Symlinks, not copies: `editors/generate.py` regenerates the syntax file from
  # the compiler's own token tables, and a copy would silently go stale.
  run "ln -sf '$HERE/vim/syntax/envzn.vim'   '$HOME/.vim/syntax/envzn.vim'"
  run "ln -sf '$HERE/vim/ftdetect/envzn.vim' '$HOME/.vim/ftdetect/envzn.vim'"
  step "syntax + ftdetect linked (regeneration tracks automatically)"

  if [ -d "$HOME/.vim/pack" ] && ls "$HOME"/.vim/pack/*/start/vim-lsp >/dev/null 2>&1; then
    if [ "$DRY" -eq 0 ]; then
      cat > "$HOME/.vim/plugin/envzn-lsp.vim" <<VIMEOF
" Envzn language server — written by editors/install.sh. Delete to disable.
let g:envzn_repo = '$ROOT'
$( [ -n "$PYTHON" ] && printf "let g:envzn_python = '%s'\n" "$PYTHON" )
source $HERE/vim/lsp.vim
VIMEOF
    else
      step "would write ~/.vim/plugin/envzn-lsp.vim"
    fi
    step "LSP client wired (K hover, <leader>a code action, ]g/[g diagnostics)"
  else
    step "vim-lsp NOT found — highlighting only. To add the language server:"
    step "    git clone --depth 1 https://github.com/prabirshrestha/vim-lsp \\"
    step "        ~/.vim/pack/envzn/start/vim-lsp"
    step "    git clone --depth 1 https://github.com/prabirshrestha/async.vim \\"
    step "        ~/.vim/pack/envzn/start/async.vim"
    step "  then re-run this script."
  fi

  if [ ! -f "$HOME/.vimrc" ]; then
    step "NOTE: you have no ~/.vimrc. Without one vim starts vi-compatible and"
    step "      loads NO packages, filetypes or syntax. Minimum:"
    step "          set nocompatible"
    step "          filetype plugin indent on"
    step "          syntax on"
  fi
fi

# ── emacs ───────────────────────────────────────────────────────────────────
if [ "$WANT_EMACS" -eq 1 ]; then
  say ""
  say "emacs:"
  step "add to your init file (this script does not edit it):"
  step ""
  step "    (add-to-list 'load-path \"$HERE/emacs\")"
  step "    (require 'envzn-mode)"
  step "    (require 'envzn-lsp)"
  [ -n "$PYTHON" ] && step "    (setq envzn-lsp-python \"$PYTHON\")"
  step "    (setq envzn-lsp-repo \"$ROOT\")"
  step ""
  step "eglot ships with Emacs 29+; envzn-lsp starts it in .ev buffers."
fi

# ── VS Code (and its forks) ─────────────────────────────────────────────────
if [ "$WANT_VSCODE" -eq 1 ]; then
  say ""
  say "VS Code:"
  CODE=""
  for c in code cursor "/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code"; do
    if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then CODE="$c"; break; fi
  done

  if ! command -v npm >/dev/null 2>&1; then
    step "npm NOT found — the extension needs it (vscode-languageclient is the"
    step "  only supported way to speak LSP from a VS Code extension)."
  elif [ -z "$CODE" ]; then
    step "VS Code CLI not found. Build the package by hand with:"
    step "    $HERE/vscode/package.sh"
    step "  then install it from the Extensions view (… > Install from VSIX)."
  else
    step "using $CODE"
    run_quiet "'$HERE/vscode/package.sh'"
    # A stale entry for the same extension id blocks the install with
    # 'Please restart VS Code before reinstalling'. Uninstall first; it is a
    # no-op when nothing is there.
    run "'$CODE' --uninstall-extension envzn.envzn-lang >/dev/null 2>&1 || true"
    run_quiet "'$CODE' --install-extension '$HERE/vscode/envzn-lang.vsix'"
    step "installed — QUIT VS Code fully (Cmd+Q) and reopen; a window reload is"
    step "  not enough when an extension was replaced."
    step "NOTE: do NOT symlink this extension into ~/.vscode/extensions. That"
    step "  works for a grammar-only extension and fails once there is a main"
    step "  and a dependency, leaving a registry entry that blocks reinstalls."
  fi
fi

say ""
say "Done. Check it: open a .ev file inside a module and introduce an error —"
say "  int32 x = \"hi\"   should underline as E2002 on save."
say "Details: $HERE/lsp/README.md"
