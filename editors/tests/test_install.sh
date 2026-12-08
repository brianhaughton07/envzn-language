#!/bin/sh
# Tests for editors/install.sh — DESIGN_QUEUE #30 Phase 7.
#
#   ./editors/tests/test_install.sh
#
# Every test runs against a THROWAWAY $HOME, so the developer's real ~/.vim and
# ~/.vimrc are never touched. The VS Code path is not exercised here — it
# mutates the machine's editor installation, which a test has no business doing;
# it is covered by running `install.sh --vscode` by hand.
#
# This file exists because of a pattern this repo keeps repeating: the vim syntax
# file threw E402 on every .ev for two months, and the language server reported
# "no module manifest" for correct files under Python 3.9 — both shipped because
# nothing tested the artifact the way a user meets it.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
EDITORS=$(cd "$HERE/.." && pwd)
INSTALL="$EDITORS/install.sh"
PASS=0
FAIL=0

ok()   { PASS=$((PASS + 1)); printf 'PASS %s\n' "$1"; }
bad()  { FAIL=$((FAIL + 1)); printf 'FAIL %s\n     %s\n' "$1" "${2:-}"; }
fresh_home() { mktemp -d; }

# ── argument handling ───────────────────────────────────────────────────────
out=$("$INSTALL" --help 2>&1); rc=$?
if [ $rc -eq 0 ] && printf '%s' "$out" | grep -q -- "--dry-run"; then
  ok "--help exits 0 and documents the flags"
else
  bad "--help exits 0 and documents the flags" "rc=$rc"
fi

"$INSTALL" --bogus >/dev/null 2>&1
[ $? -eq 2 ] && ok "an unknown option exits 2" || bad "an unknown option exits 2"

# ── --dry-run writes nothing ────────────────────────────────────────────────
H=$(fresh_home)
HOME="$H" "$INSTALL" --dry-run --vim >/dev/null 2>&1
if [ -z "$(find "$H" -mindepth 1 2>/dev/null)" ]; then
  ok "--dry-run creates no files"
else
  bad "--dry-run creates no files" "$(find "$H" -mindepth 1 | head -3)"
fi
rm -rf "$H"

# ── vim: the artifacts, and that they are LINKS not copies ──────────────────
H=$(fresh_home)
HOME="$H" "$INSTALL" --vim >/dev/null 2>&1
if [ -L "$H/.vim/syntax/envzn.vim" ] && [ -L "$H/.vim/ftdetect/envzn.vim" ]; then
  ok "vim: syntax and ftdetect are installed"
else
  bad "vim: syntax and ftdetect are installed"
fi
# Symlinks specifically: generate.py rewrites the syntax file from the
# compiler's token tables, and a copy would silently go stale.
if [ -e "$H/.vim/syntax/envzn.vim" ] && \
   [ "$(readlink "$H/.vim/syntax/envzn.vim")" = "$EDITORS/vim/syntax/envzn.vim" ]; then
  ok "vim: syntax is a link into the repo, so regeneration tracks"
else
  bad "vim: syntax is a link into the repo, so regeneration tracks"
fi

# ── without vim-lsp it must INSTRUCT, never clone ───────────────────────────
out=$(HOME="$H" "$INSTALL" --vim 2>&1)
if printf '%s' "$out" | grep -q "vim-lsp NOT found" && \
   printf '%s' "$out" | grep -q "git clone"; then
  ok "vim: absent vim-lsp is reported with the exact command"
else
  bad "vim: absent vim-lsp is reported with the exact command"
fi
if [ ! -d "$H/.vim/pack" ]; then
  ok "vim: it does NOT clone plugins into your home directory"
else
  bad "vim: it does NOT clone plugins into your home directory"
fi

# ── the missing-vimrc warning (vim loads nothing without one) ───────────────
if printf '%s' "$out" | grep -q "no ~/.vimrc"; then
  ok "vim: a missing ~/.vimrc is called out"
else
  bad "vim: a missing ~/.vimrc is called out"
fi

# ── idempotency ─────────────────────────────────────────────────────────────
before=$(find "$H" | sort | md5 2>/dev/null || find "$H" | sort | md5sum)
HOME="$H" "$INSTALL" --vim >/dev/null 2>&1
after=$(find "$H" | sort | md5 2>/dev/null || find "$H" | sort | md5sum)
[ "$before" = "$after" ] && ok "running twice changes nothing" \
                         || bad "running twice changes nothing"
rm -rf "$H"

# ── with vim-lsp present, the client config is written and points at us ─────
H=$(fresh_home)
mkdir -p "$H/.vim/pack/envzn/start/vim-lsp"
HOME="$H" "$INSTALL" --vim >/dev/null 2>&1
cfg="$H/.vim/plugin/envzn-lsp.vim"
if [ -f "$cfg" ] && grep -q "envzn_repo" "$cfg" && grep -q "vim/lsp.vim" "$cfg"; then
  ok "vim: with vim-lsp present the LSP client config is written"
else
  bad "vim: with vim-lsp present the LSP client config is written"
fi
# The interpreter matters more than anything else here: the compiler cannot be
# imported below 3.10, and macOS's /usr/bin/python3 is 3.9.6.
if grep -q "envzn_python" "$cfg"; then
  py=$(sed -n "s/.*envzn_python = '\(.*\)'.*/\1/p" "$cfg")
  if "$py" -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,10) else 1)" 2>/dev/null; then
    ok "vim: the pinned interpreter is 3.10+"
  else
    bad "vim: the pinned interpreter is 3.10+" "$py"
  fi
else
  ok "vim: no interpreter pinned (none suitable was found — acceptable)"
fi
rm -rf "$H"

# ── emacs prints init lines and edits nothing ───────────────────────────────
H=$(fresh_home)
out=$(HOME="$H" "$INSTALL" --emacs 2>&1)
if printf '%s' "$out" | grep -q "require 'envzn-lsp"; then
  ok "emacs: the init lines are printed"
else
  bad "emacs: the init lines are printed"
fi
if [ -z "$(find "$H" -mindepth 1 2>/dev/null)" ]; then
  ok "emacs: it never writes into your config"
else
  bad "emacs: it never writes into your config"
fi
rm -rf "$H"

# ── the two preconditions are reported ──────────────────────────────────────
out=$(HOME="$(fresh_home)" "$INSTALL" --dry-run --vim 2>&1)
printf '%s' "$out" | grep -q "^Python:" && ok "the interpreter is reported" \
                                        || bad "the interpreter is reported"
printf '%s' "$out" | grep -q "^Kernel:" && ok "the kernel state is reported" \
                                        || bad "the kernel state is reported"

printf '\n%d passed, %d failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ] || exit 1
