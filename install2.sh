#!/bin/sh
# install2.sh — build and install Envzn, after install.sh has prepared the machine.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# THE WHOLE INSTALL IS THREE STEPS:
#
#     curl -fsSL https://envzn-lang.org/download -o envzn-language.tar.gz
#     tar xzf envzn-language.tar.gz && cd envzn-language-*
#     ./install.sh          # 1. prepare the machine: probe, and acquire with consent
#     ./install2.sh         # 2. build, verify, install
#
# This is step 2, and it runs three commands in this order and no other:
#
#     make bootstrap                    the toolchain: kernel, Networking, epm
#     epm build envzn                   the packages
#     bin/run_diagnostics.sh --level 1  prove the LANGUAGE works here
#
# WHY THE SPLIT. install.sh asks "does this computer have what Envzn needs, and
# may I fetch what is missing" — network, package manager, consent, sometimes
# sudo. install2.sh asks "does the source in this folder compile." They fail for
# different reasons and are re-run under different circumstances: prerequisites
# are acquired once, the build is run many times.
#
# WHY `make`, NEVER `evc`. `make` owns the bootstrap closure — kernel,
# Networking, epm — which epm structurally cannot build because it links them.
# `epm` owns everything else. A direct `evc` call is for inspection only: evc
# emits C++ and stops. An earlier version of this installer hand-rolled
# `python3 bin/evc kernel` and then reached for a .dylib that nothing was ever
# going to produce — it reported success having installed zero files.
#
# AUTHORED in envzn-internals as public-assets/install2.sh and PROMOTED to the
# root of envzn-language by public-sync.sh. Edit it there, never in the public
# repo (public repos are derived views).
#
# Flags:
#   --prefix DIR   install root                 (default: $HOME/.envzn)
#   --root DIR     set ENVZN_ROOT to DIR without asking (an absolute path to an Envzn tree)
#   --yes          accept the proposed ENVZN_ROOT without asking
#   --dry-run      print what would happen, change nothing
#   --version      print the installer's version and exit
#   --help

set -eu

PREFIX="${ENVZN_PREFIX:-$HOME/.envzn}"
DRY_RUN=0
ASSUME_YES=0
ROOT_ARG=""

say()  { printf '%s\n' "$*"; }
step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'install2.sh: %s\n' "$*" >&2; exit 1; }

# THE INSTALLER'S VERSION is YYYYMMDD.NNNN, read from git: the date of the last commit
# that changed this file, and how many commits have changed it (so it rises by one
# with every change, and nobody has to remember to bump anything). Piped from curl
# there is no file or checkout to ask, and it says so.
print_version() {
  _vv=""
  if [ -f "$0" ]; then
    _vd="$(CDPATH='' cd -- "$(dirname -- "$0")" 2>/dev/null && pwd)"
    _vf="$(basename -- "$0")"
    _vdate="$(git -C "$_vd" log -1 --format=%cd --date=format:%Y%m%d -- "$_vf" 2>/dev/null || true)"
    _vn="$(git -C "$_vd" rev-list --count HEAD -- "$_vf" 2>/dev/null || true)"
    [ -n "$_vdate" ] && [ -n "$_vn" ] && _vv="$(printf '%s.%04d' "$_vdate" "$_vn")"
  fi
  printf '%s %s\n' "install2.sh" "${_vv:-(version unknown: not run from a git checkout)}"
}
have() { command -v "$1" >/dev/null 2>&1; }
run()  {
  if [ "$DRY_RUN" -eq 1 ]; then say "  [dry-run] $*"; else "$@"; fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="${2:?--prefix needs a directory}"; shift 2 ;;
    --prefix=*) PREFIX="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --yes|-y) ASSUME_YES=1; shift ;;
    --root) ROOT_ARG="${2:?--root needs a directory}"; shift 2 ;;
    --root=*) ROOT_ARG="${1#*=}"; shift ;;
    --version|-V) print_version; exit 0 ;;
    -h|--help)
  awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"
      exit 0 ;;
    *) die "unknown argument $1" ;;
  esac
done

# First line of every run, so any pasted output says which installer produced it.
print_version

OS="$(uname -s)"
# THE TREE THIS SCRIPT BUILDS is the nearest folder, at or above the script, that
# IS an Envzn tree (envzn-workspace.json and kernel/). Not simply the script's own
# folder: in the public repo that is the root, but in envzn-internals the scripts
# live in public-assets/, one level down, and taking their folder built the wrong
# tree (2026-10-08). A symlink to the script at the root resolves to the root.
envzn_tree_root() {
  _r="$(CDPATH='' cd -- "$(dirname -- "$0")" 2>/dev/null && pwd)" || return 1
  while [ -n "$_r" ]; do
    if [ -f "$_r/envzn-workspace.json" ] && [ -d "$_r/kernel" ]; then printf '%s' "$_r"; return 0; fi
    [ "$_r" = "/" ] && return 1
    _r="$(dirname -- "$_r")"
  done
  return 1
}
EVROOT="$(envzn_tree_root)" || die "this script is not inside an Envzn tree (no folder at or above it has envzn-workspace.json and kernel/)"
LIBDIR="$EVROOT/lib"

# What install.sh learned about THIS machine. Sourced rather than re-derived:
# duplicating the discovery ladders would make a second copy to drift.
if [ -f "$EVROOT/build/install-env.sh" ]; then
  # shellcheck disable=SC1091
  . "$EVROOT/build/install-env.sh"
  say "read build/install-env.sh"
else
  say "NOTE: build/install-env.sh is absent — run ./install.sh first if this build fails."
fi
OPENSSL_PREFIX="${OPENSSL_PREFIX:-}"
export OPENSSL_PREFIX

# ── ENVZN_ROOT — where an Envzn project outside this tree finds the toolchain ──
# epm and the compiler look for a dependency's module folder, and for the staged
# lib/, relative to the module being built. A project of the developer's own,
# anywhere else on disk, has neither beside it, so both fall back to $ENVZN_ROOT
# (epm/src/Resolver.ev, compiler/driver/dependencies.py). Nothing set it, so the
# first build outside this tree failed to find Json or the kernel (Brian,
# 2026-10-08). It is THIS checkout, not the install prefix: the prefix holds copies
# of the binaries and libraries, while the module folders live here.
#
# Asked, not assumed: Enter accepts the proposal, a typed path replaces it. `--root`
# sets it outright; `--yes`, or no terminal, accepts the proposal.
step "Setting ENVZN_ROOT"

envzn_tree() {   # envzn_tree <dir> — 0 when <dir> is an absolute path to an Envzn tree
  case "$1" in /*) ;; *) return 1 ;; esac
  [ -f "$1/envzn-workspace.json" ] && [ -d "$1/kernel" ]
}
# The shell profile new terminals read — the same choice install.sh makes.
profile_file() {
  case "$(basename "${SHELL:-sh}")" in
    zsh)  printf '%s' "$HOME/.zprofile" ;;
    bash) if [ "$OS" = "Darwin" ]; then printf '%s' "$HOME/.bash_profile"; else printf '%s' "$HOME/.bashrc"; fi ;;
    *)    printf '%s' "$HOME/.profile" ;;
  esac
}

_proposed="$EVROOT"
_current="${ENVZN_ROOT:-}"
if [ -n "$ROOT_ARG" ]; then
  _proposed="$ROOT_ARG"
elif [ -n "$_current" ] && [ "$_current" != "$EVROOT" ]; then
  say "  ENVZN_ROOT is currently $_current"
  say "  this build is in       $EVROOT"
fi
_chosen=""
# A terminal to ask on: stdin, or /dev/tty when stdin is a pipe (`curl | sh`). The
# device must actually OPEN — with no controlling terminal /dev/tty exists and reads
# as readable, and the prompt then printed an error before falling back.
tty_usable() { [ -t 0 ] || { : < /dev/tty; } 2>/dev/null; }
if [ -n "$ROOT_ARG" ] || [ "$ASSUME_YES" -eq 1 ] || [ "$DRY_RUN" -eq 1 ] || ! tty_usable; then
  _chosen="$_proposed"
else
  _tries=0
  while [ -z "$_chosen" ]; do
    printf '  ENVZN_ROOT = %s
  Enter to accept, or type another absolute path: ' "$_proposed"
    read -r _reply < /dev/tty || _reply=""
    _candidate="${_reply:-$_proposed}"
    if envzn_tree "$_candidate"; then
      _chosen="$_candidate"
    else
      say "  '$_candidate' is not an absolute path to an Envzn tree (it needs envzn-workspace.json and kernel/)"
      _tries=$((_tries + 1))
      [ "$_tries" -ge 3 ] && die "no valid ENVZN_ROOT after three tries; re-run with --root <dir>"
    fi
  done
fi
envzn_tree "$_chosen" || die "ENVZN_ROOT '$_chosen' is not an absolute path to an Envzn tree (it needs envzn-workspace.json and kernel/)"
ENVZN_ROOT="$_chosen"
export ENVZN_ROOT
say "  ENVZN_ROOT=$ENVZN_ROOT"

# Recorded for new terminals. Each line this script writes carries a tag, and
# set_profile_line replaces ITS OWN variable's tagged line only, so a re-run updates
# the value instead of appending a second export that silently wins, and recording
# PATH never deletes the ENVZN_ROOT line (or the reverse).
_pf="$(profile_file)"
PROFILE_CHANGED=""   # set when this run writes the profile; see the closing message
_tag="# set by Envzn install2.sh"
set_profile_line() {   # set_profile_line <VARIABLE> <the whole export line, tag included>
  if [ "$DRY_RUN" -eq 1 ]; then say "  [dry-run] would record in $_pf:  $2"; return 0; fi
  if [ -f "$_pf" ] && grep -qxF -- "$2" "$_pf"; then say "  $1 already recorded in $_pf"; return 0; fi
  if [ -f "$_pf" ]; then
    # `grep -v` exits 1 when nothing is left, which is a valid outcome here.
    { grep -v -- "^export $1=.*$_tag" "$_pf" || true; } > "$_pf.envzn-tmp"
    mv -f "$_pf.envzn-tmp" "$_pf" || die "could not update $_pf"
  fi
  printf '%s\n' "$2" >> "$_pf" || die "could not write $_pf"
  say "  $1 recorded in $_pf — new terminals pick it up"
  PROFILE_CHANGED="$_pf"
}
set_profile_line ENVZN_ROOT "export ENVZN_ROOT=\"$ENVZN_ROOT\"  $_tag"

# GNU make, by the name install.sh found for it: `gmake` on FreeBSD, where `make`
# is BSD make and cannot read the Makefile.
MAKE_CMD="${ENVZN_MAKE:-make}"
have "$MAKE_CMD" || die "$MAKE_CMD (GNU make) is required — run ./install.sh first"
have python3 || die "python3 is required — run ./install.sh first"

step "Building the toolchain"
run mkdir -p "$LIBDIR"
# WRITE build/platform.mk BEFORE make starts. On a tree with no build/platform.mk,
# make regenerates every included fragment (platform.mk, each module's plan.mk and
# .d files) in ONE pass before it restarts, and a compile that runs in that pass
# sees EV_CXX and the flags still empty: the recipe becomes `-I…/lib`, make reads
# the `-` as "ignore errors", prints "I/…/lib: No such file or directory", and
# compiles again after the restart. Harmless, but it reads as a failure (seen on a
# clean Mac, 2026-10-07). Asking make for platform.mk alone does not help: it is the
# same one pass. So render it here, with the command the Makefile's own rule runs,
# for the profile `make bootstrap` uses.
if [ "$DRY_RUN" -eq 0 ]; then
  mkdir -p "$EVROOT/build"
  printf '%s\n' prod > "$EVROOT/build/.profile"
  if ! python3 "$EVROOT/epm/tools/evbuild.py" config --make --profile prod > "$EVROOT/build/platform.mk.tmp"; then
    die "could not render build/platform.mk (epm/tools/evbuild.py config)"
  fi
  mv -f "$EVROOT/build/platform.mk.tmp" "$EVROOT/build/platform.mk"
fi
run sh -c "cd '$EVROOT' && $MAKE_CMD bootstrap"

# ── 5. The packages — through epm, which is the point ────────────────────────
# Every install now exercises epm's real multi-module path, which is the best
# available test of it: it resolves each workspace member's dependency graph,
# builds post-order, and stages each library into lib/. The alternative —
# listing the bundle's modules here — is the accumulation problem the workspace
# exists to remove, in shell instead of in make.
#
# EV_COMPILER is set explicitly rather than relying on epm's discovery ladder.
# The ladder would find it (walk up from epm/build/ to bin/evc), but being
# explicit means a layout change surfaces as a clear failure here rather than as
# epm silently choosing a different compiler.
# ── 7. External libraries — asked of epm, not hardcoded here ────────────────
# THE MODULES DECLARE WHAT THEY NEED; this script only acts on the answer. Each
# manifest carries an `external-dependencies` block and epm resolves it across
# five rungs, so the list of libraries lives with the modules that need them and
# cannot drift out of date here. Regex needs PCRE2; AdvancedMath needs
# Accelerate on macOS (free) or OpenBLAS on Linux; OpenSSL was handled earlier
# because Networking is the one module still carrying buildFlags.
#
# THIS RUNS AFTER THE TOOLCHAIN IS BUILT because `epm` is the thing that answers
# the question, and `make bootstrap` is what produces epm.
step "Checking external libraries"
EPM_BIN="$EVROOT/epm/build/epm"
if [ "$DRY_RUN" -eq 1 ]; then
  say "  [dry-run] would resolve each module's declared externals, and offer anything missing"
elif [ ! -x "$EPM_BIN" ]; then
  say "  epm not built yet — skipping (the build step below will fail first)"
else
  # NO `--verify` HERE, deliberately. That flag additionally inspects the
  # libraries recorded in a module's BUILT dylib — so before `epm build envzn`
  # it reports "no module_plan.json under <mod> - build it first" for every
  # module, which is noise that hides the one real answer. Plain `externals`
  # resolves the DECLARATION, which is the question being asked: can this
  # machine supply what the manifests ask for? A resolution that falls back to
  # the `candidates` rung with no version means the installer rung did not
  # answer — usually because the library is genuinely absent.
  # PER MODULE, because `epm externals` takes a module FOLDER — invoking it at
  # the repo root fails with "no module manifest in '.'", which is a check that
  # runs and verifies nothing. The member list comes from the workspace file, so
  # adding a module to the workspace is all it takes to have its externals
  # checked here.
  _ext_out="${TMPDIR:-/tmp}/envzn-ext.$$"
  : > "$_ext_out"
  for _mod in $(python3 - "$EVROOT/envzn-workspace.json" <<'PYEOF'
import json, sys
print(" ".join(json.load(open(sys.argv[1])).get("members", [])))
PYEOF
  ); do
    [ -d "$EVROOT/$_mod" ] || continue
    ( cd "$EVROOT" && "$EPM_BIN" externals "$_mod" ) >> "$_ext_out" 2>&1 || true
  done
  # Only the dependency lines are interesting; a module with none says nothing.
  grep -vE "^epm: libraries recorded|^  /|^ *all [0-9]+ present" "$_ext_out" | sed 's/^/  /' || true

  # PCRE2 is the one external a base clone needs and does not get for free.
  # Match epm's FAILURE text only. A resolved line reads
  #   "pcre2  -  /opt/homebrew/opt/pcre2  (installer)"
  # where "-" means "version unknown", so a pattern like "pcre2 +-" reads
  # success as failure (it did, on a clean Mac, 2026-10-07).
  if grep -qiE "not found|no candidate" "$_ext_out" 2>/dev/null; then
    say "  an external library could not be resolved"
    # The package's NAME on this machine, recorded by install.sh, which knows
    # the package manager (libpcre2-dev, pcre2-devel, pcre2).
    _ext_pkg="${ENVZN_PCRE2_PKG:-pcre2}"
    # install.sh acquires PCRE2 and OpenSSL; this script only builds and has no
    # package manager of its own. It used to call pkg_install, a function defined
    # only in install.sh, which failed as "not found" here and let the build die
    # later on Regex.
    die "an external library is missing — re-run install.sh (it installs it), or install ${_ext_pkg} yourself"
  fi
  rm -f "$_ext_out"
fi

step "Building the packages with epm"
EPM_BIN="$EVROOT/epm/build/epm"
if [ "$DRY_RUN" -eq 0 ]; then
  [ -x "$EPM_BIN" ] || die "epm was not built at $EPM_BIN"
  ( cd "$EVROOT" && EV_COMPILER="$EVROOT/bin/evc" "$EPM_BIN" build envzn ) \
    || die "epm build envzn failed"
else
  say "  [dry-run] would run: cd $EVROOT && epm build envzn"
fi

# ── 6. Install ───────────────────────────────────────────────────────────────
# Layout mirrors the build tree so the compiler's own lib discovery keeps
# working: <prefix>/bin holds evc + the compiler package, <prefix>/lib holds
# the staged shared libraries, and evc finds lib/ by walking up from bin/.
step "Installing into $PREFIX"
run mkdir -p "$PREFIX/bin" "$PREFIX/lib"
if [ "$DRY_RUN" -eq 0 ]; then
  cp "$EVROOT/bin/evc" "$PREFIX/bin/"
  rm -rf "$PREFIX/bin/compiler"
  cp -R "$EVROOT/bin/compiler" "$PREFIX/bin/compiler"
  # evc reads its version from bin/compiler.version beside compiler/; without it
  # the installed copy reports 0.0.0.
  cp "$EVROOT/bin/compiler.version" "$PREFIX/bin/"
  cp "$EVROOT/epm/build/epm" "$PREFIX/bin/epm"
  chmod +x "$PREFIX/bin/evc" "$PREFIX/bin/epm"
  cp "$LIBDIR"/* "$PREFIX/lib/"
  # RE-SIGN AFTER THE COPY. On Apple Silicon a Mach-O must carry a valid
  # signature to execute, and the ad-hoc signature the linker applies does NOT
  # survive `cp` — the copy is killed with SIGKILL and no message, which reads
  # as "epm is broken" rather than "epm is unsigned". The same fix is in the
  # internal Makefile's epm target. `codesign` does not exist on Linux, hence
  # the guard; a signing failure must not fail the install, hence `|| true`.
  if [ "$OS" = "Darwin" ] && have codesign; then
    codesign -s - -f "$PREFIX/bin/epm" >/dev/null 2>&1 || true
    # The library extension is build-config.json's, not this script's.
    _libext="$(python3 "$EVROOT/epm/tools/evbuild.py" config --json \
      | python3 -c 'import json, sys; print(json.load(sys.stdin)["libExt"])')" \
      || die "could not read the library extension from epm/build-config.json"
    for _lib in "$PREFIX"/lib/*."$_libext"; do
      [ -f "$_lib" ] && codesign -s - -f "$_lib" >/dev/null 2>&1 || true
    done
  fi
else
  say "  [dry-run] would install evc + compiler/ + epm -> $PREFIX/bin, libraries -> $PREFIX/lib"
fi

# ── 7. Verify + next steps ───────────────────────────────────────────────────
# ── 8. Verify — the LANGUAGE, not just the binaries ─────────────────────────
# `evc --version` proves a process starts and exits 0. It does not prove the
# language works, and the difference is not theoretical: an earlier version of
# this installer passed that check having compiled nothing at all and installed
# zero files.
#
# So the real check is the diagnostics suite at level 1 — the functional tier,
# written from the constitution rather than from the compiler. It asks the one
# question a version string cannot: does THIS build, on THIS machine, implement
# the language? A stranger's Mac will not reintroduce a bug fixed in the
# emitter; it will have a different clang, arch and libc.
#
# Levels ASCEND into depth — level 1 is the quickest, not the most thorough.
step "Verifying the toolchain runs"
if [ "$DRY_RUN" -eq 0 ]; then
  "$PREFIX/bin/evc" --version || die "evc did not run from $PREFIX/bin"
  "$PREFIX/bin/epm" version || die "epm did not run from $PREFIX/bin"
else
  say "  [dry-run] would run evc --version and epm version"
fi

step "Verifying the language (diagnostics, level 1)"
if [ "$DRY_RUN" -eq 0 ]; then
  [ -x "$EVROOT/bin/run_diagnostics.sh" ] \
    || die "bin/run_diagnostics.sh is missing — the payload is incomplete"
  # Fails the install loudly. A language that does not behave as specified is
  # not a warning to be scrolled past on a machine nobody has tested before.
  sh "$EVROOT/bin/run_diagnostics.sh" --level 1 \
    || die "the language diagnostics FAILED — this installation is not usable"
else
  say "  [dry-run] would run bin/run_diagnostics.sh --level 1"
fi

# PATH IS RECORDED, NOT PRINTED (Brian, 2026-10-09). This used to print the export
# line for the developer to add, on rustup's opt-in convention, while install.sh
# wrote its own settings into the same profile; a new developer expects the tools
# to be there afterwards. The line is tagged like ENVZN_ROOT's, said aloud above,
# and replaced, not duplicated, on a re-run.
step "Putting $PREFIX/bin on PATH"
set_profile_line PATH "export PATH=\"$PREFIX/bin:\$PATH\"  $_tag"
PATH="$PREFIX/bin:$PATH"; export PATH

cat <<EOF

Envzn installed to $PREFIX, and $PREFIX/bin is on PATH in new terminals.

Then:

    evc --version
    epm --help
EOF
# A script cannot change the environment of the shell that started it, so the
# ENVZN_ROOT just recorded is in new terminals only, until this one re-reads it.
if [ -n "$PROFILE_CHANGED" ]; then
  cat <<EOF

ENVZN_ROOT and PATH were recorded in $PROFILE_CHANGED, which THIS terminal has not
read. Before running evc, epm or make here:

    source $PROFILE_CHANGED

(or open a new terminal).
EOF
fi

