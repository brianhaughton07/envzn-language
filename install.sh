#!/bin/sh
# install.sh — Envzn toolchain bootstrap (build from source).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
#   curl -fsSL https://envzn-lang.org/download -o envzn-language.tar.gz
#   tar xzf envzn-language.tar.gz && cd envzn-language-*
#   sh install.sh && sh install2.sh
#
# Builds the compiler, kernel, and package manager from source and installs them
# into a prefix (default ~/.envzn). Build-from-source is the coherent default:
# clang++ and Python are required anyway, because `epm install` compiles fetched
# modules locally.
#
# AUTHORED in envzn-internals as public-assets/install.sh and PROMOTED to the
# root of envzn-language by public-sync.sh. Edit it there, never in the public
# repo (public repos are derived views).
#
# Flags:
#   --prefix DIR   install root                 (default: $HOME/.envzn)
#   --ref REF      git tag/branch to build      (default: main)
#   --dry-run      print what would happen, change nothing
#   --version      print the installer's version and exit
#   --help
#
# Design: docs/specifications-drafted/public-release-design.md §6, §7.

set -eu

REPO_URL="https://github.com/brianhaughton07/envzn-language.git"
PREFIX="${ENVZN_PREFIX:-$HOME/.envzn}"
REF="main"
DRY_RUN=0
ASSUME_YES=0
SKIP_PREREQS=0

say()  { printf '%s\n' "$*"; }
step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'install.sh: %s\n' "$*" >&2; exit 1; }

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
  printf '%s %s\n' "install.sh" "${_vv:-(version unknown: not run from a git checkout)}"
}

# Every mutating action goes through run(), so --dry-run is honest rather than
# a claim: there is no second code path that could drift from the real one.
run() {
  if [ "$DRY_RUN" -eq 1 ]; then
    printf '  [dry-run] %s\n' "$*"
  else
    "$@"
  fi
}

# NOTE: there is no cleanup trap, deliberately. This script used to build in a
# `mktemp -d` and delete it on exit, which broke the install it had just done —
# the linker bakes absolute rpaths into the binaries, so removing the build tree
# left the installed epm pointing at nothing. The source now lives under the
# prefix and is kept. See §3.

usage() {
  # The whole header comment, however long it grows: a fixed line range cut the
  # help short every time a flag was added.
  awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) [ $# -ge 2 ] || die "--prefix needs a directory"; PREFIX="$2"; shift 2 ;;
    --ref)    [ $# -ge 2 ] || die "--ref needs a git ref";      REF="$2";    shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --yes|-y)  ASSUME_YES=1; shift ;;
    --skip-prereqs) SKIP_PREREQS=1; shift ;;
    --version|-V) print_version; exit 0 ;;
    --help|-h) usage; exit 0 ;;
    *) die "unknown option: $1  (try --help)" ;;
  esac
done

# First line of every run, so any pasted output says which installer produced it.
print_version

# ── 1. Platform ──────────────────────────────────────────────────────────────
step "Detecting platform"
OS="$(uname -s)"
ARCH="$(uname -m)"
# The shared-library extension is NOT decided here: it is build-config.json's
# `platform.sharedLib`, read through epm/tools/evbuild.py once Python is ready.
case "$OS" in
  Darwin|Linux|FreeBSD) ;;
  MINGW*|MSYS*|CYGWIN*)
    die "Windows is not a v1 target. Install WSL and re-run this script inside it." ;;
  *) die "unsupported platform: $OS" ;;
esac

# THE DISTRIBUTION decides the package manager and the package names, not the
# kernel: Debian and Fedora run the same Linux and name OpenSSL's headers
# `libssl-dev` and `openssl-devel`. /etc/os-release is the standard place to ask,
# and every current distribution ships it. ID names the distribution and ID_LIKE
# its family, so Ubuntu, Mint and Pop!_OS land on `debian`, and RHEL, Rocky and
# Alma on `fedora`. ENVZN_OS_RELEASE points elsewhere, for testing.
DISTRO=""
if [ "$OS" = "Linux" ]; then
  _osr="${ENVZN_OS_RELEASE:-/etc/os-release}"
  _id=""; _like=""; _pretty=""
  if [ -r "$_osr" ]; then
    _id="$(sed -n 's/^ID=//p' "$_osr" | tr -d '"' | head -1)"
    _like="$(sed -n 's/^ID_LIKE=//p' "$_osr" | tr -d '"' | head -1)"
    _pretty="$(sed -n 's/^PRETTY_NAME=//p' "$_osr" | tr -d '"' | head -1)"
  fi
  for _w in $_id $_like; do
    case "$_w" in
      debian|ubuntu) DISTRO="debian"; break ;;
      fedora|rhel|centos) DISTRO="fedora"; break ;;
    esac
  done
  [ -n "$DISTRO" ] || DISTRO="other"
  say "  $OS $ARCH  (${_pretty:-unknown distribution}; family: $DISTRO)"
else
  say "  $OS $ARCH"
fi
if [ "$OS" = "FreeBSD" ] || [ "$DISTRO" = "fedora" ] || [ "$DISTRO" = "other" ]; then
  # Said up front, so a failure further down reads as what it is.
  say "  NOTE: this platform's install path is written but not yet verified on a real"
  say "        machine (verified: macOS, Ubuntu 26.04). Please report what breaks."
fi

# ── 2. STAGE 0 — a package manager, in POSIX shell and nothing else ──────────
# NOTHING PYTHON MAY RUN IN THIS SECTION. The toolchain prober is Python, and on
# a clean machine Python is one of the things we are here to install — so
# "probe first" is circular. The order is therefore: get a package manager, use
# it to get Python, and only then run anything written in Python.
#
# A PACKAGE HAS SEVERAL PLAUSIBLE HOMES, so walk a list rather than assume one.
# Homebrew alone has four, and which is right depends on architecture and OS:
# Apple Silicon puts it in /opt/homebrew, Intel Macs in /usr/local, and Linux in
# /home/linuxbrew or under $HOME.
step "Locating a package manager"

have() { command -v "$1" >/dev/null 2>&1; }

# ask <question> — 0 for yes. `--yes` answers in advance; no TTY DECLINES rather
# than hanging, because a script that blocks forever on a closed stdin is worse
# than one that refuses. Reads from /dev/tty, not stdin, so the prompt still
# works when this script is itself piped from curl.
ask() {
  [ "$ASSUME_YES" -eq 1 ] && return 0
  # -r, not -e. The no-TTY case that matters is CI, where there is no
  # controlling terminal to read from. A `curl | sh` install DOES have one —
  # stdin is the pipe, but /dev/tty is still the user's terminal, and prompting
  # there is exactly how that idiom is meant to work. Testing -e would pass on a
  # /dev/tty that cannot be read, and the read would then block forever.
  # And /dev/tty must actually OPEN: with no controlling terminal it exists and
  # reads as readable, and the prompt then printed "Device not configured".
  if [ ! -t 0 ] && ! { : < /dev/tty; } 2>/dev/null; then
    say "  not a terminal, so nothing was done. Re-run with --yes to allow it."
    return 1
  fi
  printf "  %s [y/N] " "$1"
  read -r _reply < /dev/tty 2>/dev/null || return 1
  case "$_reply" in y|Y|yes|YES|Yes) return 0 ;; *) return 1 ;; esac
}

# ROOT, for the system package managers. Homebrew refuses to run as root; apt,
# dnf and pkg need it. sudo is the usual way in, but a FreeBSD box often has doas
# instead, and a root shell needs neither.
if [ "$(id -u)" = "0" ]; then SUDO=""
elif have sudo; then SUDO="sudo "
elif have doas; then SUDO="doas "
else SUDO="sudo "
fi

# install_cmd <package> — the platform's own command to install one package.
install_cmd() {
  case "$PKG" in
    brew) printf '%s' "$BREW install $1" ;;
    apt)  printf '%s' "${SUDO}apt-get install -y $1" ;;
    dnf)  printf '%s' "${SUDO}dnf install -y $1" ;;
    pkg)  printf '%s' "${SUDO}pkg install -y $1" ;;
    *)    return 1 ;;
  esac
}

# pkgname <python|openssl|pcre2|clang|gmake|bash> — what THIS package manager
# calls it. One table, so a new distribution is one column rather than a hunt
# through every step.
pkgname() {
  case "$PKG:$1" in
    brew:python) printf '%s' "python@$PY_MIN_MAJOR.$PY_MIN_MINOR" ;;
    apt:python|dnf:python) printf '%s' "python$PY_MIN_MAJOR.$PY_MIN_MINOR" ;;
    pkg:python)  printf '%s' "python$PY_MIN_MAJOR$PY_MIN_MINOR" ;;
    brew:openssl) printf '%s' "openssl@3" ;;
    apt:openssl) printf '%s' "libssl-dev" ;;
    dnf:openssl) printf '%s' "openssl-devel" ;;
    pkg:openssl) printf '%s' "openssl" ;;
    brew:pcre2|pkg:pcre2) printf '%s' "pcre2" ;;
    apt:pcre2)   printf '%s' "libpcre2-dev" ;;
    dnf:pcre2)   printf '%s' "pcre2-devel" ;;
    apt:clang|dnf:clang) printf '%s' "clang" ;;
    pkg:clang)   printf '%s' "llvm21" ;;
    *:gmake)     printf '%s' "gmake" ;;
    *:bash)      printf '%s' "bash" ;;
    *)           return 1 ;;
  esac
}

# pkg_install <what> <human name> — acquire through whatever Stage 0 secured.
# Asks first, runs the platform's own command, and returns non-zero when the
# user declines so the caller can decide whether that is fatal.
pkg_install() {
  _what="$1"; _human="${2:-$1}"
  _cmd="$(install_cmd "$_what")" || { say "  no package manager available to install $_human"; return 1; }
  if ask "install $_human now?  ($_cmd)"; then
    # shellcheck disable=SC2086  # ours, and the splitting is intended
    $_cmd || { say "  installing $_human failed"; return 1; }
    return 0
  fi
  say "  declined. Install it yourself with:"
  say "    $_cmd"
  return 1
}

BREW=""
find_brew() {
  if have brew; then BREW="$(command -v brew)"; return 0; fi
  for _cand in /opt/homebrew/bin/brew \
               /usr/local/bin/brew \
               /home/linuxbrew/.linuxbrew/bin/brew \
               "$HOME/.linuxbrew/bin/brew"; do
    [ -x "$_cand" ] && { BREW="$_cand"; return 0; }
  done
  return 1
}

# A BREW THAT WAS JUST INSTALLED IS NOT ON $PATH. Its installer only PRINTS the
# shellenv line; it cannot edit the running shell. Without this eval, every
# command after a SUCCESSFUL install fails with "brew: command not found" on a
# machine that visibly just installed it — which reads as a broken install.
brew_shellenv() { [ -n "$BREW" ] && eval "$("$BREW" shellenv)" 2>/dev/null || true; }

# WHAT THIS SCRIPT PUTS ON $PATH, IT ALSO PUTS IN THE SHELL PROFILE (Brian,
# 2026-10-07). Exporting PATH reaches only this process; the next terminal would
# find no brew and the system's python3 3.9.6 — and epm runs `python3` by name, so
# every later build would be on the wrong interpreter. Each line is added once,
# marked, at the moment the thing it names is installed or chosen.
profile_file() {
  case "$(basename "${SHELL:-sh}")" in
    zsh)  printf '%s' "$HOME/.zprofile" ;;
    bash) if [ "$OS" = "Darwin" ]; then printf '%s' "$HOME/.bash_profile"; else printf '%s' "$HOME/.bashrc"; fi ;;
    *)    printf '%s' "$HOME/.profile" ;;
  esac
}
persist_line() {   # persist_line <what> <shell line>
  _pf="$(profile_file)"
  if [ "$DRY_RUN" -eq 1 ]; then say "  [dry-run] would add to $_pf:  $2"; return 0; fi
  if [ -f "$_pf" ] && grep -qF -- "$2" "$_pf"; then return 0; fi
  printf '\n# Added by Envzn install.sh: %s\n%s\n' "$1" "$2" >> "$_pf" || die "could not write $_pf"
  say "  added $1 to $_pf — new terminals pick it up"
  PROFILE_CHANGED="$_pf"
}
# Set when this run wrote to the profile, so the closing message can say that THIS
# terminal does not have the change yet: a script cannot alter the environment of
# the shell that started it, and a plain `make` or `epm` here would still find the
# old brew and python3 (Brian found it on a clean Mac, 2026-10-08).
PROFILE_CHANGED=""

PKG=""
if [ "$SKIP_PREREQS" -eq 1 ]; then
  say "  --skip-prereqs: assuming this machine is already set up"
elif find_brew; then
  have brew || persist_line "Homebrew" "eval \"\$($BREW shellenv)\""
  brew_shellenv
  say "  homebrew $("$BREW" --version 2>/dev/null | head -1 | cut -d' ' -f2)  ($BREW)"
  PKG="brew"
elif [ "$OS" = "Linux" ]; then
  # Linux is not Homebrew's home: the distribution's own manager is the answer,
  # and Linuxbrew, though it exists, would be the wrong default. The FAMILY picks
  # the manager; an unrecognised distribution takes whichever is installed.
  case "$DISTRO" in
    debian) have apt-get && PKG="apt" ;;
    fedora) have dnf && PKG="dnf" ;;
    *)      if have apt-get; then PKG="apt"; elif have dnf; then PKG="dnf"; fi ;;
  esac
  _whose="the $DISTRO family's package manager"
  [ "$DISTRO" = "other" ] && _whose="found on an unrecognised distribution"
  case "$PKG" in
    apt) say "  apt-get  ($_whose)" ;;
    dnf) say "  dnf  ($_whose)" ;;
    *)   die "no supported package manager found (looked for apt-get and dnf; distribution family: $DISTRO)" ;;
  esac
elif [ "$OS" = "FreeBSD" ]; then
  # pkg ships with the base system but is only a bootstrap stub until first run;
  # `pkg -N` asks whether it is bootstrapped without triggering it.
  if have pkg && pkg -N >/dev/null 2>&1; then
    say "  pkg  (FreeBSD's package manager)"
    PKG="pkg"
  elif [ "$DRY_RUN" -eq 1 ]; then
    say "  [dry-run] pkg is not bootstrapped; would stop and ask for: ${SUDO}pkg bootstrap"
    PKG="pkg"
  else
    die "FreeBSD's pkg is not bootstrapped yet — run '${SUDO}pkg bootstrap', then re-run this script"
  fi
elif [ "$DRY_RUN" -eq 1 ]; then
  # Name what WOULD be used, so every later dry-run message reads correctly
  # instead of trailing off into an empty variable.
  PKG="brew"
  say "  [dry-run] Homebrew absent; would offer to install it with curl, then use $PKG"
else
  # curl is the ONE tool assumed present: macOS ships it at /usr/bin/curl and
  # effectively every Linux has it. If it is missing there is no bootstrap left.
  have curl || die "Homebrew is missing and so is curl — install either one, then re-run"
  say "  Homebrew not found in any known location"
  say "  it is needed for the compiler toolchain, Python, and two C libraries"
  if ask "install Homebrew now? (downloads and runs https://brew.sh's installer, which will ask for your password)"; then
    # NONINTERACTIVE is what makes --yes mean something: the upstream installer
    # otherwise stops for a confirmation keypress of its own.
    if [ "$ASSUME_YES" -eq 1 ]; then
      NONINTERACTIVE=1 /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" || die "the Homebrew installer failed"
    else
      /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" || die "the Homebrew installer failed"
    fi
    # RE-PROBE. Never conclude an install worked because its exit code was 0 —
    # look for the thing itself, in every place it could have landed.
    find_brew || die "Homebrew reported success but no brew binary was found"
    brew_shellenv
    persist_line "Homebrew" "eval \"\$($BREW shellenv)\""
    say "  homebrew $("$BREW" --version 2>/dev/null | head -1 | cut -d' ' -f2)  ($BREW)"
    PKG="brew"
  else
    say "  declined. Install it yourself with:"
    say "    /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
    die "a package manager is required to continue"
  fi
fi

# ── 3. STAGE 1 — Python, through the package manager Stage 0 just secured ────
# THE FLOOR IS 3.13, and it is stated here once. `epm/build-config.json`
# requires 3.13 while this script used to ask for 3.11 — two numbers for one
# rule, which meant the installer could pass a machine the build would later
# reject. A clean Mac has 3.9.6 in /usr/bin, so failing this check is the COMMON
# case, not the edge one.
PY_MIN_MAJOR=3
PY_MIN_MINOR=13

step "Checking Python"

# py_ok <interpreter> — 0 when it is new enough. Asks the interpreter itself
# rather than parsing `--version`, so a vendor's version string cannot mislead.
py_ok() {
  [ -x "$1" ] || command -v "$1" >/dev/null 2>&1 || return 1
  "$1" -c "import sys; sys.exit(0 if sys.version_info >= ($PY_MIN_MAJOR, $PY_MIN_MINOR) else 1)" 2>/dev/null
}

# A PACKAGE HAS SEVERAL PLAUSIBLE HOMES — the same rule as Stage 0's brew walk.
# `python3` on PATH is tried FIRST but is not trusted: on macOS it is usually
# /usr/bin/python3, the system copy, which is too old and which a Homebrew
# install does NOT displace. That shadowing is the trap here: `brew install
# python@3.13` succeeds, `python3 --version` still answers 3.9.6, and the
# failure surfaces much later as a syntax error in the compiler.
PY=""
find_python() {
  _pyver="$PY_MIN_MAJOR.$PY_MIN_MINOR"
  for _cand in python3 \
               "/opt/homebrew/bin/python$_pyver"  "/opt/homebrew/bin/python3" \
               "/usr/local/bin/python$_pyver"     "/usr/local/bin/python3" \
               "/home/linuxbrew/.linuxbrew/bin/python$_pyver" \
               "/usr/bin/python$_pyver"           "/usr/bin/python3"; do
    if py_ok "$_cand"; then
      PY="$(command -v "$_cand" 2>/dev/null || printf '%s' "$_cand")"
      return 0
    fi
  done
  # Ask the package manager where it put things, rather than guessing a prefix.
  if [ -n "$BREW" ]; then
    _bp="$("$BREW" --prefix "python@$_pyver" 2>/dev/null)/bin/python$_pyver"
    py_ok "$_bp" && { PY="$_bp"; return 0; }
  fi
  return 1
}

if [ "$SKIP_PREREQS" -eq 1 ]; then
  PY="$(command -v python3 2>/dev/null)"
  say "  --skip-prereqs: using $PY unchecked"
elif find_python; then
  say "  python $("$PY" -V 2>&1 | cut -d' ' -f2)  ($PY)"
elif [ "$DRY_RUN" -eq 1 ]; then
  say "  [dry-run] Python $PY_MIN_MAJOR.$PY_MIN_MINOR+ absent; would install it with $PKG"
  PY="python3"
else
  _found="$(python3 -V 2>&1 || echo none)"
  say "  Python $PY_MIN_MAJOR.$PY_MIN_MINOR+ not found (this machine has: $_found)"
  _cmd="$(install_cmd "$(pkgname python)")" || die "no package manager available to install Python with"
  if ask "install it now?  ($_cmd)"; then
    # shellcheck disable=SC2086  # _cmd is ours, and word-splitting is the point
    $_cmd || die "installing Python failed"
    # RE-PROBE, and re-probe by VERSION. A package manager exiting 0 is not
    # evidence the interpreter is reachable — see the shadowing note above.
    find_python || die "Python installed but no interpreter >= $PY_MIN_MAJOR.$PY_MIN_MINOR was found on this machine"
    say "  python $("$PY" -V 2>&1 | cut -d' ' -f2)  ($PY)"
  else
    say "  declined. Install it yourself with:"
    say "    $_cmd"
    die "Python $PY_MIN_MAJOR.$PY_MIN_MINOR+ is required to continue"
  fi
fi

# PUT THE CHOSEN INTERPRETER FIRST ON $PATH, rather than threading it through
# every later call. The Makefile invokes `python3` by name (EVC and EVBUILD both
# do), and so does epm — so the fix has to be the one `python3` resolves to, not
# a variable only this script knows about.
#
# THE NAME `python3` MUST BE THE CHOSEN ONE, not just its directory first. Homebrew's
# python@3.13 installs `python3.13` in /opt/homebrew/bin; plain `python3` there is
# whatever Homebrew's DEFAULT Python is, and may not exist at all, so prepending
# the directory left `python3` at the system's 3.9.6 (found on a clean Mac,
# 2026-10-07). Find a directory whose `python3` IS new enough: its own directory,
# else Homebrew's unversioned libexec/bin, else a link under ~/.envzn.
python3_dir() {
  _d="$(dirname "$PY")"
  if py_ok "$_d/python3"; then printf '%s' "$_d"; return 0; fi
  if [ -n "$BREW" ]; then
    _l="$("$BREW" --prefix "python@$PY_MIN_MAJOR.$PY_MIN_MINOR" 2>/dev/null)/libexec/bin"
    if py_ok "$_l/python3"; then printf '%s' "$_l"; return 0; fi
  fi
  _s="$HOME/.envzn/python/bin"
  mkdir -p "$_s" && ln -sf "$PY" "$_s/python3" && printf '%s' "$_s"
}
if [ "$DRY_RUN" -eq 0 ] && [ -n "$PY" ] && [ "$PY" != "python3" ] && ! py_ok python3; then
  PYBIN="$(python3_dir)" || die "could not put a python3 >= $PY_MIN_MAJOR.$PY_MIN_MINOR on PATH"
  PATH="$PYBIN:$PATH"; export PATH
  persist_line "Python $PY_MIN_MAJOR.$PY_MIN_MINOR" "export PATH=\"$PYBIN:\$PATH\""
fi
# Verify by asking the name every later step will use.
if [ "$DRY_RUN" -eq 0 ] && [ "$SKIP_PREREQS" -eq 0 ]; then
  py_ok python3 || die "python3 on PATH is $(python3 -V 2>&1), not >= $PY_MIN_MAJOR.$PY_MIN_MINOR"
  say "  python3 → $(command -v python3)  ($(python3 -V 2>&1 | cut -d' ' -f2))"
fi

# ── 4. The remaining prerequisites ───────────────────────────────────────────
# Checked BEFORE anything is fetched or built, so a missing tool costs a second
# rather than surfacing halfway through a kernel compile.
step "Checking prerequisites"

# GNU MAKE, by the name this platform gives it. The Makefile is GNU make; on
# FreeBSD `make` is BSD make, which cannot read it, and GNU make is `gmake`.
# install2.sh reads the choice from build/install-env.sh.
MAKE_CMD="make"
[ "$OS" = "FreeBSD" ] && MAKE_CMD="gmake"

# need_tool <command> <logical package> <human name> — present, or offered.
need_tool() {
  have "$1" && return 0
  if [ "$DRY_RUN" -eq 1 ]; then
    say "  [dry-run] $3 absent; would install $(pkgname "$2" || printf '%s' "$2") with $PKG"
    return 0
  fi
  _p="$(pkgname "$2")" || die "$3 is required and this script does not know its package name here"
  pkg_install "$_p" "$3" || die "$3 is required to continue"
  have "$1" || die "$3 installed but '$1' is still not on PATH"
}

have tar || die "missing required tool: tar"
need_tool "$MAKE_CMD" gmake "GNU make"
# A C++ compiler of any version, so the probe below has something to report. The
# probe decides whether it is NEW ENOUGH, and offers the route if it is not.
have clang++ || have c++ || have clang++21 || need_tool clang++ clang "clang"
if [ "$OS" = "FreeBSD" ]; then
  # THE MAKEFILE RUNS EVERY RECIPE WITH /bin/bash (`SHELL := /bin/bash`), and
  # FreeBSD installs bash at /usr/local/bin/bash. Until the Makefile finds bash on
  # PATH, the only fix is a link; this script names it rather than making it,
  # because writing into /bin is the user's call.
  need_tool bash bash "bash"
  [ -x /bin/bash ] || die "the Makefile runs its recipes with /bin/bash, and FreeBSD keeps bash at $(command -v bash 2>/dev/null || echo /usr/local/bin/bash). Link it, then re-run:  ${SUDO}ln -s $(command -v bash 2>/dev/null || echo /usr/local/bin/bash) /bin/bash"
fi
say "  C++ compiler, tar, $MAKE_CMD"

# OpenSSL — required by Networking (TLS), which epm needs to fetch over HTTPS.
# Discovery ladder (design §7.2): pkg-config, then the platform default, then
# verify the header and library actually exist. Assume-but-verify: never
# silently assume a prefix that isn't there.
step "Locating OpenSSL 3"
OPENSSL_PREFIX="${OPENSSL_PREFIX:-}"
if [ -z "$OPENSSL_PREFIX" ] && have pkg-config; then
  OPENSSL_PREFIX="$(pkg-config --variable=prefix openssl 2>/dev/null || true)"
fi
if [ -z "$OPENSSL_PREFIX" ] && [ "$OS" = "Darwin" ] && have brew; then
  OPENSSL_PREFIX="$(brew --prefix openssl@3 2>/dev/null || true)"
fi
[ -z "$OPENSSL_PREFIX" ] && [ -f /usr/include/openssl/ssl.h ] && OPENSSL_PREFIX="/usr"

# OFFER, DO NOT MERELY INSTRUCT. This used to die with
# "Install it: brew install openssl@3" — an instruction that itself requires the
# thing a clean machine is missing. Stage 0 secured a package manager precisely
# so this step can act.
if [ -z "$OPENSSL_PREFIX" ] || [ ! -f "$OPENSSL_PREFIX/include/openssl/ssl.h" ]; then
  say "  OpenSSL 3 not found (Networking needs it for TLS, and epm fetches over HTTPS)"
  _ssl_pkg="$(pkgname openssl)" || die "OpenSSL 3 is required and this script does not know its package name here"
  if [ "$DRY_RUN" -eq 1 ]; then
    say "  [dry-run] would install $_ssl_pkg with $PKG"
    OPENSSL_PREFIX="${OPENSSL_PREFIX:-/dry-run}"
  elif pkg_install "$_ssl_pkg" "OpenSSL 3"; then
    # RE-DISCOVER, do not assume a prefix. A package manager exiting 0 says a
    # formula was installed, not where its headers landed.
    OPENSSL_PREFIX=""
    have pkg-config && OPENSSL_PREFIX="$(pkg-config --variable=prefix openssl 2>/dev/null || true)"
    [ -z "$OPENSSL_PREFIX" ] && [ -n "$BREW" ] && OPENSSL_PREFIX="$("$BREW" --prefix openssl@3 2>/dev/null || true)"
    [ -z "$OPENSSL_PREFIX" ] && [ -f /usr/include/openssl/ssl.h ] && OPENSSL_PREFIX="/usr"
    [ -f "$OPENSSL_PREFIX/include/openssl/ssl.h" ] || die "OpenSSL 3 installed but its headers were not found"
  else
    die "OpenSSL 3 is required to continue"
  fi
fi
say "  OPENSSL_PREFIX=$OPENSSL_PREFIX"
# Networking's and epm's manifests expand ${OPENSSL_PREFIX}; export it so the
# compiler invocations below inherit the prefix we just verified.
export OPENSSL_PREFIX

# PCRE2, THE SAME WAY AS OPENSSL — this script prepares the machine; install2.sh
# only builds. Regex binds PCRE2 directly, and nothing acquired it: install2.sh's
# fallback called a pkg_install defined only in THIS script, so on a clean Mac the
# build would have died on Regex (found 2026-10-07). The library itself is what is
# checked for, since `brew --prefix pcre2` prints a path either way.
step "Locating PCRE2"
pcre2_present() {
  # THE HEADER AND THE LIBRARY, TOGETHER. macOS itself ships /usr/lib/libpcre2-8.dylib
  # with no pcre2.h, so a library on its own proves nothing: Regex compiles against
  # pcre2.h. Accepting /usr/lib's copy is exactly how install.sh skipped PCRE2 on a
  # clean Mac and left install2.sh to report it missing (2026-10-07).
  if have pkg-config && pkg-config --exists 'libpcre2-8 >= 10.30' 2>/dev/null; then return 0; fi
  _cands="/usr/local /usr"
  [ -n "$BREW" ] && _cands="$("$BREW" --prefix pcre2 2>/dev/null || true) $_cands"
  for _p in $_cands; do
    [ -n "$_p" ] && [ -f "$_p/include/pcre2.h" ] || continue
    for _l in "$_p/lib" "$_p/lib64" "$_p/lib/x86_64-linux-gnu" "$_p/lib/aarch64-linux-gnu"; do
      ls "$_l"/libpcre2-8.* >/dev/null 2>&1 && return 0
    done
  done
  return 1
}
if [ "$SKIP_PREREQS" -eq 1 ]; then
  say "  --skip-prereqs: PCRE2 unchecked"
elif pcre2_present; then
  say "  PCRE2 present"
else
  say "  PCRE2 not found (Regex needs it)"
  _pcre_pkg="$(pkgname pcre2)" || die "PCRE2 is required and this script does not know its package name here"
  if [ "$DRY_RUN" -eq 1 ]; then
    say "  [dry-run] would install $_pcre_pkg with $PKG"
  elif pkg_install "$_pcre_pkg" "PCRE2"; then
    pcre2_present || die "PCRE2 installed but libpcre2-8 was not found"
    say "  PCRE2 present"
  else
    die "PCRE2 is required to continue (Regex binds it)"
  fi
fi

# ── 3. Source ────────────────────────────────────────────────────────────────
# Two entry paths: piped from curl (no tree — clone one), or run from inside an
# existing checkout (use it, so `--ref` is not silently ignored on a tree the
# user already chose).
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
SCRIPT_DIR="$(envzn_tree_root || true)"
if [ -n "$SCRIPT_DIR" ] && [ -x "$SCRIPT_DIR/bin/evc" ]; then
  step "Using the checkout this script lives in"
  SRC="$SCRIPT_DIR"
  say "  $SRC  (--ref '$REF' ignored: building the tree as it stands)"
else
  step "Fetching envzn-language @ $REF"
  have git || die "git is required to fetch the source (or run this script from a checkout)"
  # THE SOURCE TREE IS KEPT, and that is load-bearing rather than a convenience.
  # The linker bakes ABSOLUTE rpaths into every binary — `otool -l epm` shows
  # `.../lib` and the kernel dir — and libENVZN's install name is
  # `@rpath/libENVZN.dylib`. Building in a `mktemp -d` that is then deleted on
  # exit leaves the INSTALLED epm pointing at a directory that no longer exists,
  # so it dies at the user's first command. The old "Verifying" step passed only
  # because it ran before the cleanup trap fired.
  #
  # Keeping the tree under the prefix makes those rpaths permanently valid, and
  # gives the user something to re-run `--ref` against later. It costs disk; a
  # toolchain that cannot start is worse.
  SRCROOT="$PREFIX/src"
  SRC="$SRCROOT/envzn-language"
  run mkdir -p "$SRCROOT"
  if [ -d "$SRC/.git" ]; then
    say "  updating the existing checkout at $SRC"
    run git -C "$SRC" fetch --depth 1 origin "$REF"
    run git -C "$SRC" checkout -q FETCH_HEAD
  else
    run rm -rf "$SRC"
    run git clone --depth 1 --branch "$REF" "$REPO_URL" "$SRC"
  fi
  if [ "$DRY_RUN" -eq 1 ]; then
    say "  [dry-run] would build from $SRC"
    SRC=""
  fi
fi

# ── 4. Build, in dependency order ────────────────────────────────────────────
# kernel -> Networking -> epm  IS THE WHOLE CLOSURE, and it is structural rather
# than a list: epm LINKS libENVZN and libNetworking, so it cannot build them, and
# nothing else in the repo depends on either. Everything above that is epm's job
# (`epm build envzn`, step 5) — this script builds only what epm cannot build for
# itself. Design §1, §3, §3.1a.
#
# Json was in this chain and is NOT toolchain: Networking declares no Envzn
# dependencies at all, so the edge was an ordering artifact. It is an ordinary
# package now, built by epm with the rest of the bundle.
#
# The internal repo does this with `make bootstrap`, but the Makefile is not
# published (public-routing.tsv ships bin/, kernel/, the modules and this
# script), so the same three steps are spelled out here.
#
# THE LAYOUT IS FLAT (2026-08-12) — the `Envzn/` wrapper directory is gone, so a
# clone drops bin/, lib/, kernel/ and the modules at the repo root
# (public-release-design.md §2). Module builds run with cwd = <src> so the
# compiler resolves the flat libs dir at <src>/lib.
EVROOT="$SRC"
# LIBDIR moved to install2.sh with the build — nothing here writes lib/.

# ── 4a. The payload must have ARRIVED before we try to build it ──────────────
# A promote that drops a file must fail HERE, by name — not fifty lines later as
# `cp: ... No such file or directory`, which reads as a broken compiler rather
# than a short checkout. Measured 2026-09-21: with `epm/tools/` unrouted and no
# Makefile, this script emitted the kernel's C++ and then died staging a
# libENVZN that nothing had been able to compile. Every path below is one that
# `make bootstrap` cannot proceed without.
step "Verifying the payload"
payload_missing=""
for p in Makefile bin/evc bin/compiler epm/build-config.json epm/tools/evbuild.py \
         kernel/ENVZN.json kernel/src kernel/native; do
  [ -e "$EVROOT/$p" ] || payload_missing="$payload_missing $p"
done
if [ -n "$payload_missing" ]; then
  say "  incomplete checkout — missing:$payload_missing"
  die "this clone cannot build; re-clone, or report the missing path(s)"
fi
say "  Makefile, compiler, kernel and epm tooling all present"

# ── The C libraries the modules declare ──────────────────────────────────────
# ASKED OF THE MODULES, NOT LISTED HERE. Each manifest's `external-dependencies`
# says what it links, and build-config.json's `nativeDeps` registry says how to
# find it and what each package manager calls it; externals_needed.py reads both
# for this platform. This script used to know two libraries by name, OpenSSL and
# PCRE2, so OpenBLAS, which AdvancedMath declares on Linux, was never offered and
# the data-science workspace failed to build on Ubuntu (2026-10-08). OpenSSL and
# PCRE2 keep their own steps above; here they simply read as present. Declared
# code that ships inside its module (SQLite's amalgamation), system libraries
# (pthread) and macOS frameworks (Accelerate) need nothing installed and are not
# listed.
step "Checking the C libraries the modules declare"
EXT_TOOL="$EVROOT/epm/tools/externals_needed.py"
if [ "$SKIP_PREREQS" -eq 1 ]; then
  say "  --skip-prereqs: unchecked"
elif [ -z "$EVROOT" ] || [ ! -f "$EXT_TOOL" ]; then
  say "  [dry-run] would check every module's declared C libraries once the source is here"
else
  _ext="$(python3 "$EXT_TOOL" "$EVROOT" "$PKG")" || die "could not read the modules' external-dependencies (epm/tools/externals_needed.py)"
  _missing=""
  _ifs_saved="$IFS"
  IFS='
'
  for _row in $_ext; do
    IFS='|' read -r _p _st _pk _mods <<ROWEOF
$_row
ROWEOF
    case "$_st" in
      present) say "  $_p present  (for $_mods)" ;;
      missing) say "  $_p MISSING  (for $_mods)"; _missing="$_missing $_pk" ;;
      *)       say "  $_p: no $PKG package is recorded for it (for $_mods); if the build cannot find it, install it yourself" ;;
    esac
  done
  IFS="$_ifs_saved"
  _missing="${_missing# }"
  if [ -n "$_missing" ]; then
    if [ "$DRY_RUN" -eq 1 ]; then
      say "  [dry-run] would install with $PKG: $_missing"
    elif pkg_install "$_missing" "the missing libraries"; then
      # RE-ASK, by the same rule as every other step: an exit code of 0 says a
      # package was installed, not that the library is where a build will look.
      if python3 "$EXT_TOOL" "$EVROOT" "$PKG" | grep -q '|missing|'; then
        die "installed $_missing, but a declared library is still not found — see the rows above"
      fi
      say "  all declared libraries present"
    else
      # NOT fatal: the toolchain and the base packages build without them. Only the
      # modules named above will fail, and they will say what is missing.
      say "  continuing without them; the modules named above will not build until they are installed"
    fi
  fi
fi

# ── 4b. The toolchain — `make` owns it ───────────────────────────────────────
# kernel -> Networking -> epm IS THE WHOLE CLOSURE, and it is structural rather
# than a list: epm LINKS libENVZN and libNetworking, so it cannot build them, and
# nothing else in the repo depends on either. Everything above that is epm's job
# (`epm build envzn`, step 5) — this script builds only what epm cannot build for
# itself. Design §1, §3, §3.1a.
#
# `evc` IS NEVER INVOKED DIRECTLY. For now it only EMITS C++; compiling and
# linking that output belongs to the Makefile, through `build/platform.mk`. This
# script used to spell out three `evc` calls plus a staging copy, because the
# Makefile was not published — it is published now, and hand-rolling the build
# was exactly how the published tree came to be unbuildable. `make bootstrap`
# also stages the kernel into lib/, so the copy block is gone with it.
#
# No step renders `build/platform.mk`: the Makefile builds it from
# `epm/build-config.json` + `build/.profile` on a cold tree and restarts itself,
# which is why that fragment is `-include`d rather than `include`d.
#
# THE LAYOUT IS FLAT (2026-08-12) — the `Envzn/` wrapper directory is gone, so a
# clone drops bin/, lib/, kernel/ and the modules at the repo root
# (public-release-design.md §2).
# ── 6. STAGE 2 — probe the toolchain, now that Python is guaranteed ─────────
# THIS RUNS AFTER THE PAYLOAD CHECK, not before, because the prober's own
# dependency (epm/tools/evbuild.py) is one of the things that check verifies.
# It also runs after Stage 1, because the prober is written in Python — which is
# the whole reason Stages 0 and 1 exist and come first.
#
# THE COMMANDS LIVE IN build-config.json, NOT HERE. The thing that tells you how
# to obtain a toolchain and the thing that checks which toolchain you have are
# the same file, so they cannot drift apart.
step "Probing the toolchain"

PROBE="$EVROOT/epm/tools/probe_toolchain.py"
BUILD_CONFIG="$EVROOT/epm/build-config.json"

# VIA A TEMP FILE, never process substitution. `done < <(...)` is a bashism, and
# `sh install.sh` is a perfectly natural thing to type: the internal installer
# died on exactly that, with a syntax error naming a line whose content is
# `done`. A pipe is the other portable form but puts the loop in a subshell,
# where the failure count would come back zero — a check that passes by losing
# its own tally.
PROBE_OUT="${TMPDIR:-/tmp}/envzn-probe.$$"
trap 'rm -f "$PROBE_OUT"' EXIT INT TERM

if [ "$DRY_RUN" -eq 1 ]; then
  say "  [dry-run] would run probe_toolchain.py against build-config.json"
else
  # A FUNCTION, because it must be able to run twice: once to find out what is
  # missing, and again after acquiring it. Returns non-zero when the toolchain
  # is still unusable.
  probe_toolchain_now() {
    python3 "$PROBE" "$BUILD_CONFIG" > "$PROBE_OUT" 2>"$PROBE_OUT.err" || {
      sed 's/^/  /' "$PROBE_OUT.err" >&2 2>/dev/null || true
      rm -f "$PROBE_OUT.err"
      die "the toolchain probe failed to run"
    }
    # The prober writes its own explanation to stderr — a missing evbuild.py, for
    # instance, which is a packaging fault rather than a broken machine. Show it.
    [ -s "$PROBE_OUT.err" ] && sed 's/^/  /' "$PROBE_OUT.err"
    rm -f "$PROBE_OUT.err"

    # VERSION, NOT MERE PRESENCE. A too-old clang fails deep inside a build at
    # -std=c++20 or on char8_t, with an error that reads as a compiler bug.
    probe_fail=0
    probe_failed=""   # WHICH rows failed: the remedy depends on it
    TRACK=""
    while IFS='|' read -r _name _where _version _min _optional _ok; do
      [ -n "$_name" ] || continue
      case "$_name" in
        toolchain)
          TRACK="$_version"
          if [ "$_ok" = "1" ]; then say "  track: $_version  ($_where)"
          else say "  track: $_version"; probe_fail=$((probe_fail+1)); probe_failed="$probe_failed toolchain"; fi
          ;;
        "  skipped")
          say "    skipped $_where" ;;
        *)
          if [ "$_ok" = "1" ]; then
            say "    $(printf '%-10s %-8s %s' "$_name" "$_version" "$_where")"
          elif [ "$_optional" = "1" ]; then
            say "    $(printf '%-10s %-8s %s' "$_name" "${_version:-absent}" "(optional)")"
          else
            say "    $(printf '%-10s %-8s %s' "$_name" "${_version:-absent}" "NEEDS >= $_min")"
            probe_fail=$((probe_fail+1))
            probe_failed="$probe_failed $_name"
          fi
          ;;
      esac
    done < "$PROBE_OUT"

    # SELECTING A TRACK SELECTS ALL OF IT — cc, cxx and llc come from one prefix,
    # because a set is coherent only because its members were built together.
    # Overriding one half is the mix the preference order exists to prevent, so
    # say so loudly rather than building something that crashes in llc later.
    # WHAT TO DO ABOUT A MISSING TOOLCHAIN comes out of build-config.json too, by
    # platform key, so this script never hardcodes an install command.
    route() {
      # THE BODY STARTS AT COLUMN 0. A heredoc keeps leading whitespace, so an
      # indented body is an IndentationError in Python, and under `set -e` the
      # failing $(route …) kills the script before llvm@22 is ever installed
      # (found on a clean Mac, 2026-10-07).
      python3 - "$BUILD_CONFIG" "$1" <<'PYEOF'
import json, sys
cfg = json.loads(open(sys.argv[1]).read())
inst = ((cfg.get("toolchains", {}).get("llvm-22", {}) or {}).get("install") or {})
want = sys.argv[2]
v = inst.get(want, "")
print(str(v).split("   (")[0].strip())        # drop the parenthetical note
PYEOF
    }

    # NOT EVERY FAILED ROW IS A COMPILER. Installing LLVM is the remedy for the
    # toolchain rows only; offering it for a too-old python3 (which it did, on a
    # clean Mac, 2026-10-08) downloads 1.5 GB and leaves the real failure in place.
    _other=""
    for _n in $probe_failed; do
      case "$_n" in toolchain|clang|clang++|llc) ;; *) _other="$_other $_n" ;; esac
    done
    if [ -n "$_other" ]; then
      say "  not a compiler problem:$_other"
      case " $_other " in
        *" python3 "*)
          # The Python step above already chose an interpreter and put it first on
          # PATH, so a failing python3 row means the two disagree. Show both.
          say "    this script chose:      ${PY:-none}"
          say "    python3 resolves to:    $(command -v python3 2>/dev/null || echo none) ($(python3 -V 2>&1))"
          say "    PATH:                   $PATH" ;;
      esac
      die "fix the tool(s) named above, then re-run this script — installing a compiler would not help"
    fi

    if [ "$probe_fail" -gt 0 ]; then
      case "$TRACK" in
        *"NO USABLE SET"*|*"INCOMPLETE TOOLING"*|"")
          say "  no usable toolchain on this machine" ;;
        *) say "  track '$TRACK' is selected but incomplete" ;;
      esac
      case "$PKG" in
        brew) _route="$(route darwin-brew)" ;;
        apt)  _route="$(route linux-apt)"   ;;
        dnf)  _route="$(route linux-dnf)"   ;;
        pkg)  _route="$(route freebsd-pkg)" ;;
        *)    _route=""                      ;;
      esac
      [ -n "$_route" ] && say "  the documented route for this platform is:  $_route"

      # ACQUIRE IT. On macOS the route is a Homebrew formula and Stage 0 has
      # already secured brew, so this is one command. `brew install llvm@22` pulls
      # a 1.5 GB keg for the four binaries actually used (clang, clang++, llc,
      # opt) — wasteful, and deliberately accepted for now: a curated extract was
      # measured on 2026-09-21 and does NOT work, failing on a libc++-header
      # versus SDK mismatch that a locally built toolchain would not have. The
      # smaller answer is a source build, which costs the user 20-30 minutes and
      # is a later refinement, not a launch blocker.
      _acquired=0
      if [ "$OS" = "Darwin" ] && [ "$PKG" = "brew" ]; then
        say "  this downloads a large package (~1.5 GB) and takes a few minutes"
        pkg_install "llvm@22" "LLVM 22 (the compiler toolchain)" && _acquired=1
      else
        say "  install it with the route above, then re-run this script"
      fi

      if [ "$_acquired" -eq 1 ]; then
        # RE-PROBE rather than assume. The point of the probe is that presence is
        # not the question — the version and the coherence of the set are.
        say "  re-probing after install"
        probe_toolchain_now || die "the toolchain is still not usable after installing — see the rows above"
      else
        die "the toolchain is not usable — see the rows above"
      fi
    fi
    return 0
  }

  probe_toolchain_now

  if [ -n "${EV_CC:-}" ] && [ -z "${EV_CXX:-}" ]; then
    say "  WARNING: EV_CC is set but EV_CXX is not — a half-overridden toolchain is not a set"
  elif [ -n "${EV_CXX:-}" ] && [ -z "${EV_CC:-}" ]; then
    say "  WARNING: EV_CXX is set but EV_CC is not — a half-overridden toolchain is not a set"
  fi
fi

# ── 7b. Can the chosen compiler actually build C++? ──────────────────────────
# A VERSION IS NOT A WORKING COMPILER. The probe checks versions; this compiles,
# links and runs a small C++20 program with the exact compiler the build will use,
# and when that fails FIXES what it can, without asking, because a new developer
# running this script expects it to work, not to be handed a diagnosis (Brian,
# 2026-10-08). Only a failure it cannot repair stops the script.
#
# The two repairs are the two ways this has actually failed:
#  macOS  A clang that is not Apple's does not know where the SDK is, and the C++
#         headers live in the SDK: `'algorithm' file not found`, twice on a clean
#         Mac (Command Line Tools' clang++ called directly; a source-built LLVM 22).
#         Homebrew's LLVM avoids it with config files holding `-isysroot <SDK>`,
#         which clang reads on every compile and link. Where the compiler's
#         directory is writable this does the same; where it is not, it sets
#         SDKROOT, which clang also honours, for this run, for install2.sh and
#         every later build (build/install-env.sh), and for new terminals.
#  Linux  clang uses the newest GCC it finds for the C++ library, and on Debian and
#         Ubuntu that GCC's headers are a separate package; when they are missing
#         clang cannot find <algorithm> either. The GCC version is read from
#         `clang++ -v` and its headers installed. UNVERIFIED on a machine that had
#         the problem: the package names follow the distributions' documented ones.
step "Checking that the compiler builds C++"
ENVZN_SDKROOT=""
if [ "$DRY_RUN" -eq 1 ]; then
  say "  [dry-run] would compile, link and run a C++20 test program, and repair the compiler if it cannot"
else
  CXX_SEL="$(python3 "$EVROOT/epm/tools/evbuild.py" config --json 2>/dev/null \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["cxx"])' 2>/dev/null || true)"
  [ -n "$CXX_SEL" ] || die "could not ask epm/tools/evbuild.py which C++ compiler the build will use"
  _ct="${TMPDIR:-/tmp}/envzn-cxx.$$"
  mkdir -p "$_ct"
  cat > "$_ct/t.cpp" <<'CPPEOF'
#include <algorithm>
#include <cstdio>
int main() { int a[] = {3, 1, 2}; std::sort(a, a + 3); std::printf("%d%d%d\n", a[0], a[1], a[2]); }
CPPEOF
  cxx_works() { "$CXX_SEL" -std=c++20 "$_ct/t.cpp" -o "$_ct/t" > "$_ct/err" 2>&1 && [ "$("$_ct/t" 2>/dev/null)" = "123" ]; }

  if cxx_works; then
    say "  $CXX_SEL compiles, links and runs C++20"
  else
    say "  $CXX_SEL could not build a C++20 program; repairing"
    _cxxdir="$(dirname "$CXX_SEL")"
    if [ "$OS" = "Darwin" ]; then
      _sdk="$(xcrun --show-sdk-path 2>/dev/null || true)"
      [ -n "$_sdk" ] || die "no macOS SDK found — install the Command Line Tools (xcode-select --install), then re-run"
      if [ -w "$_cxxdir" ] && ! grep -qs -- '-isysroot' "$_cxxdir/clang.cfg" "$_cxxdir/clang++.cfg"; then
        # APPENDED, so anything already in an existing config file is kept.
        for _c in clang clang++; do printf '%s\n' "-isysroot $_sdk" >> "$_cxxdir/$_c.cfg"; done
        say "  told this clang where the macOS SDK is: '-isysroot $_sdk' in $_cxxdir/clang.cfg and clang++.cfg"
      else
        SDKROOT="$_sdk"; export SDKROOT
        ENVZN_SDKROOT="$_sdk"
        persist_line "the macOS SDK for clang" "export SDKROOT=\"$_sdk\""
        say "  set SDKROOT=$_sdk for this build, install2.sh and new terminals"
      fi
    else
      _gcc="$("$CXX_SEL" -v 2>&1 | sed -n 's|^Selected GCC installation: .*/\([0-9][0-9]*\)$|\1|p' | head -1)"
      case "$PKG" in
        apt) _stdpkg="${_gcc:+libstdc++-$_gcc-dev}" ;;
        dnf) _stdpkg="libstdc++-devel" ;;
        *)   _stdpkg="" ;;
      esac
      if [ -n "$_stdpkg" ]; then
        say "  clang builds against GCC ${_gcc:-?}'s C++ library; installing its headers ($_stdpkg)"
        pkg_install "$_stdpkg" "the C++ library headers" || true
      fi
    fi
    if cxx_works; then
      say "  repaired: $CXX_SEL now compiles, links and runs C++20"
    else
      say "  $CXX_SEL still cannot build C++:"
      sed -n '1,4p' "$_ct/err" | sed 's/^/    /'
      rm -rf "$_ct"
      die "the C++ compiler cannot build C++, and the repairs above did not fix it; please report the lines above"
    fi
  fi
  rm -rf "$_ct"
fi
# ── 8. Hand off to install2.sh ───────────────────────────────────────────────
# THIS SCRIPT PREPARES THE MACHINE. It does not build.
#
# The split is not cosmetic. Everything above is "does this computer have what
# Envzn needs, and if not, may I fetch it" — network, package manager, consent,
# sudo. Everything in install2.sh is "compile the source that is already here."
# Those fail for different reasons and are re-run under different circumstances:
# a developer re-builds many times and acquires prerequisites once.
#
# What was learned is written down rather than re-derived. install2.sh must not
# re-run the discovery ladders — it would have to duplicate them, and a second
# copy is a second thing to drift.
step "Recording what this machine needs"
run mkdir -p "$EVROOT/build"
if [ "$DRY_RUN" -eq 0 ]; then
  # SDKROOT only when the compiler step had to set it (a macOS clang whose
  # directory could not take a config file). Built here, not inside the heredoc,
  # where a backslash-quote would be written literally.
  _sdk_lines=""
  [ -n "$ENVZN_SDKROOT" ] && _sdk_lines="SDKROOT=\"$ENVZN_SDKROOT\"
export SDKROOT"
  cat > "$EVROOT/build/install-env.sh" <<ENVEOF
# Written by install.sh. Sourced by install2.sh. Do not edit or commit.
# Machine-specific by construction: it records what was FOUND on this computer.
OPENSSL_PREFIX="$OPENSSL_PREFIX"
export OPENSSL_PREFIX
$_sdk_lines
ENVZN_MAKE="$MAKE_CMD"
ENVZN_PCRE2_PKG="$(pkgname pcre2 2>/dev/null)"
PATH="$PATH"
export PATH
ENVEOF
  say "  wrote build/install-env.sh"
else
  say "  [dry-run] would write build/install-env.sh"
fi

cat <<EOF

Prerequisites are ready.

Next, build and install:

    ./install2.sh

EOF
if [ -n "$PROFILE_CHANGED" ]; then
  cat <<EOF
This run added settings to $PROFILE_CHANGED. install2.sh reads them for itself,
but THIS terminal does not have them yet. Before running make or epm here:

    source $PROFILE_CHANGED

(or open a new terminal).

EOF
fi
