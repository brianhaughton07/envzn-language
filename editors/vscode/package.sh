#!/bin/sh
# Build the Envzn VS Code extension into a .vsix — DESIGN_QUEUE #30 Phase 7.
#
#   ./package.sh            # -> editors/vscode/envzn-lang.vsix
#   ./package.sh out.vsix   # or name the output
#
# A script rather than a line in a README, because this ran three different ways
# during Phase 2-5 and one of them (`--no-dependencies`) produced a package that
# installed cleanly and then failed at runtime with "Cannot find module
# vscode-languageclient". The dependency MUST be bundled: an extension cannot
# speak LSP without it, and the failure surfaces only when a user opens a file.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-"$HERE/envzn-lang.vsix"}

cd "$HERE"

command -v npm >/dev/null 2>&1 || {
  echo "package: npm not found — required to bundle vscode-languageclient" >&2
  exit 2
}

[ -d node_modules/vscode-languageclient ] || {
  echo "package: installing dependencies…"
  npm install --no-audit --no-fund >/dev/null
}

# NOTE: no --no-dependencies. See the header.
npx --yes @vscode/vsce@latest package --allow-missing-repository -o "$OUT" >/dev/null

# Verify what we just built rather than trusting the exit code: the failure mode
# is a package that is structurally valid and functionally dead.
if command -v unzip >/dev/null 2>&1; then
  if ! unzip -l "$OUT" | grep -q "vscode-languageclient"; then
    echo "package: FAIL — vscode-languageclient is not in the package" >&2
    exit 1
  fi
  if ! unzip -l "$OUT" | grep -q "extension/extension.js"; then
    echo "package: FAIL — extension.js is not in the package" >&2
    exit 1
  fi
fi

SIZE=$(wc -c < "$OUT" | tr -d ' ')
VERSION=$(node -p "require('$HERE/package.json').version")
echo "package: envzn-lang $VERSION -> $OUT ($((SIZE / 1024)) KB, client bundled)"
