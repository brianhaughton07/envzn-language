#!/usr/bin/env bash
# The manifest's `package` block (P1b step 1b.10, design §5, ruling R2): description, license,
# include and signing are read; every `include` entry is a regular file inside the module, and a
# symlink is refused (TarWriter cannot see one, so it would ship the target instead).
# Usage: run.sh <epm>   (from epm/)
#
# The modules are built here: git keeps neither a dangling symlink nor one reliably across hosts.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="${1:?usage: run.sh <epm>}"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
failures=0
check() { if [ "$2" = "$3" ]; then echo "  ok   $1"; else echo "  FAIL $1 (got '$2', want '$3')"; failures=$((failures + 1)); fi; }

# module <dir> <include-json>: a manifest with a package block naming those includes.
module() {
  mkdir -p "$1"
  cat > "$1/hello.json" <<JSON
{
  "name": "hello",
  "version": "1.4.0",
  "target": "executable",
  "package": {
    "description": "A friendly greeter",
    "license": "MIT",
    "include": $2,
    "signing": { "macos": { "identityEnv": "EPM_MACOS_IDENTITY", "notaryProfileEnv": "EPM_NOTARY_PROFILE" } }
  }
}
JSON
  printf 'hello\n' > "$1/README.md"
  printf 'MIT\n' > "$1/LICENSE.md"
}

echo "# a full block is read"
module "$scratch/ok" '["README.md", "LICENSE.md"]'
out="$("$epm" selftest package-block "$scratch/ok" 2>&1)"; code=$?
check "exit 0" "$code" "0"
check "everything it says" "$(printf '%s' "$out" | tr '\n' '|')" "description: A friendly greeter|license: MIT|include: README.md | LICENSE.md|identityEnv: EPM_MACOS_IDENTITY|notaryProfileEnv: EPM_NOTARY_PROFILE|include: ok"

echo "# no block: empty values, nothing to refuse"
mkdir -p "$scratch/none"
printf '{ "name": "tiny", "version": "0.1.0", "target": "executable" }\n' > "$scratch/none/tiny.json"
out="$("$epm" selftest package-block "$scratch/none" 2>&1)"; code=$?
check "exit 0" "$code" "0"
check "nothing declared" "$(printf '%s' "$out" | tr '\n' '|')" "description: |license: |include: |identityEnv: |notaryProfileEnv: |include: ok"

echo "# an include that cannot ship is refused, naming it"
refuse() {
  out="$("$epm" selftest package-block "$1" 2>&1)"; code=$?
  check "$2: exit 1" "$code" "1"
  check "$2: says '$3'" "$(printf '%s' "$out" | grep -c -- "$3")" "1"
}
module "$scratch/link" '["README.md", "NOTES.md"]'
ln -s README.md "$scratch/link/NOTES.md"
refuse "$scratch/link" "a symlink" "Manifest: package.include is a symlink: 'NOTES.md'"
module "$scratch/missing" '["README.md", "CHANGES.md"]'
refuse "$scratch/missing" "a missing file" "Manifest: package.include does not exist: 'CHANGES.md'"
module "$scratch/dir" '["docs"]'
mkdir -p "$scratch/dir/docs"
refuse "$scratch/dir" "a directory" "Manifest: package.include is not a regular file: 'docs'"
module "$scratch/escape" '["../outside.md"]'
refuse "$scratch/escape" "a path out of the module" "Manifest: package.include leaves the module: '../outside.md'"
module "$scratch/absolute" '["/etc/hosts"]'
refuse "$scratch/absolute" "an absolute path" "Manifest: package.include leaves the module: '/etc/hosts'"

if [ "$failures" -ne 0 ]; then echo "package-block: $failures check(s) FAILED"; exit 1; fi
echo "package-block: all checks passed"
