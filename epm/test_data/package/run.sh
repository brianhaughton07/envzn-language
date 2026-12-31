#!/usr/bin/env bash
# `epm package` end to end (P1b steps 1b.11–1b.13, design §6, §22.10's acceptance on one machine):
# the hello fixture packaged, unpacked somewhere else, and run with nothing of the build tree.
# Usage: run.sh <epm>   (from epm/)
#
# The fixture is copied to a scratch folder and packaged there, so nothing lands in the tree;
# its one dependency (Regex) is pointed at the repo's Regex folder. hello links Regex, so the package ships
# two Envzn libraries and declares one Homebrew library (pcre2).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="$(cd "$(dirname "${1:?usage: run.sh <epm>}")" && pwd)/$(basename "$1")"
ENVZN_ROOT="$(cd .. && pwd)"
export ENVZN_ROOT
scratch="$(mktemp -d)"
trap 'chmod -R u+w "$scratch" 2>/dev/null; rm -rf "$scratch"' EXIT
cp -R test_data/package/hello "$scratch/hello"
# Regex by its module folder: through lib/ alone, its native header is not found (gh #586).
python3 -I -c '
import json, sys
p = sys.argv[1]; m = json.load(open(p)); m["dependencies"] = [{"name": "Regex", "path": sys.argv[2]}]
open(p, "w").write(json.dumps(m, indent=2) + "\n")' "$scratch/hello/hello.json" "$ENVZN_ROOT/Regex"
name="hello-1.4.0-aarch64-apple-darwin"
dist="$scratch/hello/dist"
failures=0
check() { if [ "$2" = "$3" ]; then echo "  ok   $1"; else echo "  FAIL $1"; echo "       got:  $2"; echo "       want: $3"; failures=$((failures + 1)); fi; }

echo "# epm package"
( cd "$scratch/hello" && "$epm" package > "$scratch/out1.txt" 2>&1 ); code=$?
check "exit 0" "$code" "0"
[ "$code" -ne 0 ] && sed 's/^/       /' "$scratch/out1.txt"
check "dist/ holds two files: the receipt and the tarball" "$(find "$dist" -maxdepth 1 -type f -exec basename {} \; 2>/dev/null | sort | tr '\n' ' ')" "$name.receipt.json $name.tar.gz "
check "the layout of §6.2, and only it" "$(tar -tzf "$dist/$name.tar.gz" 2>/dev/null | tr '\n' ' ')" "$name/ $name/bin/ $name/bin/hello $name/lib/ $name/lib/libENVZN.dylib $name/lib/libRegex.dylib $name/share/ $name/share/doc/ $name/share/doc/hello/ $name/share/doc/hello/LICENSE.md $name/share/doc/hello/README.md $name/share/doc/hello/sbom.cdx.json $name/share/hello/ $name/share/hello/hello.json "

echo "# the receipt says what the tarball is"
receipt="$dist/$name.receipt.json"
check "sha256 and size match the file" "$(python3 -I -c '
import hashlib, json, os, sys
r = json.load(open(sys.argv[1])); a = r["artifacts"][0]; t = sys.argv[2]
print(a["sha256"] == hashlib.sha256(open(t, "rb").read()).hexdigest() and a["size"] == os.path.getsize(t))' "$receipt" "$dist/$name.tar.gz" 2>&1)" "True"
check "identity, emit, binaries, signing" "$(python3 -I -c '
import json, sys
r = json.load(open(sys.argv[1]))
print(r["name"], r["version"], r["target"], r["emit"], r["binaries"], r["signing"]["adhoc"], type(r["dirty"]).__name__)' "$receipt" 2>&1)" "hello 1.4.0 aarch64-apple-darwin cxx ['bin/hello'] True bool"
check "pcre2 is the one declared library" "$(python3 -I -c '
import json, sys
r = json.load(open(sys.argv[1]))
print(sorted({(l["package"], l["brew"]) for l in r["runtime"]["libraries"]}))' "$receipt" 2>&1)" "[('pcre2', 'pcre2')]"

echo "# unpacked elsewhere and moved, it runs with nothing of the build tree"
mkdir -p "$scratch/unpacked"
tar -xzf "$dist/$name.tar.gz" -C "$scratch/unpacked"
mv "$scratch/unpacked/$name" "$scratch/moved"
check "bin/hello greets" "$(env -i PATH=/usr/bin:/bin "$scratch/moved/bin/hello" 2>&1)" "hello, world"
loaded="$(env -i PATH=/usr/bin:/bin DYLD_PRINT_LIBRARIES=1 "$scratch/moved/bin/hello" 2>&1 | grep -E 'lib(ENVZN|Regex)\.dylib' | sed 's#.*dyld\[[0-9]*\]: <[^>]*> ##')"
moved="$(cd "$scratch/moved" && pwd -P)"   # dyld reports /private/var, not mktemp's /var
check "its Envzn libraries load from the moved tree" "$(printf '%s\n' "$loaded" | grep -c "^$moved/lib/")" "2"
check "no image carries an absolute rpath" "$(for f in "$scratch/moved/bin/hello" "$scratch/moved"/lib/*.dylib; do otool -l "$f" | grep -A2 LC_RPATH | grep ' path /'; done | wc -l | tr -d ' ')" "0"
check "the build machine's paths are nowhere in the load commands" "$(for f in "$scratch/moved/bin/hello" "$scratch/moved"/lib/*.dylib; do otool -l "$f"; done | grep -c "$ENVZN_ROOT")" "0"
check "every image verifies, ad hoc" "$(for f in "$scratch/moved/bin/hello" "$scratch/moved"/lib/*.dylib; do codesign --verify --strict "$f" 2>/dev/null && echo ok; done | grep -c ok)" "3"
check "the SBOM is CycloneDX and names Regex" "$(python3 -I -c '
import json, sys
b = json.load(open(sys.argv[1]))
print(b["bomFormat"], [c["name"] for c in b["components"]])' "$scratch/moved/share/doc/hello/sbom.cdx.json" 2>&1)" "CycloneDX ['Regex', 'ENVZN', 'pcre2']"

echo "# the same source packages to the same bytes"
cp "$dist/$name.tar.gz" "$scratch/first.tar.gz"
( cd "$scratch/hello" && "$epm" package > "$scratch/out2.txt" 2>&1 ); code=$?
check "a second run exits 0" "$code" "0"
check "and its tarball is byte-equal" "$(cmp -s "$scratch/first.tar.gz" "$dist/$name.tar.gz" && echo yes || echo no)" "yes"

echo "# refusals"
out="$("$epm" package "$ENVZN_ROOT/Regex" 2>&1)"; code=$?
check "a library: exit 1" "$code" "1"
check "a library: reports EPM0701" "$(printf '%s' "$out" | grep -c "^error \[EPM0701\] package:library")" "1"
check "a library: names it" "$(printf '%s' "$out" | grep -c "^  'Regex' is a shared_library$")" "1"
ln -s README.md "$scratch/hello/NOTES.md"
python3 -I -c '
import json, sys
p = sys.argv[1]; m = json.load(open(p)); m["package"]["include"].append("NOTES.md")
open(p, "w").write(json.dumps(m, indent=2) + "\n")' "$scratch/hello/hello.json"
out="$( cd "$scratch/hello" && "$epm" package 2>&1 )"; code=$?
check "a symlink in include: exit 1" "$code" "1"
check "a symlink in include: reports EPM0210" "$(printf '%s' "$out" | grep -c "^error \[EPM0210\]")" "1"
check "a symlink in include: names it" "$(printf '%s' "$out" | grep -c "^  'NOTES.md'$")" "1"
out="$( cd "$scratch/hello" && "$epm" package --format oci 2>&1 )"; code=$?
check "--format oci: exit 2, not yet" "$code:$(printf '%s' "$out" | grep -c "^  'oci' — only tarball is built today$")" "2:1"

if [ "$failures" -ne 0 ]; then echo "package: $failures check(s) FAILED"; exit 1; fi
echo "package: all checks passed"
