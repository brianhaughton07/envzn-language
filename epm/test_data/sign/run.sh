#!/usr/bin/env bash
# Signer (P1b step 1b.7, design §8, ruling R12): every Mach-O in a staged package's bin/ and lib/
# is signed ad hoc, after the last relink and strip; nothing else is touched.
# Usage: run.sh <epm>   (from epm/)
#
# The tree is built here: a tiny executable and dylib with their signatures REMOVED (the
# state a strip leaves; install_name_tool now re-signs on its own, so it cannot stand in),
# a shell script, and a text file.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="${1:?usage: run.sh <epm>}"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
tree="$scratch/hello-1.0.0-aarch64-apple-darwin"
mkdir -p "$tree/bin" "$tree/lib" "$tree/share"
printf 'int greet(void) { return 7; }\n' > "$scratch/greet.c"
printf 'int greet(void);\nint main(void) { return greet() == 7 ? 0 : 1; }\n' > "$scratch/main.c"
xcrun clang -dynamiclib -install_name @rpath/libgreet.dylib -o "$tree/lib/libgreet.dylib" "$scratch/greet.c"
xcrun clang -o "$tree/bin/hello" "$scratch/main.c" -L"$tree/lib" -lgreet -Wl,-rpath,@loader_path/../lib
printf '#!/bin/sh\necho hi\n' > "$tree/bin/hello.sh"
printf 'not code\n' > "$tree/share/README"
cp "$tree/bin/hello.sh" "$scratch/script.before"
for f in "$tree/bin/hello" "$tree/lib/libgreet.dylib"; do
  codesign --remove-signature "$f"
done
failures=0
check() { if [ "$2" = "$3" ]; then echo "  ok   $1"; else echo "  FAIL $1 (got '$2', want '$3')"; failures=$((failures + 1)); fi; }
verifies() { codesign --verify --strict "$1" 2>/dev/null && echo yes || echo no; }

echo "# before: the unsigned images do not verify"
check "bin/hello" "$(verifies "$tree/bin/hello")" "no"
check "lib/libgreet.dylib" "$(verifies "$tree/lib/libgreet.dylib")" "no"

echo "# epm selftest sign"
out="$("$epm" selftest sign "$tree" 2>&1)"; code=$?
check "exit 0" "$code" "0"
check "signs the Mach-O images, sorted, and nothing else" "$(printf '%s' "$out" | tr '\n' '|')" "signed bin/hello|signed lib/libgreet.dylib"

echo "# after"
check "bin/hello verifies" "$(verifies "$tree/bin/hello")" "yes"
check "lib/libgreet.dylib verifies" "$(verifies "$tree/lib/libgreet.dylib")" "yes"
check "the signature is ad hoc" "$(codesign -dv "$tree/bin/hello" 2>&1 | grep -c '^Signature=adhoc')" "1"
check "the signed executable runs" "$("$tree/bin/hello"; echo $?)" "0"
check "the script is untouched" "$(cmp -s "$tree/bin/hello.sh" "$scratch/script.before" && echo same || echo changed)" "same"

echo "# a codesign that fails stops it, naming the file"
# A read-only image in a read-only bin/: codesign cannot write it ("Write permissions error").
# (A file with Mach-O magic and garbage after it does not do: codesign signs it as data.)
chmod 0444 "$tree/bin/hello"; chmod 0555 "$tree/bin"
out="$("$epm" selftest sign "$tree" 2>&1)"; code=$?
chmod 0755 "$tree/bin" "$tree/bin/hello"
check "exit 1" "$code" "1"
check "reports EPM0717" "$(printf '%s' "$out" | grep -c "^error \[EPM0717\]")" "1"
check "names bin/hello" "$(printf '%s' "$out" | grep -c "^  in .*/bin/hello$")" "1"

if [ "$failures" -ne 0 ]; then echo "sign: $failures check(s) FAILED"; exit 1; fi
echo "sign: all checks passed"
