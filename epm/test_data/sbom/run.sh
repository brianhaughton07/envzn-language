#!/usr/bin/env bash
# The SBOM (P1b step 1b.9, design §10.2, ruling O3): CycloneDX 1.5 JSON naming the module, every
# Envzn dependency in epm.lock (concrete version, git SHA or path), the kernel, and every declared
# runtime library. Deterministic like the rest of a package: no timestamp, no serial number.
# Usage: run.sh <epm>   (from epm/)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="${1:?usage: run.sh <epm>}"
here="test_data/sbom"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
failures=0
check() { if [ "$2" = "$3" ]; then echo "  ok   $1"; else echo "  FAIL $1 (got '$2', want '$3')"; failures=$((failures + 1)); fi; }

echo "# the SBOM of hello 1.4.0"
"$epm" selftest sbom "$here/epm.lock" hello 1.4.0 3.8.1+8b 3.0.0 "openssl:openssl@3:3.4.0,pcre2:pcre2:" "$scratch/a.cdx.json" > /dev/null 2>&1; code=$?
check "exit 0" "$code" "0"
check "exactly the expected document" "$(cmp -s "$here/expected.cdx.json" "$scratch/a.cdx.json" && echo yes || echo no)" "yes"
"$epm" selftest sbom "$here/epm.lock" hello 1.4.0 3.8.1+8b 3.0.0 "openssl:openssl@3:3.4.0,pcre2:pcre2:" "$scratch/b.cdx.json" > /dev/null 2>&1
check "the same twice" "$(cmp -s "$scratch/a.cdx.json" "$scratch/b.cdx.json" && echo yes || echo no)" "yes"
# CycloneDX's own rules, checked structurally: every bom-ref unique, every dependsOn names one.
check "CycloneDX 1.5, refs unique and resolved" "$(python3 -I -c '
import json, sys
b = json.load(open(sys.argv[1]))
refs = [b["metadata"]["component"]["bom-ref"]] + [c["bom-ref"] for c in b["components"]]
deps = [r for d in b["dependencies"] for r in [d["ref"]] + d["dependsOn"]]
ok = (b["bomFormat"] == "CycloneDX" and b["specVersion"] == "1.5" and len(refs) == len(set(refs))
      and set(deps) <= set(refs) and all(c["type"] in ("library", "application") for c in b["components"]))
print("yes" if ok else "no")' "$scratch/a.cdx.json" 2>&1)" "yes"

echo "# no dependencies at all"
printf '{ "version": 1, "packages": [] }\n' > "$scratch/empty.lock"
"$epm" selftest sbom "$scratch/empty.lock" tiny 0.1.0 3.8.1+8b 3.0.0 "" "$scratch/tiny.cdx.json" > /dev/null 2>&1; code=$?
check "exit 0" "$code" "0"
check "it still names the kernel, and depends on it alone" "$(python3 -I -c '
import json, sys
b = json.load(open(sys.argv[1]))
print([c["bom-ref"] for c in b["components"]], b["dependencies"][0]["dependsOn"])' "$scratch/tiny.cdx.json" 2>&1)" "['ENVZN@3.0.0'] ['ENVZN@3.0.0']"

if [ "$failures" -ne 0 ]; then echo "sbom: $failures check(s) FAILED"; exit 1; fi
echo "sbom: all checks passed"
