#!/usr/bin/env bash
# Toolchain's package side (P1b step 1b.4): `epm selftest package-toolchain` must report
# exactly what `evbuild package-config` resolved — Toolchain.ev reads, never decides — and a
# failed evbuild must stop it with exit 1 and evbuild's reason.
# Usage: run.sh <epm>   (from epm/)
#
# The expectation is computed here from evbuild's own JSON, because the values are this
# machine's (xcrun's paths, the host target), not constants a file could hold.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u -o pipefail
epm="${1:?usage: run.sh <epm>}"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT

python3 tools/evbuild.py package-config --json | python3 -I -c '
import json, sys
pc = json.load(sys.stdin)
print("hostTarget:", pc["hostTarget"])
for k in ("rpathArgs",):
    print(f"{k}:", " | ".join(pc[k]))
print("deploymentTarget:", pc["deploymentTarget"])
for k in ("deploymentArgs", "shaCommand", "linkTableCommand"):
    print(f"{k}:", " | ".join(pc[k]))
for t in ("strip", "install_name_tool", "otool", "codesign"):
    print(f"{t}:", pc["tools"][t])
print("brewPrefix:", pc["brewPrefix"])
print("runtimeFormulas:", " | ".join(f"{f}={p}" for f, p in pc["runtimeFormulas"].items()))
' > "$scratch/expected.txt" || { echo "package-toolchain: could not read evbuild package-config"; exit 1; }

fail=0
"$epm" selftest package-toolchain > "$scratch/got.txt" 2>&1 || fail=1
if [ "$fail" -ne 0 ] || ! diff -u "$scratch/expected.txt" "$scratch/got.txt"; then
  echo "package-toolchain: epm's view differs from evbuild's (exit $fail)"; exit 1
fi

# A failed evbuild: epm stops, exit 1, and says why.
# Toolchain runs it as `python3 <script>`, so the stand-in is Python.
printf 'import sys\nprint("evbuild package-config: no package values for testland", file=sys.stderr)\nsys.exit(1)\n' > "$scratch/evbuild.py"
out="$(EV_EVBUILD="$scratch/evbuild.py" "$epm" selftest package-toolchain 2>&1)"; code=$?
if [ "$code" -ne 1 ] || ! printf '%s' "$out" | grep -q "no package values for testland"; then
  echo "package-toolchain: a failed evbuild gave exit $code: $out"; exit 1
fi
echo "package-toolchain: all checks passed"
