#!/usr/bin/env bash
# What a failed build reports, offline, through stand-ins for evc, evbuild and the C++ driver:
#   - a compile that fails having printed nothing is reported as that, at the unit's own source,
#     never at a location parsed from an earlier step's stderr;
#   - a failing dependency's stderr is printed once;
#   - under `--jobs 2` each member's report prints with that member's output, in member order;
#   - a stage source the plan lists but the build did not produce fails the build, naming it.
# Usage: run.sh <epm>   (from epm/)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="$(cd "$(dirname "${1:?usage: run.sh <epm>}")" && pwd)/$(basename "$1")"
real_evbuild="$(pwd)/tools/evbuild.py"
[ -f "$real_evbuild" ] || { echo "build_report: run from epm/"; exit 2; }
s="$(cd "$(mktemp -d)" && pwd -P)"
trap 'rm -rf "$s"' EXIT
failures=0
check() { if [ "$2" = "$3" ]; then echo "  ok   $1"; else echo "  FAIL $1 (got '$2', want '$3')"; failures=$((failures + 1)); fi; }

# The toolchain root: bin/evc (the stand-in compiler), a staged kernel, tools/.
mkdir -p "$s/bin" "$s/lib" "$s/tools"
libfile="$(python3 "$real_evbuild" config --json | python3 -I -c 'import json,sys; d=json.load(sys.stdin); print(d["libPrefix"] + "ENVZN." + d["libExt"])')"
touch "$s/lib/$libfile" "$s/lib/ENVZN.headers" "$s/lib/ENVZN.evir"
echo ENVZN > "$s/lib/toolchain.list"   # epm refuses to build without it (kernelStagingOk)

# evbuild: the real one, with the C and C++ drivers replaced by fakecc.
cat > "$s/tools/evbuild.py" <<'PY'
import json, os, subprocess, sys
r = subprocess.run([sys.executable, os.environ["REAL_EVBUILD"]] + sys.argv[1:], capture_output=True, text=True)
if r.returncode != 0 or sys.argv[1:2] != ["config"]:
    sys.stdout.write(r.stdout); sys.stderr.write(r.stderr); sys.exit(r.returncode)
d = json.loads(r.stdout)
d["cc"] = d["cxx"] = os.environ["FAKE_CC"]
print(json.dumps(d))
PY
printf 'import sys\nsys.exit(0)\n' > "$s/tools/c_catalog.py"

# fakecc: FAKE_MODE=silentfail exits 1 printing nothing; FAKE_MODE=ok makes the -o file.
cat > "$s/fakecc" <<'SH2'
#!/usr/bin/env bash
[ "${FAKE_MODE:-ok}" = silentfail ] && exit 1
while [ $# -gt 0 ]; do [ "$1" = -o ] && { touch "$2"; exit 0; }; shift; done
exit 0
SH2
chmod +x "$s/fakecc"

# evc: writes <module>/build/module_plan.json from <module>/stub.json, prints its stderr, exits its code.
cat > "$s/bin/evc" <<'PY'
import json, os, sys
folder = os.path.abspath(sys.argv[1])
stub = json.load(open(os.path.join(folder, "stub.json")))
name = stub["name"]
out = os.path.join(folder, "build")
os.makedirs(out, exist_ok=True)
src = os.path.join(out, name + ".cpp")
open(src, "w").close()
target = stub.get("target", "executable")
output = os.path.join(out, ("lib" + name + ".dylib") if target == "shared_library" else name)
plan = {
    "schema": 1, "module": name, "target": target, "output": output,
    "units": [{"src": src, "lang": "cxx", "obj": os.path.join(out, name + ".o")}],
    "stage": [[os.path.join(folder, p[0]), p[1]] for p in stub.get("stage", [])],
    "diagnostics": {"9028": {"code": 9028, "category": "module:clang-compile-error",
                             "message": "clang++ rejected the generated C++", "see": "ENVZN_CONSTITUTION.md"}},
}
json.dump(plan, open(os.path.join(out, "module_plan.json"), "w"))
sys.stderr.write(stub.get("stderr", ""))
sys.exit(stub.get("exit", 0))
PY

# module <folder> <name> <target> <stub-json> [<deps-json>]
module() {
  mkdir -p "$s/$1"
  printf '{ "name": "%s", "version": "1.0.0", "target": "%s", "dependencies": %s }\n' "$2" "$3" "${5:-[]}" > "$s/$1/$2.json"
  printf '%s\n' "$4" > "$s/$1/stub.json"
}
run() { (cd "$s" && EV_COMPILER="$s/bin/evc" EV_EVBUILD="$s/tools/evbuild.py" REAL_EVBUILD="$real_evbuild" FAKE_CC="$s/fakecc" "$epm" "$@" 2>&1); }

echo "# a step that fails silently is reported as that, never at an earlier step's location"
module stale stale executable '{ "name": "stale", "stderr": "Stale.ev:7:3: error: text from the front half\n" }'
out="$(FAKE_MODE=silentfail run build ./stale)"; code=$?
check "silent compile: exit 1" "$code" "1"
check "silent compile: located at its own source" "$(printf '%s\n' "$out" | grep -c "^  at $s/stale/build/stale.cpp:0:0$")" "1"
check "silent compile: not at the earlier step's text" "$(printf '%s\n' "$out" | grep -c '^  at Stale.ev')" "0"
check "silent compile: says it printed nothing (EPM0413)" "$(printf '%s\n' "$out" | grep -c '^error \[EPM0413\] build:silent-failure: the C++ compiler failed without a message$')" "1"
check "silent compile: names the compile and its status" "$(printf '%s\n' "$out" | grep -c "^  the compile of '.*stale.cpp' exited with status 1$")" "1"
check "silent compile: the earlier text is still shown" "$(printf '%s\n' "$out" | grep -c 'text from the front half')" "1"

echo "# a failing dependency's stderr prints once"
module app/dep dep shared_library '{ "name": "dep", "stderr": "DEPFAIL marker line\n", "exit": 1 }'
module app app executable '{ "name": "app" }' '[ { "name": "dep", "version": "^1.0.0", "path": "dep" } ]'
out="$(run build ./app)"; code=$?
check "dependency: exit 1" "$code" "1"
check "dependency: its stderr once" "$(printf '%s\n' "$out" | grep -c 'DEPFAIL marker line')" "1"

echo "# --jobs 2: each member's report prints with its own output, in member order"
module ws/a a executable '{ "name": "a", "stderr": "A-EMIT-NOTE\n" }'
module ws/b b executable '{ "name": "b", "stderr": "B-EMIT-NOTE\n" }'
printf '{ "members": ["a", "b"] }\n' > "$s/ws/pair-workspace.json"
out="$(cd "$s/ws" && EV_COMPILER="$s/bin/evc" EV_EVBUILD="$s/tools/evbuild.py" REAL_EVBUILD="$real_evbuild" FAKE_CC="$s/fakecc" FAKE_MODE=silentfail "$epm" build pair --jobs 2 2>&1)"; code=$?
check "parallel: exit 1" "$code" "1"
order="$(printf '%s\n' "$out" | grep -E '^(A-EMIT-NOTE|B-EMIT-NOTE|  at .*/(a|b)\.cpp:0:0)$' | sed -E 's#^  at .*/(a|b)\.cpp:0:0$#at-\1#' | tr '\n' ' ')"
check "parallel: a's note, a's report, b's note, b's report" "$order" "A-EMIT-NOTE at-a B-EMIT-NOTE at-b "

echo "# a stage source the build did not produce fails the build, naming it"
module lib1 lib1 shared_library "{ \"name\": \"lib1\", \"stage\": [[\"build/lib1.evir\", \"$s/lib/lib1.evir\"]] }"
out="$(FAKE_MODE=ok run build ./lib1)"; code=$?
check "missing stage source: exit 1" "$code" "1"
check "missing stage source: reports EPM0412" "$(printf '%s\n' "$out" | grep -c '^error \[EPM0412\]')" "1"
check "missing stage source: named" "$(printf '%s\n' "$out" | grep -c "^  'lib1/build/lib1.evir'$")" "1"

if [ "$failures" -ne 0 ]; then echo "build_report: $failures check(s) FAILED"; exit 1; fi
echo "build_report: all checks passed"
