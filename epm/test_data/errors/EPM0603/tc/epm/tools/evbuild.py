# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

import json, os, subprocess, sys
# Stand-in evbuild. EVB_MODE: ok | failconfig | garbage | badcxx. Otherwise the real
# one (REAL_EVBUILD), its config's cc/cxx replaced by FAKE_CC.
mode = os.environ.get("EVB_MODE", "ok")
cmd = sys.argv[1:2]
if mode == "failconfig":
    sys.stderr.write("evbuild: cxx '/opt/llvm-missing/bin/clang++' does not exist (build-config.json \"toolchains\")\n")
    sys.exit(1)
if mode == "garbage" and cmd == ["config"]:
    print("warning: Homebrew clang is newer than the pinned track")
    print("{}")
    sys.exit(0)
r = subprocess.run([sys.executable, os.environ["REAL_EVBUILD"]] + sys.argv[1:], capture_output=True, text=True)
if r.returncode != 0 or cmd != ["config"]:
    sys.stdout.write(r.stdout); sys.stderr.write(r.stderr); sys.exit(r.returncode)
d = json.loads(r.stdout)
if "FAKE_CC" in os.environ:
    d["cc"] = d["cxx"] = os.environ["FAKE_CC"]
if mode == "badcxx":
    d["cxx"] = "/opt/llvm-missing/bin/clang++"
print(json.dumps(d))
