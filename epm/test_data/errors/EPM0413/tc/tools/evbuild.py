# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

import json, os, subprocess, sys
# Stand-in evbuild: the real one (REAL_EVBUILD), its config's cc/cxx replaced by FAKE_CC.
r = subprocess.run([sys.executable, os.environ["REAL_EVBUILD"]] + sys.argv[1:], capture_output=True, text=True)
if r.returncode != 0 or sys.argv[1:2] != ["config"]:
    sys.stdout.write(r.stdout); sys.stderr.write(r.stderr); sys.exit(r.returncode)
d = json.loads(r.stdout)
d["cc"] = d["cxx"] = os.environ["FAKE_CC"]
print(json.dumps(d))
